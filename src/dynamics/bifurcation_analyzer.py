import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.func import jacrev, vmap

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pbpk_mod = _load_module("pbpk_ode", "src/dynamics/pbpk_ode.py")
friberg_mod = _load_module("friberg_ode", "src/dynamics/friberg_ode.py")

DrugPKSpec = pbpk_mod.DrugPKSpec
build_clinical_ritonavir_spec = pbpk_mod.build_clinical_ritonavir_spec
CoupledPBPKFribergODE = friberg_mod.CoupledPBPKFribergODE
build_clinical_ganciclovir_spec = friberg_mod.build_clinical_ganciclovir_spec


@dataclass
class BifurcationReport:
    anc_nadir: float
    anc_nadir_soft: float
    grade3_neutropenia: bool        # ANC < 1.0 k/uL
    grade4_neutropenia: bool        # ANC < 0.5 k/uL
    max_re_lambda_full: float       # max_t Re(lambda_max(J_full(t)))
    max_re_lambda_hem: float        # max_t Re(lambda_max(J_hem(t)))
    spectral_instability: bool      # max_re_lambda_hem > 0.0
    sensitivity_norm: float         # ||S_Theta||_2 across tracked kinetic parameters
    is_clinical_cliff: bool         # True if Grade 3/4 neutropenia or spectral instability
    sensitivities: Dict[str, torch.Tensor]


class BifurcationAnalyzer:
    def __init__(self, model: Optional[CoupledPBPKFribergODE] = None) -> None:
        self.model = model if model is not None else CoupledPBPKFribergODE()

    @torch.no_grad()
    def compute_trajectory_jacobians(
        self,
        y_traj: torch.Tensor,
        params: Dict[str, torch.Tensor],
        marrow_slopes: torch.Tensor,
        gfr_scale: float = 1.0,
        circ0: float = 5.0,
    ) -> Dict[str, torch.Tensor]:
        n_drugs = params["ka"].size(0)
        pk_dim = 3 * n_drugs + 5

        def _rhs_single(y_state: torch.Tensor) -> torch.Tensor:
            return self.model.rhs(0.0, y_state, params, marrow_slopes, gfr_scale=gfr_scale, circ0=circ0)

        J_all = vmap(jacrev(_rhs_single))(y_traj)

        # Causal decoupling check: upper-right block d(F_PK) / d(y_hem) must be identically 0
        J_pk_hem = J_all[:, :pk_dim, pk_dim:]
        causal_leak = J_pk_hem.abs().max()

        # Eigenvalues of full Jacobian and 5x5 Friberg hematopoietic block
        eig_full = torch.linalg.eigvals(J_all)                       # (T, D) complex
        eig_hem = torch.linalg.eigvals(J_all[:, pk_dim:, pk_dim:])   # (T, 5) complex

        max_re_full = eig_full.real.max(dim=-1).values               # (T,)
        max_re_hem = eig_hem.real.max(dim=-1).values                 # (T,)

        return {
            "J_all": J_all,
            "causal_leak": causal_leak,
            "max_re_full": max_re_full,
            "max_re_hem": max_re_hem,
        }

    def analyze_regimen(
        self,
        drugs: List[DrugPKSpec],
        dosing_events: List[Tuple[float, int, float]],
        marrow_slopes: torch.Tensor,
        t_end: float,
        dt: float = 0.25,
        record_dt: float = 6.0,
        gfr_scale: float = 1.0,
        circ0: float = 5.0,
        compute_sensitivities: bool = True,
    ) -> Tuple[BifurcationReport, Dict[str, torch.Tensor]]:
        device = self.model.pbpk.k_deg.device
        dtype = self.model.pbpk.k_deg.dtype

        params = self.model.pbpk.stack_drug_params(drugs, device, dtype)
        slopes_t = marrow_slopes.to(device=device, dtype=dtype).clone().detach()
        gfr_t = torch.tensor(float(gfr_scale), device=device, dtype=dtype)

        if compute_sensitivities:
            params["Ki"] = params["Ki"].clone().detach().requires_grad_(True)
            params["KI_half"] = params["KI_half"].clone().detach().requires_grad_(True)
            params["k_inact"] = params["k_inact"].clone().detach().requires_grad_(True)
            slopes_t = slopes_t.requires_grad_(True)
            gfr_t = gfr_t.requires_grad_(True)

        sim = self.model.simulate(
            drugs=drugs,
            dosing_events=dosing_events,
            marrow_slopes=slopes_t,
            t_end=t_end,
            dt=dt,
            record_dt=record_dt,
            gfr_scale=gfr_t,
            circ0=circ0,
            params_override=params,
        )

        sensitivities: Dict[str, torch.Tensor] = {}
        sens_norm_sq = 0.0
        if compute_sensitivities:
            sim["ANC_nadir_soft"].backward()
            for name, tensor in [
                ("Ki", params["Ki"]),
                ("KI_half", params["KI_half"]),
                ("k_inact", params["k_inact"]),
                ("marrow_slopes", slopes_t),
                ("gfr_scale", gfr_t),
            ]:
                g = tensor.grad.detach().clone() if tensor.grad is not None else torch.zeros_like(tensor)
                sensitivities[name] = g
                sens_norm_sq += float((g ** 2).sum().item())

        params_det = {k: v.detach() for k, v in params.items()}
        jac_info = self.compute_trajectory_jacobians(
            sim["y_full"].detach(), params_det, slopes_t.detach(), gfr_scale=float(gfr_scale), circ0=circ0
        )

        anc_nadir = float(sim["ANC_nadir"].detach().item())
        anc_nadir_soft = float(sim["ANC_nadir_soft"].detach().item())
        max_re_full = float(jac_info["max_re_full"].max().item())
        max_re_hem = float(jac_info["max_re_hem"].max().item())

        grade3 = anc_nadir < 1.0
        grade4 = anc_nadir < 0.5
        spec_instab = max_re_hem > 0.0
        is_cliff = grade3 or grade4 or spec_instab

        report = BifurcationReport(
            anc_nadir=anc_nadir,
            anc_nadir_soft=anc_nadir_soft,
            grade3_neutropenia=grade3,
            grade4_neutropenia=grade4,
            max_re_lambda_full=max_re_full,
            max_re_lambda_hem=max_re_hem,
            spectral_instability=spec_instab,
            sensitivity_norm=math.sqrt(sens_norm_sq),
            is_clinical_cliff=is_cliff,
            sensitivities=sensitivities,
        )
        return report, {**sim, **jac_info}


def run_verification_suite() -> None:
    print("Differentiable Jacobian & Bifurcation Boundary Detector: Running verification tests...")
    analyzer = BifurcationAnalyzer()
    gcv = build_clinical_ganciclovir_spec()
    gcv_slope = torch.tensor([0.015], dtype=torch.float32)

    rep0, out0 = analyzer.analyze_regimen(
        [gcv], dosing_events=[], marrow_slopes=gcv_slope, t_end=48.0, record_dt=12.0, compute_sensitivities=False
    )
    leak = float(out0["causal_leak"].item())
    print(
        f"[+] Test 1 (Homeostasis & Causal Jacobian): max |J_PK_hem| = {leak:.2e} (exact 0) | "
        f"max Re(lambda_hem) = {rep0.max_re_lambda_hem:.4f} (<0 stable)"
    )
    assert leak == 0.0 and rep0.max_re_lambda_hem < 0.0 and not rep0.is_clinical_cliff

    doses_21d = [(12.0 * m, 0, 900.0) for m in range(42)]
    rep_norm, _ = analyzer.analyze_regimen(
        [gcv], doses_21d, gcv_slope, t_end=21 * 24.0, record_dt=12.0, gfr_scale=1.0, compute_sensitivities=True
    )
    rep_aki, _ = analyzer.analyze_regimen(
        [gcv], doses_21d, gcv_slope, t_end=21 * 24.0, record_dt=12.0, gfr_scale=0.40, compute_sensitivities=True
    )
    print(
        f"[+] Test 2a (VGCV Normal GFR): Nadir={rep_norm.anc_nadir:.2f} k/uL | "
        f"Grade3={rep_norm.grade3_neutropenia} | Cliff={rep_norm.is_clinical_cliff} | "
        f"||S_Theta||={rep_norm.sensitivity_norm:.2f}"
    )
    print(
        f"[+] Test 2b (VGCV AKI 40% GFR): Nadir={rep_aki.anc_nadir:.2f} k/uL | "
        f"Grade3={rep_aki.grade3_neutropenia} | Cliff={rep_aki.is_clinical_cliff} | "
        f"||S_Theta||={rep_aki.sensitivity_norm:.2f}"
    )
    assert not rep_norm.grade3_neutropenia and rep_aki.grade3_neutropenia and rep_aki.is_clinical_cliff

    rtv = build_clinical_ritonavir_spec()
    victim = DrugPKSpec(
        name="CYP3A4_Myelotoxic_Probe",
        mw=500.0,
        ka=1.0,
        Fa=0.80,
        Vd=60.0,
        Kp_liver=2.0,
        fu_plasma=0.10,
        CL_sec=0.5,
        Km_uM=torch.tensor([10.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([500.0, 0.0, 0.0, 0.0, 0.0]),
    )
    combo_doses = []
    for d in range(10):  # 10-day BID co-administration
        combo_doses.append((12.0 * d, 0, 100.0))  # Victim 100 mg BID
        combo_doses.append((12.0 * d, 1, 100.0))  # Ritonavir 100 mg BID

    rep_ddi, _ = analyzer.analyze_regimen(
        [victim, rtv],
        dosing_events=combo_doses,
        marrow_slopes=torch.tensor([0.25, 0.0], dtype=torch.float32),
        t_end=10 * 24.0,
        record_dt=12.0,
        compute_sensitivities=True,
    )
    grad_ki_half_rtv = float(rep_ddi.sensitivities["KI_half"][1, 0].item())
    print(
        f"[+] Test 3 (DDI-Driven Myelosuppression S_Theta): Nadir={rep_ddi.anc_nadir:.2f} k/uL | "
        f"d(ANC_nadir)/d(RTV_KI_half_3A4) = {grad_ki_half_rtv:+.4f} (>0: weaker MBI rescues ANC)"
    )
    assert math.isfinite(grad_ki_half_rtv) and grad_ki_half_rtv > 0.0

    print("[+] Differentiable Jacobian & Bifurcation Analyzer PASSED all verification tests.")


if __name__ == "__main__":
    run_verification_suite()