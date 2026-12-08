import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

ISOFORMS = ["CYP3A4", "CYP2D6", "CYP2C9", "CYP2C19", "CYP1A2"]

DEFAULT_K_DEG_H = torch.tensor(
    [
        math.log(2.0) / (2.30 * 24.0),  # CYP3A4: 0.01256 h^-1 (t1/2 = 2.30 d)
        math.log(2.0) / 51.0,           # CYP2D6: ~51 h
        math.log(2.0) / 104.0,          # CYP2C9: ~104 h
        math.log(2.0) / 26.0,           # CYP2C19: ~26 h
        math.log(2.0) / 39.0,           # CYP1A2: ~39 h
    ],
    dtype=torch.float32,
)


@dataclass
class DrugPKSpec:
    name: str
    mw: float                           # g/mol (for mg -> umol dose conversion)
    ka: float = 1.0                     # First-order gut absorption rate (h^-1)
    Fa: float = 0.85                    # Fraction absorbed from gut
    Vd: float = 70.0                    # Apparent systemic volume of distribution (L)
    Kp_liver: float = 2.0               # Liver-to-plasma partition coefficient
    fu_plasma: float = 0.10             # Unbound fraction in plasma
    CL_sec: float = 0.0                 # Active renal tubular secretion clearance (L/h)
    Ki_trans_uM: float = 1e6            # Renal transporter inhibition Ki (uM; 1e6 = no inhibition)
    CL_int_gut_3A4: float = 0.0         # Intestinal-wall CYP3A4 intrinsic clearance (L/h; 0.0 -> F_g = 1.0)

    # 5-CYP isoform tensors: [CYP3A4, CYP2D6, CYP2C9, CYP2C19, CYP1A2]
    Km_uM: Optional[torch.Tensor] = None        # Michaelis constant (uM)
    Vmax_umol_h: Optional[torch.Tensor] = None  # Scaled hepatic Vmax (umol/h)
    Ki_uM: Optional[torch.Tensor] = None        # Reversible competitive Ki (uM)
    KI_half_uM: Optional[torch.Tensor] = None   # MBI half-maximal inactivation conc (uM)
    k_inact_h: Optional[torch.Tensor] = None    # MBI max inactivation rate (h^-1)
    Emax_ind: Optional[torch.Tensor] = None     # Max transcriptional induction fold
    EC50_ind_uM: Optional[torch.Tensor] = None  # Induction EC50 (uM)

    def to_tensors(self, device: torch.device, dtype: torch.dtype = torch.float32) -> Dict[str, torch.Tensor]:
        def _as_t(val, default_val):
            if val is None:
                return torch.full((5,), default_val, device=device, dtype=dtype)
            if isinstance(val, torch.Tensor):
                return val.to(device=device, dtype=dtype)
            return torch.tensor(val, device=device, dtype=dtype)

        return {
            "ka": torch.as_tensor(self.ka, device=device, dtype=dtype),
            "Fa": torch.as_tensor(self.Fa, device=device, dtype=dtype),
            "Vd": torch.as_tensor(self.Vd, device=device, dtype=dtype),
            "Kp_liver": torch.as_tensor(self.Kp_liver, device=device, dtype=dtype),
            "fu": torch.as_tensor(self.fu_plasma, device=device, dtype=dtype),
            "CL_sec": torch.as_tensor(self.CL_sec, device=device, dtype=dtype),
            "Ki_trans": torch.as_tensor(self.Ki_trans_uM, device=device, dtype=dtype),
            "Km": _as_t(self.Km_uM, 100.0),
            "Vmax": _as_t(self.Vmax_umol_h, 0.0),
            "Ki": _as_t(self.Ki_uM, 1e6),
            "KI_half": _as_t(self.KI_half_uM, 1e6),
            "k_inact": _as_t(self.k_inact_h, 0.0),
            "Emax_ind": _as_t(self.Emax_ind, 0.0),
            "EC50_ind": _as_t(self.EC50_ind_uM, 1e6),
            "CL_int_gut": torch.as_tensor(self.CL_int_gut_3A4, device=device, dtype=dtype),
        }


class MultiDrugPBPKODE(nn.Module):
    def __init__(
        self,
        V_liver: float = 1.5,          
        Q_hepatic: float = 90.0,       
        Q_gut: float = 18.0,
        gfr_L_h: float = 7.2,          
        k_deg_h: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.V_liver = V_liver
        self.Q_hepatic = Q_hepatic
        self.Q_gut = Q_gut
        self.gfr_L_h = gfr_L_h
        self.register_buffer("k_deg", DEFAULT_K_DEG_H.clone() if k_deg_h is None else k_deg_h.clone())

    @staticmethod
    def stack_drug_params(
        drugs: List[DrugPKSpec], device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Dict[str, torch.Tensor]:
        """Stacks N DrugPKSpec objects into contiguous (N,) and (N, 5) differentiable tensors."""
        t_list = [d.to_tensors(device, dtype) for d in drugs]
        keys = t_list[0].keys()
        return {k: torch.stack([t[k] for t in t_list], dim=0) for k in keys}

    def rhs(
        self,
        t: float,
        y_pk: torch.Tensor,
        params: Dict[str, torch.Tensor],
        gfr_scale: float = 1.0,
    ) -> torch.Tensor:
        n_drugs = params["ka"].size(0)
        A_gut = y_pk[..., :n_drugs].clamp(min=0.0)
        C_plasma = y_pk[..., n_drugs : 2 * n_drugs].clamp(min=0.0)
        C_liver = y_pk[..., 2 * n_drugs : 3 * n_drugs].clamp(min=0.0)
        E_pool = y_pk[..., 3 * n_drugs : 3 * n_drugs + 5].clamp(min=1e-4)

        ka = params["ka"]
        Vd = params["Vd"]
        Kp = params["Kp_liver"]
        fu = params["fu"]
        CL_sec = params["CL_sec"]
        Ki_tr = params["Ki_trans"]
        CL_int_gut = params["CL_int_gut"]

        Km = params["Km"]
        Vmax = params["Vmax"]
        Ki = params["Ki"]
        KI_half = params["KI_half"]
        k_inact = params["k_inact"]
        Emax_ind = params["Emax_ind"]
        EC50_ind = params["EC50_ind"]

        Cu_liver = fu * C_liver
        Cu_plasma = fu * C_plasma

        dA_gut = -ka * A_gut


        comp_terms = Cu_liver.unsqueeze(-1) / Ki.clamp(min=1e-6) 
        comp_factor = 1.0 + comp_terms.sum(dim=-2, keepdim=True)

        Cu_exp = Cu_liver.unsqueeze(-1)
        E_exp = E_pool.unsqueeze(-2)
        v_met_ik = (Vmax * E_exp * Cu_exp) / (Km * comp_factor + Cu_exp + 1e-12)
        v_met_total = v_met_ik.sum(dim=-1)

        comp_3a4 = comp_factor[..., 0, 0].unsqueeze(-1)           
        E_3a4 = E_pool[..., 0].unsqueeze(-1)                      
        Fg = self.Q_gut / (self.Q_gut + CL_int_gut * E_3a4 / comp_3a4)  

        dC_liver = (
            ka * A_gut * Fg
            + self.Q_hepatic * (C_plasma - C_liver / Kp)
            - v_met_total
        ) / self.V_liver

        tr_ratio = Cu_plasma / Ki_tr.clamp(min=1e-6)
        total_tr_inh = tr_ratio.sum(dim=-1, keepdim=True) - tr_ratio 
        CL_renal = (self.gfr_L_h * gfr_scale) * fu + CL_sec / (1.0 + total_tr_inh)

        dC_plasma = (
            self.Q_hepatic * (C_liver / Kp - C_plasma)
            - CL_renal * C_plasma
        ) / Vd

        ind_rate = (Emax_ind * Cu_exp / (EC50_ind + Cu_exp + 1e-12)).sum(dim=-2)
        mbi_rate = (k_inact * Cu_exp / (KI_half + Cu_exp + 1e-12)).sum(dim=-2)  

        k_deg = self.k_deg.to(device=y_pk.device, dtype=y_pk.dtype)
        dE_pool = k_deg * (1.0 + ind_rate) - (k_deg + mbi_rate) * E_pool

        return torch.cat([dA_gut, dC_plasma, dC_liver, dE_pool], dim=-1)

    def _rk4_step(
        self,
        t: float,
        y: torch.Tensor,
        dt: float,
        params: Dict[str, torch.Tensor],
        gfr_scale: float,
    ) -> torch.Tensor:
        k1 = self.rhs(t, y, params, gfr_scale)
        k2 = self.rhs(t + 0.5 * dt, (y + 0.5 * dt * k1).clamp(min=0.0), params, gfr_scale)
        k3 = self.rhs(t + 0.5 * dt, (y + 0.5 * dt * k2).clamp(min=0.0), params, gfr_scale)
        k4 = self.rhs(t + dt, (y + dt * k3).clamp(min=0.0), params, gfr_scale)
        y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_next.clamp(min=0.0)

    def simulate(
        self,
        drugs: List[DrugPKSpec],
        dosing_events: List[Tuple[float, int, float]],
        t_end: float,
        dt: float = 0.1,
        record_dt: float = 0.5,
        gfr_scale: float = 1.0,
        params_override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        device = self.k_deg.device
        dtype = self.k_deg.dtype
        n_drugs = len(drugs)
        params = params_override if params_override is not None else self.stack_drug_params(drugs, device, dtype)

        k_perf = self.Q_hepatic / (self.V_liver * float(params["Kp_liver"].detach().min().item()))
        k_met = float(((params["Vmax"] * params["fu"].unsqueeze(-1)) / (params["Km"] * self.V_liver)).detach().sum(dim=-1).max().item())
        max_kinact = float(params["k_inact"].detach().max().item())
        max_rate = max(k_perf + k_met, max_kinact, float(params["ka"].detach().max().item()), 1e-6)
        dt_safe = min(dt, 1.0 / max_rate)

        y = torch.zeros(3 * n_drugs + 5, device=device, dtype=dtype)
        y[3 * n_drugs :] = 1.0

        dose_map: Dict[float, List[Tuple[int, float]]] = {}
        for t_ev, d_idx, dose_mg in dosing_events:
            if 0.0 <= t_ev < t_end:
                dose_umol = (dose_mg / drugs[d_idx].mw) * 1000.0
                dose_map.setdefault(round(float(t_ev), 6), []).append((d_idx, dose_umol))

        rec_times = [round(i * record_dt, 6) for i in range(int(math.floor(t_end / record_dt)) + 1)]
        if rec_times[-1] < round(t_end, 6):
            rec_times.append(round(t_end, 6))
        rec_set = set(rec_times)
        breakpoints = sorted(set(rec_times) | set(dose_map.keys()))

        times_out: List[float] = []
        states_out: List[torch.Tensor] = []

        t_curr = 0.0
        for t_next in breakpoints:
            span = t_next - t_curr
            if span > 1e-9:
                n_sub = max(1, int(math.ceil(span / dt_safe)))
                h = span / n_sub
                for _ in range(n_sub):
                    y = self._rk4_step(t_curr, y, h, params, gfr_scale)
                    t_curr += h
                t_curr = t_next

            if t_next in dose_map:
                dose_vec = torch.zeros_like(y)
                for d_idx, d_umol in dose_map[t_next]:
                    dose_vec[d_idx] = dose_vec[d_idx] + params["Fa"][d_idx] * d_umol
                y = y + dose_vec

            if t_next in rec_set:
                times_out.append(t_next)
                states_out.append(y)

        traj = torch.stack(states_out, dim=0)  # (T, 3N + 5)
        t_tensor = torch.tensor(times_out, device=device, dtype=dtype)
        return {
            "t_h": t_tensor,
            "y_pk": traj,
            "A_gut": traj[:, :n_drugs],
            "C_plasma": traj[:, n_drugs : 2 * n_drugs],
            "C_liver": traj[:, 2 * n_drugs : 3 * n_drugs],
            "E_pool": traj[:, 3 * n_drugs : 3 * n_drugs + 5],
        }


def build_clinical_ritonavir_spec() -> DrugPKSpec:
    return DrugPKSpec(
        name="Ritonavir",
        mw=720.95,
        ka=0.8,
        Fa=0.75,
        Vd=28.0,
        Kp_liver=3.0,
        fu_plasma=0.005,
        CL_sec=4.2,
        Ki_trans_uM=0.20,
        Km_uM=torch.tensor([0.068, 1.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([12.0, 1.0, 0.0, 0.0, 0.0]),
        Ki_uM=torch.tensor([0.030, 2.5, 1e6, 1e6, 1e6]),
        KI_half_uM=torch.tensor([0.031, 1e6, 1e6, 1e6, 1e6]),
        k_inact_h=torch.tensor([0.242 * 60.0, 0.0, 0.0, 0.0, 0.0]),  # 14.52 h^-1
        Emax_ind=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0]),  # Acute 5-day regime (induction negligible <5d)
        EC50_ind_uM=torch.tensor([1.0, 1e6, 1e6, 1e6, 1e6]),
    )


def build_clinical_nirmatrelvir_spec() -> DrugPKSpec:
    return DrugPKSpec(
        name="Nirmatrelvir",
        mw=499.54,
        ka=1.2,
        Fa=0.70,
        Vd=95.0,
        Kp_liver=1.8,
        fu_plasma=0.310,
        CL_sec=1.3,        # Renal clearance ~3.5 L/h total (GFR*fu = 2.23 + CL_sec = 1.3)
        Ki_trans_uM=20.0,
        Km_uM=torch.tensor([12.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([600.0, 0.0, 0.0, 0.0, 0.0]),  # High CYP3A4 CL ~ 65 L/h unboosted
        Ki_uM=torch.tensor([15.0, 1e6, 1e6, 1e6, 1e6]),
        KI_half_uM=torch.tensor([25.0, 1e6, 1e6, 1e6, 1e6]),
        k_inact_h=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0]),
    )


def run_verification_suite() -> None:
    print("Differentiable Multi-Drug PBPK & 5-CYP ODE Engine: Running Verification Suite...")
    pbpk = MultiDrugPBPKODE()
    rtv = build_clinical_ritonavir_spec()
    nirm = build_clinical_nirmatrelvir_spec()

    res0 = pbpk.simulate([rtv], dosing_events=[], t_end=48.0, record_dt=4.0)
    err_c = float(res0["C_plasma"].abs().max().item())
    err_e = float((res0["E_pool"] - 1.0).abs().max().item())
    print(f"[+] Test 1 (Homeostasis): max |C| = {err_c:.2e}, max |E - 1| = {err_e:.2e}")
    assert err_c < 1e-6 and err_e < 1e-6

    rtv_doses = [(12.0 * m, 0, 100.0) for m in range(10)] 
    res_rtv = pbpk.simulate([rtv], dosing_events=rtv_doses, t_end=216.0, record_dt=1.0)
    e3a4 = res_rtv["E_pool"][:, 0]
    e_day5 = float(e3a4[120].item())
    e_day7 = float(e3a4[168].item())
    e_day9 = float(e3a4[216].item())
    
    k_rec_est = -math.log((1.0 - e_day9) / max(1.0 - e_day7, 1e-6)) / 48.0
    t_half_rec_days = (math.log(2.0) / k_rec_est) / 24.0
    print(
        f"[+] Test 2 (Rohr 2024 RTV 5d BID): CYP3A4 Pool Day5={e_day5*100:.1f}%, "
        f"Day7={e_day7*100:.1f}%, Day9={e_day9*100:.1f}% | Recovery t1/2 = {t_half_rec_days:.2f} days (Target: 2.30 d)"
    )
    assert e_day5 < 0.15 and abs(t_half_rec_days - 2.30) < 0.25

    res_alone = pbpk.simulate([nirm], dosing_events=[(0.0, 0, 300.0)], t_end=48.0, record_dt=0.5)
    auc_alone = float(torch.trapezoid(res_alone["C_plasma"][:, 0], res_alone["t_h"]).item())

    combo_doses = [(0.0, 1, 100.0), (12.0, 1, 100.0), (24.0, 1, 100.0), (36.0, 1, 100.0), (24.0, 0, 300.0)]
    res_combo = pbpk.simulate([nirm, rtv], dosing_events=combo_doses, t_end=72.0, record_dt=0.5)
    mask_post = res_combo["t_h"] >= 24.0
    auc_combo = float(torch.trapezoid(res_combo["C_plasma"][mask_post, 0], res_combo["t_h"][mask_post]).item())
    aucr = auc_combo / max(auc_alone, 1e-6)
    print(
        f"[+] Test 3 (Gerhart 2024 Nirmatrelvir +/- RTV): AUC_alone={auc_alone:.2f} uM*h, "
        f"AUC_boosted={auc_combo:.2f} uM*h | Boost Ratio = {aucr:.2f}x (Clinical Target: ~7-8x)"
    )
    assert 4.0 <= aucr <= 12.0

    params = pbpk.stack_drug_params([nirm, rtv], device=torch.device("cpu"))
    params["KI_half"] = params["KI_half"].clone().detach().requires_grad_(True)
    res_grad = pbpk.simulate(
        [nirm, rtv],
        dosing_events=[(0.0, 1, 100.0), (12.0, 1, 100.0), (12.0, 0, 300.0)],
        t_end=36.0,
        record_dt=1.0,
        params_override=params,
    )
    auc_nirm_t = torch.trapezoid(res_grad["C_plasma"][:, 0], res_grad["t_h"])
    auc_nirm_t.backward()
    grad_ki_half = float(params["KI_half"].grad[1, 0].item())
    print(f"[+] Test 4 (End-to-End Autograd): d(AUC_nirm) / d(RTV_KI_half_3A4) = {grad_ki_half:.4f} (expected < 0)")
    assert math.isfinite(grad_ki_half) and grad_ki_half < 0.0

    print("[+] Multi-Drug PBPK & 5-CYP ODE Engine PASSED all verification tests.")


if __name__ == "__main__":
    run_verification_suite()