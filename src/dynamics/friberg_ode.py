import importlib.util
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from torch.utils.checkpoint import checkpoint

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_pbpk_module():
    spec = importlib.util.spec_from_file_location("pbpk_ode", PROJECT_ROOT / "src" / "dynamics" / "pbpk_ode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pbpk_mod = _load_pbpk_module()
DrugPKSpec = pbpk_mod.DrugPKSpec
MultiDrugPBPKODE = pbpk_mod.MultiDrugPBPKODE


class FribergHematopoiesisODE(nn.Module):
    def __init__(
        self,
        circ0: float = 5.0,
        mtt_h: float = 125.0,
        gamma: float = 0.17,
        emax_marrow: float = 1.0,
    ) -> None:
        super().__init__()
        self.circ0 = circ0
        self.mtt_h = mtt_h
        self.k_tr = 4.0 / mtt_h
        self.gamma = gamma
        self.emax_marrow = emax_marrow

    def marrow_suppression(
        self,
        C_plasma: torch.Tensor,
        fu: torch.Tensor,
        marrow_slopes: torch.Tensor,
    ) -> torch.Tensor:
        drive = (marrow_slopes * fu * C_plasma.clamp(min=0.0)).sum(dim=-1)
        return self.emax_marrow * drive / (1.0 + drive)

    def rhs(
        self,
        y_hem: torch.Tensor,
        C_plasma: torch.Tensor,
        fu: torch.Tensor,
        marrow_slopes: torch.Tensor,
        circ0: Optional[float] = None,
    ) -> torch.Tensor:
        c0 = self.circ0 if circ0 is None else circ0
        P_prol = y_hem[..., 0].clamp(min=1e-4)
        T1 = y_hem[..., 1].clamp(min=1e-4)
        T2 = y_hem[..., 2].clamp(min=1e-4)
        T3 = y_hem[..., 3].clamp(min=1e-4)
        Circ = y_hem[..., 4].clamp(min=1e-3)

        e_marrow = self.marrow_suppression(C_plasma, fu, marrow_slopes)
        feedback = torch.pow((c0 / Circ).clamp(min=0.1, max=20.0), self.gamma)

        dP = self.k_tr * P_prol * (1.0 - e_marrow) * feedback - self.k_tr * P_prol
        dT1 = self.k_tr * (P_prol - T1)
        dT2 = self.k_tr * (T1 - T2)
        dT3 = self.k_tr * (T2 - T3)
        dCirc = self.k_tr * (T3 - Circ)

        return torch.stack([dP, dT1, dT2, dT3, dCirc], dim=-1)


class CoupledPBPKFribergODE(nn.Module):
    def __init__(
        self,
        pbpk: Optional[MultiDrugPBPKODE] = None,
        friberg: Optional[FribergHematopoiesisODE] = None,
    ) -> None:
        super().__init__()
        self.pbpk = pbpk if pbpk is not None else MultiDrugPBPKODE()
        self.friberg = friberg if friberg is not None else FribergHematopoiesisODE()

    def rhs(
        self,
        t: float,
        y_full: torch.Tensor,
        params: Dict[str, torch.Tensor],
        marrow_slopes: torch.Tensor,
        gfr_scale: torch.Tensor | float = 1.0,
        circ0: Optional[float] = None,
    ) -> torch.Tensor:
        n_drugs = params["ka"].size(0)
        pk_dim = 3 * n_drugs + 5
        y_pk = y_full[..., :pk_dim]
        y_hem = y_full[..., pk_dim:]

        dy_pk = self.pbpk.rhs(t, y_pk, params, gfr_scale=gfr_scale)
        C_plasma = y_pk[..., n_drugs : 2 * n_drugs]
        dy_hem = self.friberg.rhs(y_hem, C_plasma, params["fu"], marrow_slopes, circ0=circ0)
        return torch.cat([dy_pk, dy_hem], dim=-1)

    def _rk4_step(
        self,
        t: float,
        y: torch.Tensor,
        dt: float,
        params: Dict[str, torch.Tensor],
        marrow_slopes: torch.Tensor,
        gfr_scale: torch.Tensor | float,
        circ0: float,
    ) -> torch.Tensor:
        k1 = self.rhs(t, y, params, marrow_slopes, gfr_scale, circ0)
        k2 = self.rhs(t + 0.5 * dt, (y + 0.5 * dt * k1).clamp(min=0.0), params, marrow_slopes, gfr_scale, circ0)
        k3 = self.rhs(t + 0.5 * dt, (y + 0.5 * dt * k2).clamp(min=0.0), params, marrow_slopes, gfr_scale, circ0)
        k4 = self.rhs(t + dt, (y + dt * k3).clamp(min=0.0), params, marrow_slopes, gfr_scale, circ0)
        return (y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp(min=0.0)

    def simulate(
        self,
        drugs: List[DrugPKSpec],
        dosing_events: List[Tuple[float, int, float]],
        marrow_slopes: torch.Tensor,
        t_end: float,
        dt: float = 0.25,
        record_dt: float = 2.0,
        gfr_scale: torch.Tensor | float = 1.0,
        circ0: float = 5.0,
        params_override: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        device = self.pbpk.k_deg.device
        dtype = self.pbpk.k_deg.dtype
        n_drugs = len(drugs)
        pk_dim = 3 * n_drugs + 5

        params = params_override if params_override is not None else self.pbpk.stack_drug_params(drugs, device, dtype)
        slopes = marrow_slopes.to(device=device, dtype=dtype)
        gfr_t = torch.as_tensor(gfr_scale, device=device, dtype=dtype)
        param_keys = list(params.keys())
        param_vals = [params[k] for k in param_keys]

        k_perf = self.pbpk.Q_hepatic / (self.pbpk.V_liver * float(params["Kp_liver"].detach().min().item()))
        k_met = float(((params["Vmax"] * params["fu"].unsqueeze(-1)) / (params["Km"] * self.pbpk.V_liver)).detach().sum(dim=-1).max().item())
        max_kinact = float(params["k_inact"].detach().max().item())
        max_rate = max(k_perf + k_met, max_kinact, float(params["ka"].detach().max().item()), 1e-6)
        dt_safe = min(dt, 1.0 / max_rate)

        y = torch.zeros(pk_dim + 5, device=device, dtype=dtype)
        y[3 * n_drugs : pk_dim] = 1.0
        y[pk_dim:] = circ0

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
                t0_int = t_curr

                def _step_interval(y_in, sl_in, gfr_in, *p_vals):
                    p_dict = dict(zip(param_keys, p_vals))
                    y_loc = y_in
                    t_loc = t0_int
                    for _ in range(n_sub):
                        y_loc = self._rk4_step(t_loc, y_loc, h, p_dict, sl_in, gfr_in, circ0)
                        t_loc += h
                    return y_loc

                if torch.is_grad_enabled() and n_sub > 1 and (
                    y.requires_grad or slopes.requires_grad or gfr_t.requires_grad
                    or any(p.requires_grad for p in param_vals)
                ):
                    y = checkpoint(_step_interval, y, slopes, gfr_t, *param_vals, use_reentrant=True)
                else:
                    y = _step_interval(y, slopes, gfr_t, *param_vals)
                t_curr = t_next

            if t_next in dose_map:
                dose_vec = torch.zeros_like(y)
                for d_idx, d_umol in dose_map[t_next]:
                    dose_vec[d_idx] = dose_vec[d_idx] + params["Fa"][d_idx] * d_umol
                y = y + dose_vec

            if t_next in rec_set:
                times_out.append(t_next)
                states_out.append(y)

        traj = torch.stack(states_out, dim=0)  # (T, 3N + 10)
        t_tensor = torch.tensor(times_out, device=device, dtype=dtype)
        anc = traj[:, pk_dim + 4]

        beta = 12.0
        anc_nadir_soft = -(1.0 / beta) * torch.logsumexp(-beta * anc, dim=0) + math.log(len(times_out)) / beta

        return {
            "t_h": t_tensor,
            "y_full": traj,
            "C_plasma": traj[:, n_drugs : 2 * n_drugs],
            "E_pool": traj[:, 3 * n_drugs : pk_dim],
            "y_hem": traj[:, pk_dim:],
            "ANC": anc,
            "ANC_nadir": anc.min(),
            "ANC_nadir_soft": anc_nadir_soft,
        }


def build_clinical_ganciclovir_spec() -> DrugPKSpec:
    return DrugPKSpec(
        name="Valganciclovir_GCV",
        mw=255.23,
        ka=0.9,
        Fa=0.60,
        Vd=48.0,
        Kp_liver=1.0,
        fu_plasma=0.98,
        CL_sec=3.5,        # Total normal renal CL ~ 7.2*0.98 + 3.5 = 10.5 L/h (t1/2 ~ 3.2 h)
        Ki_trans_uM=1e6,
    )


def run_verification_suite() -> None:
    print("Coupled PBPK + 5-Compartment Friberg Hematopoiesis ODE: Running verification tests...")
    model = CoupledPBPKFribergODE()
    gcv = build_clinical_ganciclovir_spec()
    gcv_slope = torch.tensor([0.015], dtype=torch.float32)  

    res0 = model.simulate([gcv], dosing_events=[], marrow_slopes=gcv_slope, t_end=168.0, record_dt=12.0)
    err_anc = float((res0["ANC"] - 5.0).abs().max().item())
    print(f"[+] Test 1 (Homeostasis): max |ANC - 5.0| = {err_anc:.2e} k/uL")
    assert err_anc < 1e-5

    doses_21d = [(12.0 * m, 0, 900.0) for m in range(42)]  
    res_norm = model.simulate([gcv], doses_21d, marrow_slopes=gcv_slope, t_end=35 * 24.0, record_dt=6.0, gfr_scale=1.0)
    res_aki = model.simulate([gcv], doses_21d, marrow_slopes=gcv_slope, t_end=35 * 24.0, record_dt=6.0, gfr_scale=0.40)

    nadir_norm = float(res_norm["ANC_nadir"].item())
    nadir_aki = float(res_aki["ANC_nadir"].item())
    print(
        f"[+] Test 2 (Belga 2024 / Galar 2021 VGCV +/- AKI): "
        f"Normal GFR Nadir = {nadir_norm:.2f} k/uL | AKI (GFR=40%) Nadir = {nadir_aki:.2f} k/uL"
    )
    assert nadir_aki < nadir_norm and nadir_aki < 1.0  # AKI pushes into Grade 3/4 neutropenia (<1.0 k/uL)

    anc_post = res_aki["ANC"][res_aki["t_h"] > 21 * 24.0]
    rebound_max = float(anc_post.max().item())
    print(f"[+] Test 3 (Friberg G-CSF Feedback Rebound): Nadir = {nadir_aki:.2f} -> Post-Washout Peak = {rebound_max:.2f} k/uL")
    assert rebound_max > nadir_aki + 1.5

    slope_t = torch.tensor([0.015], dtype=torch.float32, requires_grad=True)
    gfr_t = torch.tensor(0.50, dtype=torch.float32, requires_grad=True)
    doses_14d = [(12.0 * m, 0, 900.0) for m in range(28)]
    res_grad = model.simulate([gcv], doses_14d, marrow_slopes=slope_t, t_end=14 * 24.0, record_dt=6.0, gfr_scale=gfr_t)
    res_grad["ANC_nadir_soft"].backward()
    g_slope = float(slope_t.grad.item())
    g_gfr = float(gfr_t.grad.item())
    print(
        f"[+] Test 4 (End-to-End Autograd): d(ANC_nadir)/d(Slope) = {g_slope:.3f} (<0), "
        f"d(ANC_nadir)/d(GFR) = {g_gfr:.3f} (>0)"
    )
    assert math.isfinite(g_slope) and g_slope < 0.0
    assert math.isfinite(g_gfr) and g_gfr > 0.0

    print("[+] Coupled PBPK + Friberg Hematopoiesis ODE PASSED all verification tests.")


if __name__ == "__main__":
    run_verification_suite()