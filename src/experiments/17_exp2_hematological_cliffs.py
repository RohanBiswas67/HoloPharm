import importlib.util
import math
import time
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = PROJECT_ROOT / "results" / "exp2_hematological_cliffs.csv"
OUT_FIG = PROJECT_ROOT / "results" / "figures" / "exp2_hematological_cliffs.png"


def _load_friberg():
    spec = importlib.util.spec_from_file_location(
        "friberg_ode", PROJECT_ROOT / "src" / "dynamics" / "friberg_ode.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


friberg_mod = _load_friberg()
CoupledPBPKFribergODE = friberg_mod.CoupledPBPKFribergODE
build_clinical_ganciclovir_spec = friberg_mod.build_clinical_ganciclovir_spec


@torch.no_grad()
def _simulate_batched_gcv(
    model: CoupledPBPKFribergODE,
    gcv,
    gfr_batch: torch.Tensor,   
    slopes_batch: torch.Tensor,
    n_dose_days: int = 28,
    total_days: int = 28,
    dose_mg: float = 900.0,
    circ0: float = 5.0,
    record_every_h: float = 6.0,
    verbose_prefix: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    B = gfr_batch.size(0)
    device = model.pbpk.k_deg.device
    dtype = model.pbpk.k_deg.dtype

    params = model.pbpk.stack_drug_params([gcv], device, dtype)
    k_perf = model.pbpk.Q_hepatic / (model.pbpk.V_liver * float(params["Kp_liver"].min().item()))
    dt_safe = 1.0 / max(k_perf, float(params["ka"].max().item()), 1e-6)  # Exact 1.0 / max_rate

    y = torch.zeros((B, 13), device=device, dtype=dtype)
    y[:, 3:8] = 1.0
    y[:, 8:13] = circ0

    dose_umol = (dose_mg / gcv.mw) * 1000.0
    fa_dose = float(params["Fa"][0].item()) * dose_umol

    n_intervals = int(round((total_days * 24.0) / record_every_h))
    n_sub = max(1, int(math.ceil(record_every_h / dt_safe)))
    h = record_every_h / n_sub

    t_list = [0.0]
    anc_list = [y[:, 12].clone()]

    for step_idx in range(n_intervals):
        t_start = step_idx * record_every_h
        
        if t_start < n_dose_days * 24.0 - 1e-6 and abs(t_start % 12.0) < 1e-6:
            y[:, 0] = y[:, 0] + fa_dose

        t_loc = t_start
        for _ in range(n_sub):
            k1 = model.rhs(t_loc, y, params, slopes_batch, gfr_batch, circ0)
            k2 = model.rhs(t_loc + 0.5 * h, (y + 0.5 * h * k1).clamp(min=0.0), params, slopes_batch, gfr_batch, circ0)
            k3 = model.rhs(t_loc + 0.5 * h, (y + 0.5 * h * k2).clamp(min=0.0), params, slopes_batch, gfr_batch, circ0)
            k4 = model.rhs(t_loc + h, (y + h * k3).clamp(min=0.0), params, slopes_batch, gfr_batch, circ0)
            y = (y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp(min=0.0)
            t_loc += h

        t_end_step = (step_idx + 1) * record_every_h
        t_list.append(t_end_step / 24.0)
        anc_list.append(y[:, 12].clone())

        if verbose_prefix and abs(t_end_step % (7 * 24.0)) < 1e-6:
            print(f"    {verbose_prefix} Day {int(t_end_step // 24)}/{total_days} complete...", flush=True)

    return np.array(t_list, dtype=np.float32), torch.stack(anc_list, dim=0).cpu().numpy()


@torch.no_grad()
def run_experiment_2() -> None:
    t0 = time.time()
    print("Antiviral Polypharmacy Neutropenia Bifurcation Maps: ", flush=True)
    model = CoupledPBPKFribergODE()
    gcv = build_clinical_ganciclovir_spec()
    base_slope = 0.015

    gfr_scales = np.linspace(0.25, 1.00, 10)
    poly_scales = np.linspace(0.50, 2.00, 10)

    G_mesh, P_mesh = np.meshgrid(gfr_scales, poly_scales)
    gfr_batch = torch.tensor(G_mesh.reshape(-1, 1), dtype=torch.float32)
    slopes_batch = torch.tensor((P_mesh * base_slope).reshape(-1, 1), dtype=torch.float32)

    print("[*] Sweeping 10x10 = 100 28-day regimens (vectorized batched RK4)...", flush=True)
    _, anc_grid_traj = _simulate_batched_gcv(
        model, gcv, gfr_batch, slopes_batch,
        n_dose_days=28, total_days=28, record_every_h=12.0, verbose_prefix="[Grid]"
    )
    nadir_flat = anc_grid_traj.min(axis=0)
    nadir_grid = nadir_flat.reshape(len(poly_scales), len(gfr_scales))

    rows = []
    for i, p_scale in enumerate(poly_scales):
        for j, g_scale in enumerate(gfr_scales):
            nadir = float(nadir_grid[i, j])
            grade = (
                "Grade 4 (<0.5)" if nadir < 0.5
                else "Grade 3 (0.5-1.0)" if nadir < 1.0
                else "Grade 1-2 (1.0-1.5)" if nadir < 1.5
                else "Safe (>=1.5)"
            )
            rows.append({
                "eGFR_mL_min": round(float(g_scale * 120.0), 1),
                "GFR_Scale": round(float(g_scale), 3),
                "Polypharmacy_Burden": round(float(p_scale), 3),
                "ANC_Nadir_k_uL": round(nadir, 4),
                "Grade3_Cliff": nadir < 1.0,
                "Grade4_Cliff": nadir < 0.5,
                "Clinical_Status": grade,
            })

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    n_g3 = int(df["Grade3_Cliff"].sum())
    n_g4 = int(df["Grade4_Cliff"].sum())
    print(
        f"[+] Phase-space sweep complete in {time.time()-t0:.1f}s | "
        f"Grade 3 Cliffs: {n_g3}/100 | Grade 4 Severe Cliffs: {n_g4}/100",
        flush=True,
    )
    print(f"[+] Saved grid -> {OUT_CSV.relative_to(PROJECT_ROOT)}")

    regimens = [
        ("1. VGCV Prophylaxis (Normal eGFR)", 1.00, 0.50, "#2A9D8F", "-"),
        ("2. VGCV 900mg BID (Normal eGFR)",   1.00, 1.00, "#457B9D", "-"),
        ("3. VGCV 900mg BID + AKI (eGFR 48)", 0.40, 1.00, "#E76F51", "--"),
        ("4. VGCV + MMF/ZDV + AKI (eGFR 48)", 0.40, 1.60, "#D62828", "-"),
    ]
    gfr_reg = torch.tensor([[r[1]] for r in regimens], dtype=torch.float32)
    slp_reg = torch.tensor([[r[2] * base_slope] for r in regimens], dtype=torch.float32)

    print("\n[*] Simulating 4 clinical regimens (28d dosing + 14d washout)...", flush=True)
    t_days, anc_reg = _simulate_batched_gcv(
        model, gcv, gfr_reg, slp_reg,
        n_dose_days=28, total_days=42, record_every_h=6.0, verbose_prefix="[Traj]"
    )

    print("\nClinical Regime Trajectories (28d Dosing + 14d Washout): ")
    for idx, (label, _, _, _, _) in enumerate(regimens):
        anc = anc_reg[:, idx]
        nadir = float(anc.min())
        rebound = float(anc[t_days > 28.0].max())
        print(f"  {label:<38} | Nadir = {nadir:.2f} k/uL | Post-Washout Peak = {rebound:.2f} k/uL")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.2,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=220)
    fig.patch.set_facecolor("white")

    X, Y = G_mesh * 120.0, P_mesh
    levels = np.linspace(0.0, 3.0, 16)
    cf = ax1.contourf(X, Y, nadir_grid, levels=levels, cmap="RdYlBu", extend="max")
    cbar = fig.colorbar(cf, ax=ax1, pad=0.02)
    cbar.set_label(r"28-Day ANC Nadir ($\times 10^9$/L)", fontsize=9.8)

    cs3 = ax1.contour(X, Y, nadir_grid, levels=[1.0], colors=["#111111"], linewidths=2.2, linestyles=["--"])
    ax1.clabel(cs3, fmt={1.0: "Grade 3 (1.0)"}, fontsize=8.8, inline=True)
    cs4 = ax1.contour(X, Y, nadir_grid, levels=[0.5], colors=["#111111"], linewidths=2.4, linestyles=["-"])
    ax1.clabel(cs4, fmt={0.5: "Grade 4 Cliff (0.5)"}, fontsize=8.8, inline=True)

    for idx, (_, g_s, p_s, _, _) in enumerate(regimens, start=1):
        ax1.scatter([g_s * 120.0], [p_s], s=110, color="white", edgecolor="#111111", linewidth=1.6, zorder=6)
        ax1.text(g_s * 120.0, p_s, str(idx), ha="center", va="center", fontsize=8.5, fontweight="bold", zorder=7)

    ax1.set_title(r"A. 2D Neutropenia Bifurcation Surface (eGFR $\times$ Polypharmacy)", fontsize=11.0, fontweight="bold", pad=10, loc="left")
    ax1.set_xlabel("Renal Function - eGFR (mL/min)", fontsize=10.5)
    ax1.set_ylabel("Polypharmacy Marrow Burden (Relative Multiplier)", fontsize=10.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.axvspan(0, 28, color="#8D99AE", alpha=0.10, label="28-Day VGCV Regimen")
    ax2.axhline(1.0, color="#111111", linestyle="--", linewidth=1.2, label=r"Grade 3 Threshold (1.0 k/$\mu$L)")
    ax2.axhline(0.5, color="#D62828", linestyle=":", linewidth=1.5, label=r"Grade 4 Severe Cliff (0.5 k/$\mu$L)")

    for idx, (label, _, _, color, ls) in enumerate(regimens):
        ax2.plot(t_days, anc_reg[:, idx], color=color, linestyle=ls, linewidth=2.2, label=label)

    ax2.axvline(28.0, color="#111111", linestyle="-", linewidth=0.9, alpha=0.6)
    ax2.set_title("B. Coupled Friberg ANC Dynamics & G-CSF Rebound", fontsize=11.0, fontweight="bold", pad=10, loc="left")
    ax2.set_xlabel("Time (Days)", fontsize=10.5)
    ax2.set_ylabel(r"Absolute Neutrophil Count - ANC ($\times 10^9$/L)", fontsize=10.5)
    ax2.set_xlim(0, 42)
    ax2.set_ylim(0, 6.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")

    plt.tight_layout(pad=1.8)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=220)
    plt.close(fig)
    print(f"[+] Saved figure -> {OUT_FIG.relative_to(PROJECT_ROOT)} (Total: {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    run_experiment_2()