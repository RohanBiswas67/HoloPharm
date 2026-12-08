import importlib.util
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RES_DIR = PROJECT_ROOT / "results"
FIG_DIR = RES_DIR / "figures"

plt.rcParams.update({
    "font.family": "sans-serif",
    "axes.edgecolor": "#111111",
    "axes.linewidth": 1.2,
})


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pbpk_mod = _load_module("pbpk_ode", "src/dynamics/pbpk_ode.py")
friberg_mod = _load_module("friberg_ode", "src/dynamics/friberg_ode.py")
exp2_mod = _load_module("exp2_mod", "src/experiments/17_exp2_hematological_cliffs.py")
exp3_mod = _load_module("exp3_mod", "src/experiments/18_exp3_counterfactual_rescue.py")


@torch.no_grad()
def polish_fig1() -> None:
    print("Polishing Figure 1 (exp1_cyp_recovery_cliffs.png)...", flush=True)
    df = pd.read_csv(RES_DIR / "exp1_cyp_recovery_cliffs.csv")
    gmfe = float(np.power(10.0, np.mean(np.abs(np.log10(df["Pred_AUCR"] / df["Obs_AUCR"])))))

    pbpk = pbpk_mod.MultiDrugPBPKODE()
    rtv = pbpk_mod.build_clinical_ritonavir_spec()
    rtv_doses_5d = [(12.0 * m, 0, 100.0) for m in range(10)]
    res_rec = pbpk.simulate([rtv], dosing_events=rtv_doses_5d, t_end=12 * 24.0, dt=0.1, record_dt=1.0)
    t_days = res_rec["t_h"].numpy() / 24.0
    e_3a4_pct = res_rec["E_pool"][:, 0].numpy() * 100.0

    e_day8 = float(e_3a4_pct[8 * 24])
    e_day10 = float(e_3a4_pct[10 * 24])
    k_rec = -math.log((100.0 - e_day10) / max(100.0 - e_day8, 1e-6)) / 48.0
    t_half_rec_d = (math.log(2.0) / k_rec) / 24.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    ax1.axvspan(0, 5, color="#E63946", alpha=0.10, label="RTV 100 mg BID (Days 0-5)")
    ax1.plot(t_days, e_3a4_pct, color="#111111", linewidth=2.4, label="Predicted Hepatic CYP3A4 (%)")
    ax1.axvline(5.0, color="#E63946", linestyle="--", linewidth=1.2)
    ax1.scatter([8.0], [27.0], color="#E63946", s=55, zorder=5, marker="s", label="Clinical Day 3 Post-Stop (~27%)")
    ax1.set_title("A. Hepatic CYP3A4 MBI Collapse & Recovery", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax1.set_xlabel("Time (Days)", fontsize=10.5)
    ax1.set_ylabel("Active Hepatic CYP3A4 Pool (%)", fontsize=10.5)
    ax1.set_xlim(0, 12)
    ax1.set_ylim(-2, 105)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(
        6.0, 80, f"Recovery $t_{{1/2}}$ = {t_half_rec_d:.2f} d\n(Clinical: 2.30 $\\pm$ 0.89 d)",
        fontsize=9.5, bbox=dict(boxstyle="square,pad=0.35", facecolor="#F4F4F4", edgecolor="#111111", linewidth=0.9),
    )
    ax1.legend(frameon=False, fontsize=8.8, loc="lower right")

    grid = np.logspace(0, 2, 100)
    ax2.fill_between(grid, grid / 2.0, grid * 2.0, color="#457B9D", alpha=0.14, label="FDA 2-Fold Acceptance Band")
    ax2.plot(grid, grid, color="#111111", linestyle="-", linewidth=1.4, label="Unity (Pred = Obs)")
    ax2.plot(grid, grid * 2.0, color="#457B9D", linestyle=":", linewidth=1.0)
    ax2.plot(grid, grid / 2.0, color="#457B9D", linestyle=":", linewidth=1.0)

    ax2.scatter(df["Obs_AUCR"], df["Pred_AUCR"], color="#E63946", edgecolor="#111111", s=70, zorder=5, linewidth=1.0)

    offsets = {
        "Apixaban": (-4, 10, "left"),
        "Edoxaban": (8, -14, "left"),
        "Rivaroxaban": (0, 10, "center"),
        "Cyclosporine": (-8, 10, "right"),
        "Nirmatrelvir": (8, -12, "left"),
        "Midazolam": (0, 10, "center"),
        "Tacrolimus": (-4, -15, "center"),
    }
    for _, r in df.iterrows():
        dx, dy, ha = offsets.get(r["Drug"], (0, 10, "center"))
        ax2.annotate(
            r["Drug"],
            xy=(r["Obs_AUCR"], r["Pred_AUCR"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6,
            ha=ha,
            color="#111111",
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1.0, 100.0)
    ax2.set_ylim(1.0, 100.0)
    ax2.set_title(f"B. Asymmetric DDI Exposure Cliffs (GMFE = {gmfe:.2f})", fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax2.set_xlabel("Observed Clinical AUCR (Fold-Change)", fontsize=10.5)
    ax2.set_ylabel("Predicted Stage III PBPK AUCR (Fold-Change)", fontsize=10.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper left")

    plt.tight_layout(pad=1.8)
    plt.savefig(FIG_DIR / "exp1_cyp_recovery_cliffs.png", dpi=300)
    plt.close(fig)
    print("    [+] Saved polished exp1_cyp_recovery_cliffs.png", flush=True)


@torch.no_grad()
def polish_fig2() -> None:
    print("Polishing Figure 2 (exp2_hematological_cliffs.png)...", flush=True)
    df = pd.read_csv(RES_DIR / "exp2_hematological_cliffs.csv")
    piv = df.pivot(index="Polypharmacy_Burden", columns="eGFR_mL_min", values="ANC_Nadir_k_uL")
    X, Y = np.meshgrid(piv.columns.to_numpy(), piv.index.to_numpy())
    nadir_grid = piv.to_numpy()

    model = friberg_mod.CoupledPBPKFribergODE()
    gcv = friberg_mod.build_clinical_ganciclovir_spec()
    base_slope = 0.015

    regimens = [
        ("1. VGCV Prophylaxis (Normal eGFR)", 1.00, 0.50, "#2A9D8F", "-"),
        ("2. VGCV 900mg BID (Normal eGFR)",   1.00, 1.00, "#457B9D", "-"),
        ("3. VGCV 900mg BID + AKI (eGFR 48)", 0.40, 1.00, "#E76F51", "--"),
        ("4. VGCV + MMF/ZDV + AKI (eGFR 48)", 0.40, 1.60, "#D62828", "-"),
    ]
    gfr_reg = torch.tensor([[r[1]] for r in regimens], dtype=torch.float32)
    slp_reg = torch.tensor([[r[2] * base_slope] for r in regimens], dtype=torch.float32)
    t_days, anc_reg = exp2_mod._simulate_batched_gcv(
        model, gcv, gfr_reg, slp_reg, n_dose_days=28, total_days=42, record_every_h=6.0
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    levels = np.linspace(0.0, 3.0, 16)
    cf = ax1.contourf(X, Y, nadir_grid, levels=levels, cmap="RdYlBu", extend="max")
    cbar = fig.colorbar(cf, ax=ax1, pad=0.03)
    cbar.set_label(r"28-Day ANC Nadir ($\times 10^9$/L)", fontsize=9.8)

    cs3 = ax1.contour(X, Y, nadir_grid, levels=[1.0], colors=["#111111"], linewidths=2.2, linestyles=["--"])
    ax1.clabel(cs3, fmt={1.0: "Grade 3 (1.0)"}, fontsize=8.8, inline=True)
    cs4 = ax1.contour(X, Y, nadir_grid, levels=[0.5], colors=["#111111"], linewidths=2.4, linestyles=["-"])
    ax1.clabel(cs4, fmt={0.5: "Grade 4 Cliff (0.5)"}, fontsize=8.8, inline=True)

    for idx, (_, g_s, p_s, _, _) in enumerate(regimens, start=1):
        ax1.scatter(
            [g_s * 120.0], [p_s], s=125, color="white", edgecolor="#111111",
            linewidth=1.6, zorder=6, clip_on=False,
        )
        ax1.text(
            g_s * 120.0, p_s, str(idx), ha="center", va="center",
            fontsize=8.5, fontweight="bold", zorder=7, clip_on=False,
        )

    ax1.set_xlim(30, 123)
    ax1.set_ylim(0.47, 2.0)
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
    ax2.set_ylim(0, 6.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.94,
        fontsize=8.0, loc="upper center", bbox_to_anchor=(0.45, 0.99),
    )

    plt.tight_layout(pad=1.8)
    plt.savefig(FIG_DIR / "exp2_hematological_cliffs.png", dpi=300)
    plt.close(fig)
    print("    [+] Saved polished exp2_hematological_cliffs.png", flush=True)


@torch.no_grad()
def polish_fig3() -> None:
    print("Polishing Figure 3 (exp3_counterfactual_rescue.png)...", flush=True)
    panel = pd.read_csv(RES_DIR / "exp3_counterfactual_rescue.csv")
    rho, _ = spearmanr(panel["delta_ANC_linear"], panel["delta_ANC_exact"])

    top3 = panel.sort_values(["ANC_nadir_exact", "sheaf_curvature"], ascending=[False, True]).head(3).reset_index(drop=True)

    model = friberg_mod.CoupledPBPKFribergODE()
    drugs, marrow_slopes, _ = exp3_mod.build_hazardous_regimen()
    t_days, anc_4 = exp3_mod.simulate_batched_counterfactuals(
        model, drugs, marrow_slopes, top3["delta_pchembl"].to_numpy(),
        n_dose_days=21, total_days=28, record_every_h=12.0,
    )
    anc_base_traj = anc_4[:, 0]
    base_nadir_exact = float(anc_base_traj.min())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=300)
    fig.patch.set_facecolor("white")

    sc = ax1.scatter(
        panel["delta_ANC_linear"],
        panel["delta_ANC_exact"],
        c=panel["sheaf_curvature"],
        cmap="viridis",
        edgecolor="#111111",
        linewidth=0.7,
        s=58,
        zorder=5,
    )
    cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
    cbar.set_label(r"Stage I 2-Cell Sheaf Curvature $|\Delta\Delta y|$", fontsize=9.5)

    ax1.axhline(1.0 - base_nadir_exact, color="#E63946", linestyle="--", linewidth=1.3, label=r"Exit Grade 3 Cliff (ANC $\geq$ 1.0)")
    ax1.axvline(0.0, color="#111111", linestyle=":", linewidth=0.9, alpha=0.6)
    ax1.axhline(0.0, color="#111111", linestyle=":", linewidth=0.9, alpha=0.6)
    ax1.text(
        0.04, 0.90, f"Spearman $\\rho$ = {rho:.4f}\n($n$ = {len(panel)} real CYP3A4 MMPs)",
        transform=ax1.transAxes, fontsize=9.4,
        bbox=dict(boxstyle="square,pad=0.35", facecolor="#F4F4F4", edgecolor="#111111", linewidth=0.9),
    )

    ax1.set_title("A. 1-Pass Stage III Autograd vs. Exact Nonlinear Rescue", fontsize=11.0, fontweight="bold", pad=10, loc="left")
    ax1.set_xlabel(r"1-Pass Linear Autograd Score $\Delta\widehat{\mathrm{ANC}}_{\mathrm{lin}}$ ($\times 10^9$/L)", fontsize=10.2)
    ax1.set_ylabel(r"Exact Nonlinear ODE Rescue $\Delta\mathrm{ANC}_{\mathrm{exact}}$ ($\times 10^9$/L)", fontsize=10.2)

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    
    ax2.axvspan(0, 21, color="#8D99AE", alpha=0.10, label="21-Day Co-Therapy Window")
    ax2.axhline(1.0, color="#111111", linestyle="--", linewidth=1.2, label=r"Grade 3 Threshold (1.0 k/$\mu$L)")
    ax2.axhline(0.5, color="#D62828", linestyle=":", linewidth=1.4, label=r"Grade 4 Cliff (0.5 k/$\mu$L)")
    ax2.plot(t_days, anc_base_traj, color="#D62828", linewidth=2.5, label=f"Baseline Hazardous (Nadir {base_nadir_exact:.2f})")

    colors_top = ["#2A9D8F", "#264653", "#457B9D"]
    styles_top = ["-", "--", "-."]
    for rank, (col, ls) in enumerate(zip(colors_top, styles_top), start=1):
        row = top3.iloc[rank - 1]
        smirks_short = row["canonical_smirks"][:22] + ("..." if len(row["canonical_smirks"]) > 22 else "")
        ax2.plot(
            t_days, anc_4[:, rank], color=col, linestyle=ls, linewidth=2.1,
            label=f"Rescue #{rank}: {smirks_short} ($\\Delta$pK={row['delta_pchembl']:+.2f})",
        )

    ax2.axvline(21.0, color="#111111", linestyle="-", linewidth=0.9, alpha=0.6)
    ax2.set_title("B. Counterfactual Single-Atom Bioisosteric Rescue", fontsize=11.0, fontweight="bold", pad=10, loc="left")
    ax2.set_xlabel("Time (Days)", fontsize=10.5)
    ax2.set_ylabel(r"Absolute Neutrophil Count - ANC ($\times 10^9$/L)", fontsize=10.5)
    ax2.set_xlim(0, 28)
    ax2.set_ylim(0, 5.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95,
        fontsize=7.6, loc="center right", bbox_to_anchor=(0.985, 0.43),
    )

    plt.tight_layout(pad=1.8)
    plt.savefig(FIG_DIR / "exp3_counterfactual_rescue.png", dpi=300)
    plt.close(fig)
    print("    [+] Saved polished exp3_counterfactual_rescue.png", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    polish_fig1()
    polish_fig2()
    polish_fig3()
    print(f"\n[+] All 3 publication figures polished at 300 DPI in {time.time()-t0:.1f}s.")