import importlib.util
import math
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = PROJECT_ROOT / "results" / "exp1_cyp_recovery_cliffs.csv"
OUT_FIG = PROJECT_ROOT / "results" / "figures" / "exp1_cyp_recovery_cliffs.png"


def _load_pbpk():
    spec = importlib.util.spec_from_file_location("pbpk_ode", PROJECT_ROOT / "src" / "dynamics" / "pbpk_ode.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pbpk_mod = _load_pbpk()
DrugPKSpec = pbpk_mod.DrugPKSpec
MultiDrugPBPKODE = pbpk_mod.MultiDrugPBPKODE
build_clinical_ritonavir_spec = pbpk_mod.build_clinical_ritonavir_spec
build_clinical_nirmatrelvir_spec = pbpk_mod.build_clinical_nirmatrelvir_spec


def build_victim_panel() -> List[Tuple[DrugPKSpec, float, float, str]]:
    tacrolimus = DrugPKSpec(
        name="Tacrolimus",
        mw=804.02,
        ka=1.0,
        Fa=0.80,
        Vd=120.0,
        Kp_liver=2.5,
        fu_plasma=0.010,
        CL_sec=1.80,           # Non-CYP3A4 / biliary clearance
        CL_int_gut_3A4=95.0,   # Heavy enterocyte CYP3A4 extraction (F_g ~ 0.16)
        Km_uM=torch.tensor([2.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([1300.0, 0.0, 0.0, 0.0, 0.0]),
    )
    midazolam = DrugPKSpec(
        name="Midazolam",
        mw=325.77,
        ka=1.5,
        Fa=0.90,
        Vd=75.0,
        Kp_liver=2.0,
        fu_plasma=0.032,
        CL_sec=2.20,
        CL_int_gut_3A4=22.0,   # Substantial gut-wall CYP3A4 (F_g ~ 0.45)
        Km_uM=torch.tensor([3.5, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([850.0, 0.0, 0.0, 0.0, 0.0]),
    )
    nirmatrelvir = build_clinical_nirmatrelvir_spec()
    cyclosporine = DrugPKSpec(
        name="Cyclosporine",
        mw=1202.61,
        ka=0.9,
        Fa=0.75,
        Vd=100.0,
        Kp_liver=2.0,
        fu_plasma=0.040,
        CL_sec=4.50,
        CL_int_gut_3A4=14.5,   # Moderate gut-wall CYP3A4 (F_g ~ 0.55)
        Km_uM=torch.tensor([5.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([700.0, 0.0, 0.0, 0.0, 0.0]),
    )
    rivaroxaban = DrugPKSpec(
        name="Rivaroxaban",
        mw=435.88,
        ka=1.1,
        Fa=0.85,
        Vd=50.0,
        Kp_liver=1.5,
        fu_plasma=0.065,
        CL_sec=2.50,           # Active OAT3/P-gp renal secretion (inhibited by RTV)
        CL_int_gut_3A4=0.0,
        Km_uM=torch.tensor([18.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([450.0, 0.0, 0.0, 0.0, 0.0]),
    )
    edoxaban = DrugPKSpec(
        name="Edoxaban",
        mw=548.06,
        ka=1.0,
        Fa=0.62,
        Vd=107.0,
        Kp_liver=1.2,
        fu_plasma=0.450,
        CL_sec=7.50,
        CL_int_gut_3A4=0.0,
        Km_uM=torch.tensor([60.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([500.0, 0.0, 0.0, 0.0, 0.0]),
    )
    apixaban = DrugPKSpec(
        name="Apixaban",
        mw=459.50,
        ka=1.0,
        Fa=0.70,
        Vd=21.0,
        Kp_liver=1.2,
        fu_plasma=0.130,
        CL_sec=2.40,
        CL_int_gut_3A4=0.0,
        Km_uM=torch.tensor([25.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([160.0, 0.0, 0.0, 0.0, 0.0]),
    )

    return [
        (tacrolimus, 5.0, 57.0, "Lange et al., 2022"),
        (midazolam, 2.0, 15.5, "Rohr et al., 2024"),
        (nirmatrelvir, 300.0, 7.5, "Gerhart et al., 2024"),
        (cyclosporine, 100.0, 5.8, "Lange et al., 2022"),
        (rivaroxaban, 10.0, 1.87, "Rohr et al., 2024"),
        (edoxaban, 30.0, 1.46, "Rohr et al., 2024"),
        (apixaban, 5.0, 1.29, "Rohr et al., 2024"),
    ]


@torch.no_grad()
def run_experiment_1() -> None:
    t0 = time.time()
    print("Clinical CYP3A4 Recovery & Asymmetric DDI Exposure Cliffs: ")
    pbpk = MultiDrugPBPKODE()
    rtv = build_clinical_ritonavir_spec()

    rtv_doses_5d = [(12.0 * m, 0, 100.0) for m in range(10)]
    res_rec = pbpk.simulate([rtv], dosing_events=rtv_doses_5d, t_end=12 * 24.0, dt=0.1, record_dt=1.0)
    t_days = res_rec["t_h"].numpy() / 24.0
    e_3a4_pct = res_rec["E_pool"][:, 0].numpy() * 100.0

    e_day5 = float(np.interp(5.0, t_days, e_3a4_pct))
    e_day8 = float(np.interp(8.0, t_days, e_3a4_pct))
    e_day10 = float(np.interp(10.0, t_days, e_3a4_pct))

    k_rec = -math.log((100.0 - e_day10) / max(100.0 - e_day8, 1e-6)) / 48.0
    t_half_rec_d = (math.log(2.0) / k_rec) / 24.0

    print(
        f"[*] 5d RTV 100mg BID + 7d Washout: "
        f"Day 5 Active CYP3A4 = {e_day5:.1f}% | Day 3 Post-Stop = {e_day8:.1f}% (Clinical ~27%) | "
        f"Recovery t1/2 = {t_half_rec_d:.2f} d (Rohr et al.: 2.30 +/- 0.89 d)"
    )

    panel = build_victim_panel()
    rows = []
    horizon_post = 96.0 

    for victim, dose_mg, obs_aucr, source in panel:
        # 1. Victim alone
        sim_alone = pbpk.simulate([victim], dosing_events=[(0.0, 0, dose_mg)], t_end=horizon_post, dt=0.1, record_dt=0.5)
        auc_alone = float(torch.trapezoid(sim_alone["C_plasma"][:, 0], sim_alone["t_h"]).item())

        # 2. Victim co-administered at t=24h during RTV 100 mg BID (t=0, 12, 24, 36, ..., 108h)
        combo_doses = [(12.0 * m, 1, 100.0) for m in range(10)] + [(24.0, 0, dose_mg)]
        sim_combo = pbpk.simulate(
            [victim, rtv], dosing_events=combo_doses, t_end=24.0 + horizon_post, dt=0.1, record_dt=0.5
        )
        mask_post = sim_combo["t_h"] >= 24.0
        auc_combo = float(torch.trapezoid(sim_combo["C_plasma"][mask_post, 0], sim_combo["t_h"][mask_post]).item())

        pred_aucr = auc_combo / max(auc_alone, 1e-9)
        fold_err = max(pred_aucr / obs_aucr, obs_aucr / pred_aucr)
        within_2x = fold_err <= 2.0

        rows.append({
            "Drug": victim.name,
            "Dose_mg": dose_mg,
            "Obs_AUCR": obs_aucr,
            "Pred_AUCR": round(pred_aucr, 2),
            "Fold_Error": round(fold_err, 3),
            "Within_2Fold": within_2x,
            "Source": source,
        })

    df = pd.DataFrame(rows)
    gmfe = float(np.power(10.0, np.mean(np.abs(np.log10(df["Pred_AUCR"] / df["Obs_AUCR"])))))
    pct_2fold = 100.0 * float(df["Within_2Fold"].mean())

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    print(f"\nAsymmetric Clinical DDI Exposure Cliffs (Elapsed: {time.time()-t0:.1f}s)")
    print(df.to_string(index=False))
    print(f"\n[+] Overall FDA PBPK GMFE = {gmfe:.3f} (Target <= 2.0) | Within 2-Fold = {pct_2fold:.1f}% ({df['Within_2Fold'].sum()}/{len(df)})")
    print(f"[+] Saved table -> {OUT_CSV.relative_to(PROJECT_ROOT)}")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.2,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=220)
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
        6.1, 80, f"Recovery $t_{{1/2}}$ = {t_half_rec_d:.2f} d\n(Clinical: 2.30 $\\pm$ 0.89 d)",
        fontsize=9.5, bbox=dict(boxstyle="square,pad=0.35", facecolor="#F4F4F4", edgecolor="#111111", linewidth=0.9),
    )
    ax1.legend(frameon=False, fontsize=8.8, loc="lower right")

    grid = np.logspace(0, 2, 100)
    ax2.fill_between(grid, grid / 2.0, grid * 2.0, color="#457B9D", alpha=0.14, label="FDA 2-Fold Acceptance Band")
    ax2.plot(grid, grid, color="#111111", linestyle="-", linewidth=1.4, label="Unity (Pred = Obs)")
    ax2.plot(grid, grid * 2.0, color="#457B9D", linestyle=":", linewidth=1.0)
    ax2.plot(grid, grid / 2.0, color="#457B9D", linestyle=":", linewidth=1.0)

    ax2.scatter(df["Obs_AUCR"], df["Pred_AUCR"], color="#E63946", edgecolor="#111111", s=70, zorder=5, linewidth=1.0)
    for _, r in df.iterrows():
        offset_y = 1.15 if r["Drug"] not in ("Edoxaban", "Cyclosporine") else 0.78
        ax2.annotate(
            r["Drug"],
            (r["Obs_AUCR"], r["Pred_AUCR"] * offset_y),
            fontsize=8.5,
            ha="center",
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
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=220)
    plt.close(fig)
    print(f"[+] Saved figure -> {OUT_FIG.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_experiment_1()