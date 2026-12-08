import importlib.util
import math
import time
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EDGES_PATH = PROJECT_ROOT / "data" / "curated" / "intra_assay_edges_1cells.parquet"
PLAQUETTES_PATH = PROJECT_ROOT / "data" / "curated" / "double_transformation_2cells.parquet"
OUT_CSV = PROJECT_ROOT / "results" / "exp3_counterfactual_rescue.csv"
OUT_FIG = PROJECT_ROOT / "results" / "figures" / "exp3_counterfactual_rescue.png"


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pbpk_mod = _load_module("pbpk_ode", "src/dynamics/pbpk_ode.py")
friberg_mod = _load_module("friberg_ode", "src/dynamics/friberg_ode.py")
bif_mod = _load_module("bifurcation_analyzer", "src/dynamics/bifurcation_analyzer.py")

DrugPKSpec = pbpk_mod.DrugPKSpec
CoupledPBPKFribergODE = friberg_mod.CoupledPBPKFribergODE
BifurcationAnalyzer = bif_mod.BifurcationAnalyzer


def load_real_cyp3a4_single_atom_edits(max_candidates: int = 60) -> pd.DataFrame:
    edges = pd.read_parquet(
        EDGES_PATH,
        columns=[
            "edge_id", "target_key", "canonical_smirks", "delta_pchembl",
            "is_single_atom_edit", "is_bioisostere_swap", "cliff_category",
            "u_mol_chembl_id", "v_mol_chembl_id",
        ],
    )
    plaq = pd.read_parquet(
        PLAQUETTES_PATH,
        columns=["target_key", "e1_edge_id", "e2_edge_id", "e3_edge_id", "e4_edge_id", "abs_dd_y"],
    )

    cyp_edges = edges[
        (edges["target_key"] == "CYP3A4")
        & (edges["is_single_atom_edit"] | edges["is_bioisostere_swap"])
    ].copy()

    cyp_plaq = plaq[plaq["target_key"] == "CYP3A4"]
    curv_records = []
    for col in ["e1_edge_id", "e2_edge_id", "e3_edge_id", "e4_edge_id"]:
        sub = cyp_plaq[[col, "abs_dd_y"]].rename(columns={col: "edge_id"})
        curv_records.append(sub)
    edge_curv = pd.concat(curv_records, ignore_index=True).groupby("edge_id", as_index=False)["abs_dd_y"].mean()
    edge_curv = edge_curv.rename(columns={"abs_dd_y": "sheaf_curvature_abs_ddy"})

    cyp_edges = cyp_edges.merge(edge_curv, on="edge_id", how="left")
    cyp_edges["in_2cell"] = cyp_edges["sheaf_curvature_abs_ddy"].notna()
    cyp_edges["sheaf_curvature_abs_ddy"] = cyp_edges["sheaf_curvature_abs_ddy"].fillna(0.0)

    grouped = (
        cyp_edges.groupby("canonical_smirks", as_index=False)
        .agg(
            delta_pchembl=("delta_pchembl", "median"),
            sheaf_curvature=("sheaf_curvature_abs_ddy", "mean"),
            n_pairs=("edge_id", "count"),
            n_in_2cell=("in_2cell", "sum"),
            is_single_atom=("is_single_atom_edit", "any"),
            is_bioisostere=("is_bioisostere_swap", "any"),
            example_u=("u_mol_chembl_id", "first"),
            example_v=("v_mol_chembl_id", "first"),
        )
    )

    grouped = grouped[grouped["delta_pchembl"].between(-2.5, 0.8)].copy()

    strong_neg = grouped[grouped["delta_pchembl"] <= -1.0].sort_values(
        ["n_in_2cell", "delta_pchembl"], ascending=[False, True]
    ).head(25)
    mod_neg = grouped[(grouped["delta_pchembl"] > -1.0) & (grouped["delta_pchembl"] < -0.05)].sort_values(
        ["n_in_2cell", "n_pairs"], ascending=[False, False]
    ).head(20)
    pos = grouped[grouped["delta_pchembl"] >= -0.05].sort_values(
        ["n_in_2cell", "n_pairs"], ascending=[False, False]
    ).head(max_candidates - len(strong_neg) - len(mod_neg))

    panel = pd.concat([strong_neg, mod_neg, pos], ignore_index=True).sort_values("delta_pchembl").reset_index(drop=True)
    return panel


def build_hazardous_regimen() -> Tuple[List[DrugPKSpec], torch.Tensor, List[Tuple[float, int, float]]]:
    victim = DrugPKSpec(
        name="CYP3A4_Myelotoxic_Victim",
        mw=500.0,
        ka=1.0,
        Fa=0.80,
        Vd=60.0,
        Kp_liver=2.0,
        fu_plasma=0.10,
        CL_sec=1.2,
        CL_int_gut_3A4=15.0,
        Km_uM=torch.tensor([8.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([650.0, 0.0, 0.0, 0.0, 0.0]),
    )
    perpetrator = DrugPKSpec(
        name="Reversible_CYP3A4_Perpetrator",
        mw=500.0,
        ka=0.9,
        Fa=0.80,
        Vd=45.0,
        Kp_liver=2.5,
        fu_plasma=0.05,
        CL_sec=2.5,
        Km_uM=torch.tensor([5.0, 100.0, 100.0, 100.0, 100.0]),
        Vmax_umol_h=torch.tensor([35.0, 0.0, 0.0, 0.0, 0.0]),
        Ki_uM=torch.tensor([0.08, 1e6, 1e6, 1e6, 1e6]),
        KI_half_uM=torch.tensor([1e6, 1e6, 1e6, 1e6, 1e6]),
        k_inact_h=torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0]),
    )
    marrow_slopes = torch.tensor([1.15, 0.0], dtype=torch.float32)

    doses_21d = []
    for m in range(42):
        doses_21d.append((12.0 * m, 0, 100.0))
        doses_21d.append((12.0 * m, 1, 100.0))
    return [victim, perpetrator], marrow_slopes, doses_21d


@torch.no_grad()
def simulate_batched_counterfactuals(
    model: CoupledPBPKFribergODE,
    drugs: List[DrugPKSpec],
    marrow_slopes: torch.Tensor,
    delta_pchembl_arr: np.ndarray,
    n_dose_days: int = 21,
    total_days: int = 28,
    circ0: float = 5.0,
    record_every_h: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray]:
    device = model.pbpk.k_deg.device
    dtype = model.pbpk.k_deg.dtype
    n_drugs = len(drugs)
    pk_dim = 3 * n_drugs + 5

    shifts = np.concatenate([[0.0], delta_pchembl_arr])
    B = len(shifts)
    scale_factors = torch.tensor(10.0 ** (-shifts), device=device, dtype=dtype)

    base_params = model.pbpk.stack_drug_params(drugs, device, dtype)
    params = {k: v.clone() for k, v in base_params.items()}

    ki_b = base_params["Ki"].unsqueeze(0).repeat(B, 1, 1)
    kih_b = base_params["KI_half"].unsqueeze(0).repeat(B, 1, 1)
    ki_b[:, 1, 0] = ki_b[:, 1, 0] * scale_factors
    kih_b[:, 1, 0] = kih_b[:, 1, 0] * scale_factors
    params["Ki"] = ki_b
    params["KI_half"] = kih_b

    k_perf = model.pbpk.Q_hepatic / (model.pbpk.V_liver * float(base_params["Kp_liver"].min().item()))
    k_met = float(((base_params["Vmax"] * base_params["fu"].unsqueeze(-1)) / (base_params["Km"] * model.pbpk.V_liver)).sum(dim=-1).max().item())
    max_kinact = float(base_params["k_inact"].max().item())
    max_rate = max(k_perf + k_met, max_kinact, float(base_params["ka"].max().item()), 1e-6)
    dt_safe = 1.0 / max_rate

    y = torch.zeros((B, pk_dim + 5), device=device, dtype=dtype)
    y[:, 3 * n_drugs : pk_dim] = 1.0
    y[:, pk_dim:] = circ0

    fa_doses = [
        float(base_params["Fa"][i].item()) * (100.0 / drugs[i].mw) * 1000.0
        for i in range(n_drugs)
    ]

    n_intervals = int(round((total_days * 24.0) / record_every_h))
    n_sub = max(1, int(math.ceil(record_every_h / dt_safe)))
    h = record_every_h / n_sub
    slopes = marrow_slopes.to(device=device, dtype=dtype)

    t_list = [0.0]
    anc_list = [y[:, pk_dim + 4].clone()]

    for step_idx in range(n_intervals):
        t_start = step_idx * record_every_h
        if t_start < n_dose_days * 24.0 - 1e-6 and abs(t_start % 12.0) < 1e-6:
            for d_idx in range(n_drugs):
                y[:, d_idx] = y[:, d_idx] + fa_doses[d_idx]

        t_loc = t_start
        for _ in range(n_sub):
            k1 = model.rhs(t_loc, y, params, slopes, 1.0, circ0)
            k2 = model.rhs(t_loc + 0.5 * h, (y + 0.5 * h * k1).clamp(min=0.0), params, slopes, 1.0, circ0)
            k3 = model.rhs(t_loc + 0.5 * h, (y + 0.5 * h * k2).clamp(min=0.0), params, slopes, 1.0, circ0)
            k4 = model.rhs(t_loc + h, (y + h * k3).clamp(min=0.0), params, slopes, 1.0, circ0)
            y = (y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).clamp(min=0.0)
            t_loc += h

        t_end_step = (step_idx + 1) * record_every_h
        t_list.append(t_end_step / 24.0)
        anc_list.append(y[:, pk_dim + 4].clone())

        if abs(t_end_step % (7 * 24.0)) < 1e-6:
            print(f"    [Batch B={B}] Day {int(t_end_step // 24)}/{total_days} complete...", flush=True)

    return np.array(t_list, dtype=np.float32), torch.stack(anc_list, dim=0).cpu().numpy()


def run_experiment_3() -> None:
    t0 = time.time()
    print("Counterfactual Single-Atom Bioisosteric Rescue", flush=True)

    panel = load_real_cyp3a4_single_atom_edits(max_candidates=60)
    print(
        f"[*] Loaded {len(panel)} real CYP3A4 single-atom/bioisosteric MMP edits "
        f"(delta_pChEMBL range: [{panel['delta_pchembl'].min():+.2f}, {panel['delta_pchembl'].max():+.2f}], "
        f"2-cell anchored: {(panel['n_in_2cell'] > 0).sum()}/{len(panel)})",
        flush=True,
    )

    model = CoupledPBPKFribergODE()
    analyzer = BifurcationAnalyzer(model)
    drugs, marrow_slopes, doses_21d = build_hazardous_regimen()

    print("[*] Running 1-pass checkpointed Stage III autograd on baseline hazardous regimen...", flush=True)
    rep_base, _ = analyzer.analyze_regimen(
        drugs=drugs,
        dosing_events=doses_21d,
        marrow_slopes=marrow_slopes,
        t_end=21.0 * 24.0,
        dt=0.25,
        record_dt=12.0,
        compute_sensitivities=True,
    )
    ki_0 = float(drugs[1].Ki_uM[0].item())
    kih_0 = float(drugs[1].KI_half_uM[0].item())
    d_anc_d_ki = float(rep_base.sensitivities["Ki"][1, 0].item())
    d_anc_d_kih = float(rep_base.sensitivities["KI_half"][1, 0].item())

    g_pK_total = (d_anc_d_ki * (-math.log(10.0) * ki_0)) + (d_anc_d_kih * (-math.log(10.0) * kih_0))
    print(
        f"[+] Baseline Hazardous Regimen: ANC_nadir = {rep_base.anc_nadir:.2f} k/uL (Grade 3={rep_base.grade3_neutropenia}) | "
        f"Exact Stage III Gradient d(ANC)/d(pK_3A4) = {g_pK_total:+.4f}",
        flush=True,
    )

    panel["delta_ANC_linear"] = g_pK_total * panel["delta_pchembl"]

    print("[*] Verifying all 60 single-atom counterfactuals via exact batched nonlinear RK4...", flush=True)
    t_days, anc_all = simulate_batched_counterfactuals(
        model, drugs, marrow_slopes, panel["delta_pchembl"].to_numpy(),
        n_dose_days=21, total_days=28, record_every_h=12.0,
    )

    anc_base_traj = anc_all[:, 0]
    base_nadir_exact = float(anc_base_traj.min())
    edit_nadirs = anc_all[:, 1:].min(axis=0)

    panel["ANC_nadir_exact"] = edit_nadirs
    panel["delta_ANC_exact"] = edit_nadirs - base_nadir_exact
    panel["rescued_above_grade3"] = edit_nadirs >= 1.0
    panel["rescued_safe_1p5"] = edit_nadirs >= 1.5

    rho, p_val = spearmanr(panel["delta_ANC_linear"], panel["delta_ANC_exact"])
    n_rescued_g3 = int(panel["rescued_above_grade3"].sum())
    n_rescued_safe = int(panel["rescued_safe_1p5"].sum())

    panel_sorted = panel.sort_values("ANC_nadir_exact", ascending=False).reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    panel_sorted.to_csv(OUT_CSV, index=False)

    print(f"\nCounterfactual Rescue Summary (Elapsed: {time.time()-t0:.1f}s)")
    print(f"[+] Baseline ANC Nadir: {base_nadir_exact:.2f} k/uL")
    print(f"[+] 1-Pass Gradient vs. Exact Nonlinear ODE Spearman rho = {rho:.4f} (p = {p_val:.2e})")
    print(f"[+] Rescued >= 1.0 k/uL (Exit Grade 3): {n_rescued_g3}/{len(panel)} | Rescued >= 1.5 k/uL (Safe): {n_rescued_safe}/{len(panel)}")
    print("\nTop 5 Single-Atom Bioisosteric Rescues:")
    print(
        panel_sorted[["canonical_smirks", "delta_pchembl", "sheaf_curvature", "delta_ANC_linear", "ANC_nadir_exact"]]
        .head(5)
        .to_string(index=False)
    )
    print(f"[+] Saved table -> {OUT_CSV.relative_to(PROJECT_ROOT)}")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.edgecolor": "#111111",
        "axes.linewidth": 1.2,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=220)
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
    cbar.set_label(r"Stage I 2-Cell Sheaf Curvature |$\Delta \Delta$ y|", fontsize=9.5)

    ax1.axhline(1.0 - base_nadir_exact, color="#E63946", linestyle="--", linewidth=1.3, label=r"Exit Grade 3 Cliff (ANC $\geq$ 1.0)")
    ax1.axvline(0.0, color="#111111", linestyle=":", linewidth=0.9, alpha=0.6)
    ax1.axhline(0.0, color="#111111", linestyle=":", linewidth=0.9, alpha=0.6)
    ax1.text(
        0.04, 0.92, f"Spearman $\\rho$ = {rho:.3f}\n($n$ = {len(panel)} real CYP3A4 MMPs)",
        transform=ax1.transAxes, fontsize=9.5,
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

    top3_idx = panel.sort_values(["ANC_nadir_exact", "sheaf_curvature"], ascending=[False, True]).index[:3].tolist()
    colors_top = ["#2A9D8F", "#264653", "#457B9D"]
    styles_top = ["-", "--", "-."]
    for rank, (orig_idx, col, ls) in enumerate(zip(top3_idx, colors_top, styles_top), start=1):
        row = panel.loc[orig_idx]
        smirks_short = row["canonical_smirks"][:22] + ("..." if len(row["canonical_smirks"]) > 22 else "")
        ax2.plot(
            t_days,
            anc_all[:, orig_idx + 1],
            color=col,
            linestyle=ls,
            linewidth=2.1,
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
    ax2.legend(frameon=False, fontsize=7.8, loc="center right")

    plt.tight_layout(pad=1.8)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG, dpi=220)
    plt.close(fig)
    print(f"[+] Saved figure -> {OUT_FIG.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    run_experiment_3()