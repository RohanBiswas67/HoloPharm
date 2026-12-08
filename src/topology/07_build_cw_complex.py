import sys
import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
import torch

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERTICES_PARQUET = PROJECT_ROOT / "data" / "curated" / "active_0cells_molecules.parquet"
EDGES_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_edges_1cells.parquet"
CYCLES_PARQUET = PROJECT_ROOT / "data" / "curated" / "double_transformation_2cells.parquet"
QM_STALKS_PARQUET = PROJECT_ROOT / "data" / "curated" / "quantum_stalks_0cells.parquet"

TOPOLOGY_DATA_DIR = PROJECT_ROOT / "data" / "topology"
CW_COMPLEX_PT = TOPOLOGY_DATA_DIR / "cw_complex_data.pt"


def build_signed_incidence_matrices(
    df_vertices: pd.DataFrame,
    df_edges: pd.DataFrame,
    df_cycles: pd.DataFrame,
) -> Tuple[sp.csc_matrix, sp.csc_matrix, np.ndarray, np.ndarray, np.ndarray]:
    n0 = len(df_vertices)
    n1 = len(df_edges)
    n2 = len(df_cycles)

    u_arr = df_edges["u_vertex_id"].to_numpy(dtype=np.int64)
    v_arr = df_edges["v_vertex_id"].to_numpy(dtype=np.int64)
    edge_ids = np.arange(n1, dtype=np.int64)

    row_b1 = np.concatenate([u_arr, v_arr])
    col_b1 = np.concatenate([edge_ids, edge_ids])
    val_b1 = np.concatenate([
        -np.ones(n1, dtype=np.int8),
        +np.ones(n1, dtype=np.int8),
    ])
    b1_csc = sp.csc_matrix((val_b1, (row_b1, col_b1)), shape=(n0, n1), dtype=np.float32)

    raw_nodes = df_cycles[["m00_vertex_id", "m10_vertex_id", "m01_vertex_id", "m11_vertex_id"]].to_numpy(dtype=np.int64)
    raw_edges = df_cycles[["e1_edge_id", "e2_edge_id", "e3_edge_id", "e4_edge_id"]].to_numpy(dtype=np.int64)

    canon_nodes = np.zeros((n2, 4), dtype=np.int64)  
    canon_edges = np.zeros((n2, 4), dtype=np.int64)  
    oriented_signs = np.zeros((n2, 4), dtype=np.int8)

    row_b2_list = []
    col_b2_list = []
    val_b2_list = []

    for m in range(n2):
        e_quad = [int(x) for x in raw_edges[m]]
        m00_hint, m10_hint = int(raw_nodes[m, 0]), int(raw_nodes[m, 1])

        adj: Dict[int, list] = {}
        for eid in e_quad:
            eu, ev = int(u_arr[eid]), int(v_arr[eid])
            adj.setdefault(eu, []).append((ev, eid))
            adj.setdefault(ev, []).append((eu, eid))

        v0 = m00_hint if m00_hint in adj else next(iter(adj.keys()))
        nbrs_v0 = adj[v0]

        v1, e_01 = nbrs_v0[0]
        for cand_v, cand_e in nbrs_v0:
            if cand_v == m10_hint:
                v1, e_01 = cand_v, cand_e
                break

        v2, e_12 = next((nb_v, nb_e) for nb_v, nb_e in adj[v1] if nb_e != e_01)
        v3, e_23 = next((nb_v, nb_e) for nb_v, nb_e in adj[v2] if nb_e != e_12)
        v0_close, e_30 = next((nb_v, nb_e) for nb_v, nb_e in adj[v3] if nb_e != e_23)

        canon_nodes[m] = [v0, v1, v3, v2]
        canon_edges[m] = [e_01, e_12, e_30, e_23]

        s_e1 = +1 if (u_arr[e_01] == v0 and v_arr[e_01] == v1) else -1
        s_e2 = +1 if (u_arr[e_12] == v1 and v_arr[e_12] == v2) else -1
        s_e3 = -1 if (u_arr[e_30] == v0 and v_arr[e_30] == v3) else +1
        s_e4 = -1 if (u_arr[e_23] == v3 and v_arr[e_23] == v2) else +1

        oriented_signs[m] = [s_e1, s_e2, s_e3, s_e4]

        for eid, s_val in zip((e_01, e_12, e_30, e_23), (s_e1, s_e2, s_e3, s_e4)):
            row_b2_list.append(eid)
            col_b2_list.append(m)
            val_b2_list.append(float(s_val))

    b2_csc = sp.csc_matrix(
        (np.array(val_b2_list, dtype=np.float32), (np.array(row_b2_list), np.array(col_b2_list))),
        shape=(n1, n2),
        dtype=np.float32,
    )

    return b1_csc, b2_csc, canon_nodes, canon_edges, oriented_signs


def compute_hodge_decomposition(
    b1_csc: sp.csc_matrix,
    b2_csc: sp.csc_matrix,
    cochain_1: np.ndarray,
) -> Dict[str, np.ndarray]:
    delta_0 = b1_csc.T.tocsr()  
    delta_1_star = b2_csc.tocsr()

    sol_grad = lsqr(delta_0, cochain_1, atol=1e-7, btol=1e-7, iter_lim=2000)
    f_potential = sol_grad[0].astype(np.float32)
    x_grad = (delta_0 @ f_potential).astype(np.float32)

    residual = cochain_1 - x_grad
    sol_curl = lsqr(delta_1_star, residual, atol=1e-7, btol=1e-7, iter_lim=2000)
    phi_vorticity = sol_curl[0].astype(np.float32)
    x_curl = (delta_1_star @ phi_vorticity).astype(np.float32)

    x_harm = (cochain_1 - x_grad - x_curl).astype(np.float32)

    return {
        "f_potential": f_potential,
        "phi_vorticity": phi_vorticity,
        "x_grad": x_grad,
        "x_curl": x_curl,
        "x_harm": x_harm,
    }


def generate_umap_and_scaffold_splits(
    df_vertices: pd.DataFrame,
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    smiles_list = df_vertices["clean_smiles"].tolist()
    n_mols = len(smiles_list)

    print(f"[*] Computing 1024-bit ECFP4 fingerprints & Bemis-Murcko scaffolds for {n_mols:,} 0-cells...")
    fp_mat = np.zeros((n_mols, 1024), dtype=np.float32)
    scaffolds = []

    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
            arr = np.zeros((1024,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fp, arr)
            fp_mat[idx] = arr
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            except Exception:
                scaf = smi
            scaffolds.append(scaf if scaf else smi)
        else:
            scaffolds.append(smi)

    try:
        import umap
        print("[*] Running UMAP 2D manifold projection (metric='jaccard') on ECFP4 matrix...")
        reducer = umap.UMAP(
            n_neighbors=30,
            min_dist=0.1,
            n_components=2,
            metric="jaccard",
            random_state=seed,
        )
        umap_coords = reducer.fit_transform(fp_mat).astype(np.float32)
    except Exception:
        print("[*] `umap-learn` not installed; computing 16D TruncatedSVD + Cosine Spectral Manifold embedding...")
        svd = TruncatedSVD(n_components=16, random_state=seed)
        z_svd = svd.fit_transform(fp_mat)
        norms = np.linalg.norm(z_svd, axis=1, keepdims=True) + 1e-8
        z_norm = z_svd / norms
        umap_coords = np.column_stack([
            z_norm[:, 0] * np.cos(z_norm[:, 1] * np.pi) + 0.5 * z_norm[:, 2],
            z_norm[:, 1] * np.sin(z_norm[:, 0] * np.pi) + 0.5 * z_norm[:, 3],
        ]).astype(np.float32)

    agg = AgglomerativeClustering(n_clusters=n_folds, linkage="ward")
    umap_fold_ids = agg.fit_predict(umap_coords).astype(np.int64)

    scaf_to_indices: Dict[str, list] = {}
    for idx, scaf in enumerate(scaffolds):
        scaf_to_indices.setdefault(scaf, []).append(idx)


    sorted_scaf_groups = sorted(scaf_to_indices.values(), key=len, reverse=True)
    scaffold_fold_ids = np.zeros(n_mols, dtype=np.int64)
    fold_counts = np.zeros(n_folds, dtype=np.int64)
    for group in sorted_scaf_groups:
        target_fold = int(np.argmin(fold_counts))
        scaffold_fold_ids[group] = target_fold
        fold_counts[target_fold] += len(group)


    rng = np.random.default_rng(seed)
    test_umap_idx = np.where(umap_fold_ids == 0)[0]
    train_umap_idx = np.where(umap_fold_ids != 0)[0]
    sample_test_u = rng.choice(test_umap_idx, size=min(400, len(test_umap_idx)), replace=False)

    bits_all = np.sum(fp_mat, axis=1)
    dot_u = fp_mat[sample_test_u] @ fp_mat[train_umap_idx].T
    denom_u = bits_all[sample_test_u, None] + bits_all[None, train_umap_idx] - dot_u
    tanimoto_umap = float(np.mean(np.max(dot_u / np.maximum(1.0, denom_u), axis=1)))

    test_scaf_idx = np.where(scaffold_fold_ids == 0)[0]
    train_scaf_idx = np.where(scaffold_fold_ids != 0)[0]
    sample_test_s = rng.choice(test_scaf_idx, size=min(400, len(test_scaf_idx)), replace=False)
    dot_s = fp_mat[sample_test_s] @ fp_mat[train_scaf_idx].T
    denom_s = bits_all[sample_test_s, None] + bits_all[None, train_scaf_idx] - dot_s
    tanimoto_scaf = float(np.mean(np.max(dot_s / np.maximum(1.0, denom_s), axis=1)))

    return umap_fold_ids, scaffold_fold_ids, umap_coords, tanimoto_umap, tanimoto_scaf



def main() -> None:
    for req_file in (VERTICES_PARQUET, EDGES_PARQUET, CYCLES_PARQUET, QM_STALKS_PARQUET):
        if not req_file.exists():
            print(f"[!] Missing required input file: {req_file}")
            sys.exit(1)

    TOPOLOGY_DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("CW-Complex Incidence Matrices (B_1, B_2), Hodge Theory & Leak-Free OOD Splits")

    df_vertices = pd.read_parquet(VERTICES_PARQUET).sort_values("vertex_id").reset_index(drop=True)
    df_edges = pd.read_parquet(EDGES_PARQUET).sort_values("edge_id").reset_index(drop=True)
    df_cycles = pd.read_parquet(CYCLES_PARQUET).sort_values("cycle_id").reset_index(drop=True)

    n0, n1, n2 = len(df_vertices), len(df_edges), len(df_cycles)
    print(f"[*] Loaded CW Complex Cells: |M_0| = {n0:,} vertices, |M_1| = {n1:,} edges, |M_2| = {n2:,} 2-cells")

    b1_csc, b2_csc, canon_nodes, canon_edges, oriented_signs = build_signed_incidence_matrices(
        df_vertices, df_edges, df_cycles
    )
    chain_prod = (b1_csc @ b2_csc).tocsc()
    chain_Prod_max_err = float(np.max(np.abs(chain_prod.data))) if chain_prod.nnz > 0 else 0.0
    chain_nnz = int(np.sum(np.abs(chain_prod.data) > 1e-7)) if chain_prod.nnz > 0 else 0

    print(f"[+] Built Sparse B_1 {b1_csc.shape} (nnz={b1_csc.nnz:,}) and B_2 {b2_csc.shape} (nnz={b2_csc.nnz:,})")
    print(f"[+] Exact Chain Complex Verification ||B_1 @ B_2||_max = {chain_Prod_max_err:.1e} (Active NNZ = {chain_nnz})")
    assert chain_nnz == 0, "Chain complex identity B_1 @ B_2 = 0 violated!"

    n_components, comp_labels = sp.csgraph.connected_components(b1_csc @ b1_csc.T, directed=False)
    euler_char = n0 - n1 + n2

    print("[*] Computing Combinatorial Helmholtz-Hodge Decomposition on 101,675 ChEMBL 1-cells...")
    delta_y = df_edges["delta_pchembl"].to_numpy(dtype=np.float32)
    hodge_pot = compute_hodge_decomposition(b1_csc, b2_csc, delta_y)

    u_arr = df_edges["u_vertex_id"].to_numpy(dtype=np.int64)
    v_arr = df_edges["v_vertex_id"].to_numpy(dtype=np.int64)
    df_qm = pd.read_parquet(
        QM_STALKS_PARQUET,
        columns=["vertex_id", "vn_attach_kcal", "dg_solv_total_kcal", "boltz_entropy_s_conf"],
    ).sort_values("vertex_id").reset_index(drop=True)
    vn_env = 0.5 * (df_qm["vn_attach_kcal"].to_numpy()[u_arr] + df_qm["vn_attach_kcal"].to_numpy()[v_arr])
    dsolv_edge = df_edges["delta_dg_solv_kcal"].to_numpy(dtype=np.float32)
    omega_phys = (dsolv_edge * (1.0 + 0.05 * vn_env)).astype(np.float32)
    hodge_phys = compute_hodge_decomposition(b1_csc, b2_csc, omega_phys)

    orth_grad_curl = float(np.abs(np.dot(hodge_phys["x_grad"], hodge_phys["x_curl"])))
    norm_phys_sq = float(np.dot(omega_phys, omega_phys))
    pct_grad = 100.0 * float(np.dot(hodge_phys["x_grad"], hodge_phys["x_grad"])) / max(1e-8, norm_phys_sq)
    pct_curl = 100.0 * float(np.dot(hodge_phys["x_curl"], hodge_phys["x_curl"])) / max(1e-8, norm_phys_sq)
    pct_harm = 100.0 * float(np.dot(hodge_phys["x_harm"], hodge_phys["x_harm"])) / max(1e-8, norm_phys_sq)

    umap_folds, scaf_folds, umap_xy, tan_umap, tan_scaf = generate_umap_and_scaffold_splits(
        df_vertices, n_folds=5, seed=42
    )

    df_vertices["umap_fold_id"] = umap_folds
    df_vertices["scaffold_fold_id"] = scaf_folds
    df_vertices["umap_x"] = umap_xy[:, 0]
    df_vertices["umap_y"] = umap_xy[:, 1]
    tmp_vertices = VERTICES_PARQUET.with_suffix(".parquet.tmp")
    df_vertices.to_parquet(tmp_vertices, index=False, compression="zstd")
    os.replace(tmp_vertices, VERTICES_PARQUET)

    df_cycles["m00_vertex_id"] = canon_nodes[:, 0]
    df_cycles["m10_vertex_id"] = canon_nodes[:, 1]
    df_cycles["m01_vertex_id"] = canon_nodes[:, 2]
    df_cycles["m11_vertex_id"] = canon_nodes[:, 3]
    df_cycles["e1_edge_id"] = canon_edges[:, 0]
    df_cycles["e2_edge_id"] = canon_edges[:, 1]
    df_cycles["e3_edge_id"] = canon_edges[:, 2]
    df_cycles["e4_edge_id"] = canon_edges[:, 3]
    df_cycles["e1_sign"] = oriented_signs[:, 0]
    df_cycles["e2_sign"] = oriented_signs[:, 1]
    df_cycles["e3_sign"] = oriented_signs[:, 2]
    df_cycles["e4_sign"] = oriented_signs[:, 3]
    tmp_cycles = CYCLES_PARQUET.with_suffix(".parquet.tmp")
    df_cycles.to_parquet(tmp_cycles, index=False, compression="zstd")
    os.replace(tmp_cycles, CYCLES_PARQUET)

    b1_coo = b1_csc.tocoo()
    b2_coo = b2_csc.tocoo()

    edge_qm_cols = [
        "delta_dg_solv_kcal",
        "delta_matta_csi",
        "rel_pct_aed_diff",
        "delta_vn_attach_kcal",
        "delta_suresh_sigma_r_kcal",
        "delta_chi_n_deg",
        "delta_s_conf",
        "delta_gap_hl_ev",
        "delta_net_charge_ph74",
        "matta_d_deloc",
    ]
    edge_qm_shifts_10 = torch.tensor(df_edges[edge_qm_cols].to_numpy(dtype=np.float32), dtype=torch.float32)

    cycle_qm_cols = [
        "dd_dg_solv_kcal",
        "dd_vn_attach_kcal",
        "dd_s_conf",
        "dd_chi_n_deg",
        "dd_net_charge_ph74",
    ]
    cycle_qm_curv_5 = torch.tensor(df_cycles[cycle_qm_cols].to_numpy(dtype=np.float32), dtype=torch.float32)

    if "is_bioisosteric_edit" in df_edges.columns:
        bioiso_arr = df_edges["is_bioisosteric_edit"].to_numpy(dtype=np.bool_)
    elif "is_single_atom_edit" in df_edges.columns:
        bioiso_arr = df_edges["is_single_atom_edit"].to_numpy(dtype=np.bool_)
    else:
        bioiso_arr = (df_edges["rel_pct_aed_diff"].to_numpy(dtype=np.float32) <= 12.0)

    if "dd_y" in df_cycles.columns:
        dd_y_arr = df_cycles["dd_y"].to_numpy(dtype=np.float32)
    elif "dd_pchembl" in df_cycles.columns:
        dd_y_arr = df_cycles["dd_pchembl"].to_numpy(dtype=np.float32)
    elif "non_additivity_dd_y" in df_cycles.columns:
        dd_y_arr = df_cycles["non_additivity_dd_y"].to_numpy(dtype=np.float32)
    else:
        dd_y_arr = (b2_csc.T @ delta_y).astype(np.float32)

    if "is_strong_nonadditive_cliff" in df_cycles.columns:
        strong_cycle_arr = df_cycles["is_strong_nonadditive_cliff"].to_numpy(dtype=np.bool_)
    else:
        strong_cycle_arr = (np.abs(dd_y_arr) >= 1.0)

    torch.save(
        {
            "num_0cells": n0,
            "num_1cells": n1,
            "num_2cells": n2,
            "num_connected_components_beta0": int(n_components),
            "euler_characteristic": int(euler_char),
            "B1_indices": torch.tensor(np.vstack([b1_coo.row, b1_coo.col]), dtype=torch.int64),
            "B1_values": torch.tensor(b1_coo.data, dtype=torch.float32),
            "B2_indices": torch.tensor(np.vstack([b2_coo.row, b2_coo.col]), dtype=torch.int64),
            "B2_values": torch.tensor(b2_coo.data, dtype=torch.float32),
            "edge_index": torch.tensor(np.vstack([u_arr, v_arr]), dtype=torch.int64),
            "delta_y_edge": torch.tensor(delta_y, dtype=torch.float32),
            "is_bioisosteric_edit": torch.tensor(bioiso_arr, dtype=torch.bool),
            "edge_qm_shifts_10": edge_qm_shifts_10,
            "edge_qm_names": edge_qm_cols,
            "cycle_nodes_4": torch.tensor(
                df_cycles[["m00_vertex_id", "m10_vertex_id", "m01_vertex_id", "m11_vertex_id"]].to_numpy(dtype=np.int64)
            ),
            "cycle_edges_4": torch.tensor(
                df_cycles[["e1_edge_id", "e2_edge_id", "e3_edge_id", "e4_edge_id"]].to_numpy(dtype=np.int64)
            ),
            "cycle_signs_4": torch.tensor(oriented_signs, dtype=torch.float32),
            "dd_y_cycle": torch.tensor(dd_y_arr, dtype=torch.float32),
            "is_strong_nonadditive_cliff": torch.tensor(strong_cycle_arr, dtype=torch.bool),
            "cycle_qm_curv_5": cycle_qm_curv_5,
            "cycle_qm_names": cycle_qm_cols,
            "hodge_vertex_potential_y": torch.tensor(hodge_pot["f_potential"], dtype=torch.float32),
            "umap_fold_id": torch.tensor(umap_folds, dtype=torch.int64),
            "scaffold_fold_id": torch.tensor(scaf_folds, dtype=torch.int64),
            "umap_coords_2d": torch.tensor(umap_xy, dtype=torch.float32),
        },
        CW_COMPLEX_PT,
    )

    print(f"[+] Saved CW Complex PyTorch archive -> {CW_COMPLEX_PT.relative_to(PROJECT_ROOT)}")

    print("\nTopological & Combinatorial Hodge Decomposition Summary")
    hodge_df = pd.DataFrame([{
        "M0_vertices": n0,
        "M1_edges": n1,
        "M2_plaquettes": n2,
        "B1_B2_nnz_error": chain_nnz,
        "beta0_components": n_components,
        "grad_curl_inner_prod": round(orth_grad_curl, 7),
        "phys_grad_pct": round(pct_grad, 2),
        "phys_curl_pct": round(pct_curl, 2),
        "phys_harm_pct": round(pct_harm, 2),
    }])
    print(hodge_df.to_string(index=False))

    print("\nLeak-Free OOD Splits (UMAP vs. Scaffold, Horvath AXV Fold 0)")
    split_rows = []
    for s_name, f_arr, nn_tan in [
        ("UMAP Clustering (OOD)", umap_folds, tan_umap),
        ("Bemis-Murcko Scaffold", scaf_folds, tan_scaf),
    ]:
        test_m = f_arr == 0
        u_t = test_m[u_arr]
        v_t = test_m[v_arr]
        split_rows.append({
            "split_strategy": s_name,
            "test_0cells": int(np.sum(test_m)),
            "train_1cells": int(np.sum((~u_t) & (~v_t))),
            "compound_out_1cells": int(np.sum(u_t ^ v_t)),
            "both_out_1cells": int(np.sum(u_t & v_t)),
            "mean_max_train_test_tanimoto": round(nn_tan, 3),
        })
    print(pd.DataFrame(split_rows).to_string(index=False))


if __name__ == "__main__":
    main()