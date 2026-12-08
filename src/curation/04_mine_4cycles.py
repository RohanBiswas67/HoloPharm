import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Tuple

import duckdb
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EDGES_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_edges_1cells.parquet"
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "curated" / "double_transformation_2cells.parquet"

# Kramer, Fuchs & Liedl (JCIM 2015) homogeneous intra-assay single-measurement uncertainty
SIGMA_INTRA = 0.20
SIGMA_CYCLE = 2.0 * SIGMA_INTRA  # sqrt(4 * 0.20^2) = 0.40 log units


def main() -> None:
    if not EDGES_PARQUET.exists():
        print(f"[!] 1-cell edges file not found: {EDGES_PARQUET}")
        sys.exit(1)

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    df_edges = pd.read_parquet(EDGES_PARQUET)
    print(f"4-Compound Double-Transformation Cycle (2-Cell Plaquette) Mining")
    print(f"[0] Loaded {len(df_edges):,} intra-assay 1-cell edges across {df_edges['assay_chembl_id'].nunique():,} assays")

    df_edges = df_edges.reset_index(drop=True)
    df_edges["edge_id"] = df_edges.index
    #df_edges.to_parquet(EDGES_PARQUET, index=False, compression="zstd")

    tmp_edges = EDGES_PARQUET.with_suffix(".parquet.tmp")
    df_edges.to_parquet(tmp_edges, index=False, compression="zstd")
    os.replace(tmp_edges, EDGES_PARQUET)

    cycle_rows: List[Dict[str, Any]] = []
    seen_cycles = set()  

    assay_groups = list(df_edges.groupby(["assay_chembl_id", "standard_type"], sort=False))

    for (assay_id, std_type), grp in tqdm(assay_groups, desc="  Mining 4-cycles per assay", unit="assay"):
        if len(grp) < 4:
            continue

        pair_to_edge: Dict[Tuple[str, str], Any] = {}
        smirks_to_edges: Dict[str, List[Any]] = defaultdict(list)

        for row in grp.itertuples(index=False):
            pair_to_edge[(row.u_inchi_key, row.v_inchi_key)] = row
            pair_to_edge[(row.v_inchi_key, row.u_inchi_key)] = row
            smirks_to_edges[row.canonical_smirks].append(row)

        for smirks_a, edges_a in smirks_to_edges.items():
            if len(edges_a) < 2:
                continue

            n_e = len(edges_a)
            for i in range(n_e):
                e_top = edges_a[i]   
                u1, v1 = e_top.u_inchi_key, e_top.v_inchi_key

                for j in range(i + 1, n_e):
                    e_bot = edges_a[j] 
                    u2, v2 = e_bot.u_inchi_key, e_bot.v_inchi_key

                    verts = {u1, v1, u2, v2}
                    if len(verts) != 4:
                        continue

                    e_left = pair_to_edge.get((u1, u2))
                    e_right = pair_to_edge.get((v1, v2))
                    if e_left is None or e_right is None:
                        continue

                    if e_left.canonical_smirks != e_right.canonical_smirks:
                        continue

                    dir_left = (e_left.u_inchi_key == u1)
                    dir_right = (e_right.u_inchi_key == v1)
                    if dir_left != dir_right:
                        continue

                    smirks_b = e_left.canonical_smirks
                    if smirks_a == smirks_b:
                        continue

                    cycle_dedup_key = (assay_id, std_type, frozenset(verts))
                    if cycle_dedup_key in seen_cycles:
                        continue
                    seen_cycles.add(cycle_dedup_key)

                    vert_info = {
                        u1: (e_top.u_mol_chembl_id, e_top.u_smiles, e_top.u_pchembl, e_top.constant_num_heavies + e_top.u_var_heavies),
                        v1: (e_top.v_mol_chembl_id, e_top.v_smiles, e_top.v_pchembl, e_top.constant_num_heavies + e_top.v_var_heavies),
                        u2: (e_bot.u_mol_chembl_id, e_bot.u_smiles, e_bot.u_pchembl, e_bot.constant_num_heavies + e_bot.u_var_heavies),
                        v2: (e_bot.v_mol_chembl_id, e_bot.v_smiles, e_bot.v_pchembl, e_bot.constant_num_heavies + e_bot.v_var_heavies),
                    }

                    # Canonical Plaquette Orientation (Kramer et al. 2015):
                    adjacency = {
                        u1: (v1, u2, v2),
                        v1: (u1, v2, u2),
                        u2: (v2, u1, v1),
                        v2: (u2, v1, u1),
                    }
                    m00 = min(verts, key=lambda k: (vert_info[k][3], k))
                    nbr1, nbr2, m11 = adjacency[m00]

                    edge_00_to_1 = pair_to_edge[(m00, nbr1)]
                    edge_00_to_2 = pair_to_edge[(m00, nbr2)]
                    if (edge_00_to_1.canonical_smirks, nbr1) <= (edge_00_to_2.canonical_smirks, nbr2):
                        m10, m01 = nbr1, nbr2
                    else:
                        m10, m01 = nbr2, nbr1

                    # Retrieve the 4 boundary 1-cells of the oriented plaquette:
                    # e1: M00 -- M10 (tau_1), e2: M10 -- M11 (tau_2),
                    # e3: M01 -- M11 (tau_1), e4: M00 -- M01 (tau_2)
                    e1 = pair_to_edge[(m00, m10)]
                    e2 = pair_to_edge[(m10, m11)]
                    e3 = pair_to_edge[(m01, m11)]
                    e4 = pair_to_edge[(m00, m01)]

                    y00 = vert_info[m00][2]
                    y10 = vert_info[m10][2]
                    y01 = vert_info[m01][2]
                    y11 = vert_info[m11][2]

                    dy_00_to_10 = y10 - y00
                    dy_01_to_11 = y11 - y01
                    dy_00_to_01 = y01 - y00
                    dy_10_to_11 = y11 - y10

                    dd_y = dy_10_to_11 - dy_00_to_01
                    abs_dd_y = abs(dd_y)
                    z_score = abs_dd_y / SIGMA_CYCLE

                    if abs_dd_y >= 2.0:
                        nonadd_cat = "extreme_nonadditive_100x"
                    elif abs_dd_y >= 1.0:
                        nonadd_cat = "strong_nonadditive_10x"
                    elif abs_dd_y >= 0.5:
                        nonadd_cat = "moderate_nonadditive"
                    else:
                        nonadd_cat = "additive"

                    has_single_atom_leg = bool(
                        e1.is_single_atom_edit or e2.is_single_atom_edit or e3.is_single_atom_edit or e4.is_single_atom_edit
                    )
                    has_bioisostere_leg = bool(
                        e1.is_bioisostere_swap or e2.is_bioisostere_swap or e3.is_bioisostere_swap or e4.is_bioisostere_swap
                    )

                    cycle_rows.append(
                        {
                            "target_key": e1.target_key,
                            "target_chembl_id": e1.target_chembl_id,
                            "target_category": e1.target_category,
                            "assay_chembl_id": assay_id,
                            "document_chembl_id": e1.document_chembl_id,
                            "conditions_hash": e1.conditions_hash,
                            "standard_type": std_type,
                            # 4 Vertices (0-Cells) in Canonical Plaquette Order
                            "m00_inchi_key": m00,
                            "m10_inchi_key": m10,
                            "m01_inchi_key": m01,
                            "m11_inchi_key": m11,
                            "m00_mol_id": vert_info[m00][0],
                            "m10_mol_id": vert_info[m10][0],
                            "m01_mol_id": vert_info[m01][0],
                            "m11_mol_id": vert_info[m11][0],
                            "m00_smiles": vert_info[m00][1],
                            "m10_smiles": vert_info[m10][1],
                            "m01_smiles": vert_info[m01][1],
                            "m11_smiles": vert_info[m11][1],
                            # 4 Potencies
                            "y00": float(y00),
                            "y10": float(y10),
                            "y01": float(y01),
                            "y11": float(y11),
                            # 4 Boundary Edge IDs (1-Cells for CW-Complex B2 Matrix)
                            "e1_edge_id": int(e1.edge_id),
                            "e2_edge_id": int(e2.edge_id),
                            "e3_edge_id": int(e3.edge_id),
                            "e4_edge_id": int(e4.edge_id),
                            # Boundary Edge Signs (+1 if stored edge aligns with plaquette orientation, -1 if reversed)
                            "e1_sign": 1 if e1.u_inchi_key == m00 else -1,
                            "e2_sign": 1 if e2.u_inchi_key == m10 else -1,
                            "e3_sign": 1 if e3.u_inchi_key == m01 else -1,
                            "e4_sign": 1 if e4.u_inchi_key == m00 else -1,
                            # Orthogonal Transformations
                            "smirks_site1": e1.canonical_smirks,
                            "smirks_site2": e4.canonical_smirks,
                            "dy_00_to_10": float(dy_00_to_10),
                            "dy_01_to_11": float(dy_01_to_11),
                            "dy_00_to_01": float(dy_00_to_01),
                            "dy_10_to_11": float(dy_10_to_11),
                            # Ground-Truth Sheaf Non-Additivity Curvature Labels
                            "dd_y": float(dd_y),
                            "abs_dd_y": float(abs_dd_y),
                            "z_score": float(z_score),
                            "nonadditivity_category": nonadd_cat,
                            "has_single_atom_leg": has_single_atom_leg,
                            "has_bioisostere_leg": has_bioisostere_leg,
                        }
                    )

    df_cycles = pd.DataFrame(cycle_rows)
    if df_cycles.empty:
        print("[!] No 4-compound double-transformation cycles were found.")
        sys.exit(1)

    df_cycles.insert(0, "cycle_id", range(len(df_cycles)))
    df_cycles.to_parquet(OUTPUT_PARQUET, index=False, compression="zstd")

    con = duckdb.connect()
    out_str = str(OUTPUT_PARQUET).replace("\\", "/")
    summary = con.execute(
        f"""
        SELECT
            target_key,
            standard_type,
            COUNT(*) AS total_2cell_cycles,
            SUM(CASE WHEN nonadditivity_category = 'additive' THEN 1 ELSE 0 END) AS additive_flat,
            SUM(CASE WHEN nonadditivity_category = 'moderate_nonadditive' THEN 1 ELSE 0 END) AS moderate_05_10,
            SUM(CASE WHEN nonadditivity_category = 'strong_nonadditive_10x' THEN 1 ELSE 0 END) AS strong_10x_25sig,
            SUM(CASE WHEN nonadditivity_category = 'extreme_nonadditive_100x' THEN 1 ELSE 0 END) AS extreme_100x_5sig,
            ROUND(MAX(abs_dd_y), 2) AS max_abs_ddy
        FROM read_parquet('{out_str}')
        GROUP BY target_key, standard_type
        ORDER BY total_2cell_cycles DESC;
        """
    ).df()

    print("\nDouble-Transformation 2-Cell Plaquettes Summary: ")
    print(f"Total 4-Compound Thermodynamic Cycles (2-Cells) Mined: {len(df_cycles):,}")
    print(summary.to_string(index=False))
    print(f"\nSaved 2-cell plaquettes to: {OUTPUT_PARQUET}")


if __name__ == "__main__":
    main()