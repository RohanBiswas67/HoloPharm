import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Tuple

import duckdb
import pandas as pd
from rdkit import RDLogger
from tqdm import tqdm

from mmpdblib import fragment_types, fragment_records, fragment_algorithm, index_algorithm, environment

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_clean.parquet"
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_edges_1cells.parquet"

# Horvath et al. (JCIM 2016) Size Restrictions
MAX_VARIABLE_HEAVIES = 13
MAX_HEAVIES_DIFF = 8
MIN_CORE_TO_VAR_RATIO = 2.0
MAX_CUTS = 2  # 1-cut (R-group) and 2-cut (linker/ring bioisostere swaps, e.g., carbonyl <-> oxetane)

_ATTACH_ORDER_MAP = {"1": "0", "2": "1", "3": "2"}


def normalize_attachment_order(order_str: str) -> str:
    if not order_str:
        return "0"
    if all(c in "012" for c in order_str) and "0" in order_str:
        return order_str
    return "".join(_ATTACH_ORDER_MAP.get(c, c) for c in order_str)


def build_fragment_filter() -> fragment_types.FragmentFilter:
    opts = fragment_types.FragmentOptions(
        max_heavies=70,
        max_rotatable_bonds=15,
        rotatable_smarts="[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]",
        cut_smarts="[#6+0;!$(*=,#[!#6])]!@!=!#[!#0;!#1;!$([CH2]);!$([CH3][CH2])]",
        num_cuts=MAX_CUTS,
        salt_remover="<none>", 
        method="chiral",
        min_heavies_per_const_frag=2,
        min_heavies_total_const_frag=4,
        max_up_enumerations=100,
    )
    return opts.get_fragment_filter()


def fragment_unique_molecules(
    unique_smiles: List[str],
    frag_filter: fragment_types.FragmentFilter,
) -> Dict[str, List[Any]]:
    mol_frags: Dict[str, List[Any]] = {}

    for smi in tqdm(unique_smiles, desc="  Fragmenting unique molecules", unit="mol"):
        rec = fragment_records.make_fragment_record_from_smiles(smi, frag_filter)
        if rec.errmsg is not None:
            continue

        # Add explicit [H] 1-cut fragmentations (captures -H <-> -F, -CH3, -Cl, -OH, etc.)
        try:
            h_frags = fragment_algorithm.get_hydrogen_fragmentations(
                rec.normalized_smiles, rec.num_normalized_heavies
            )
            all_frags = list(rec.fragmentations) + list(h_frags)
        except Exception:
            all_frags = list(rec.fragmentations)

        valid_frags = []
        seen_frag_keys = set()
        for f in all_frags:
            if f.variable_num_heavies > MAX_VARIABLE_HEAVIES:
                continue
            if f.variable_num_heavies > 0 and f.constant_num_heavies < (MIN_CORE_TO_VAR_RATIO * f.variable_num_heavies):
                continue
            if f.constant_num_heavies < 4:
                continue

            f_key = (
                f.num_cuts,
                f.constant_smiles,
                f.constant_symmetry_class,
                f.variable_smiles,
                f.variable_symmetry_class,
                f.attachment_order,
            )
            if f_key not in seen_frag_keys:
                seen_frag_keys.add(f_key)
                valid_frags.append(f)

        if valid_frags:
            mol_frags[smi] = valid_frags

    return mol_frags


def extract_env_smarts_by_radius(
    constant_smiles: str,
    constant_symmetry_class: str,
    ordered_constant: str,
    env_cache: Dict[Tuple[str, str, str], Tuple[str, str]],
) -> Tuple[str, str]:
    order_digits = "".join(c for c in ordered_constant if c in "123")
    order_0based = normalize_attachment_order(order_digits)
    cache_key = (constant_smiles, constant_symmetry_class, order_0based)
    if cache_key in env_cache:
        return env_cache[cache_key]

    try:
        center_list = environment.compute_constant_center_smarts_list(constant_smiles)
        r1_smarts = ""
        r2_smarts = ""
        if len(center_list) > 1:
            s1 = environment.get_all_possible_smarts([center_list[1]], constant_symmetry_class, order_0based)
            r1_smarts = sorted(s1)[0] if s1 else ""
        if len(center_list) > 2:
            s2 = environment.get_all_possible_smarts([center_list[2]], constant_symmetry_class, order_0based)
            r2_smarts = sorted(s2)[0] if s2 else ""
    except Exception:
        r1_smarts, r2_smarts = "", ""

    env_cache[cache_key] = (r1_smarts, r2_smarts)
    return r1_smarts, r2_smarts


def main() -> None:
    if not INPUT_PARQUET.exists():
        print(f"[!] Curated input file not found: {INPUT_PARQUET}")
        sys.exit(1)

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_PARQUET)
    df_intra = df[df["assay_compound_count"] >= 2].copy()
    print("Extracting intra-assay 1-cell MMPs (mmpdblib + Horvath 2016)...")
    print(
        f"[0] Loaded {len(df_intra):,} records across {df_intra['assay_chembl_id'].nunique():,} multi-compound assays "
        f"({df_intra['clean_smiles'].nunique():,} unique structures)"
    )

    frag_filter = build_fragment_filter()
    unique_smiles = sorted(df_intra["clean_smiles"].unique())
    mol_frags = fragment_unique_molecules(unique_smiles, frag_filter)
    print(f"[1] Successfully fragmented {len(mol_frags):,} / {len(unique_smiles):,} unique molecules")

    relabel_cache = index_algorithm.RelabelCache()
    env_cache: Dict[Tuple[str, str, str], Tuple[str, str]] = {}

    edge_rows: List[Dict[str, Any]] = []
    assay_groups = list(df_intra.groupby(["assay_chembl_id", "standard_type"], sort=False))

    for (assay_id, std_type), grp in tqdm(assay_groups, desc="  Indexing intra-assay MMPs", unit="assay"):
        if len(grp) < 2:
            continue

        const_buckets: Dict[Tuple[int, str, str], List[Tuple[Any, Any]]] = defaultdict(list)
        for row in grp.itertuples(index=False):
            frags = mol_frags.get(row.clean_smiles)
            if not frags:
                continue
            for f in frags:
                b_key = (f.num_cuts, f.constant_smiles, f.constant_symmetry_class)
                const_buckets[b_key].append((row, f))

        best_pair_edges: Dict[Tuple[str, str], Dict[str, Any]] = {}

        for (num_cuts, const_smi, const_symm), items in const_buckets.items():
            n_items = len(items)
            if n_items < 2 or n_items > 400:
                continue

            for i in range(n_items):
                row_i, frag_i = items[i]
                for j in range(i + 1, n_items):
                    row_j, frag_j = items[j]

                    if row_i.standard_inchi_key == row_j.standard_inchi_key:
                        continue
                    if frag_i.variable_smiles == frag_j.variable_smiles:
                        continue

                    max_var_heavies = max(frag_i.variable_num_heavies, frag_j.variable_num_heavies)
                    heavies_diff = abs(frag_i.variable_num_heavies - frag_j.variable_num_heavies)
                    if heavies_diff > MAX_HEAVIES_DIFF:
                        continue
                    if frag_i.constant_num_heavies < (MIN_CORE_TO_VAR_RATIO * max_var_heavies):
                        continue

                    try:
                        smirks, ordered_constant = index_algorithm.cansmirks(
                            num_cuts,
                            frag_i.variable_smiles,
                            frag_i.variable_symmetry_class,
                            frag_i.attachment_order,
                            const_smi,
                            const_symm,
                            frag_j.variable_smiles,
                            frag_j.variable_symmetry_class,
                            frag_j.attachment_order,
                            relabel_cache,
                        )
                    except Exception:
                        continue

                    lhs_var_smi, _, rhs_var_smi = smirks.partition(">>")

                    
                    frag_i_unlabeled = frag_i.variable_smiles.replace("[*:1]", "*").replace("[*:2]", "*")
                    lhs_unlabeled = lhs_var_smi.replace("[*:1]", "*").replace("[*:2]", "*").replace("[*:3]", "*")

                    if frag_i_unlabeled == lhs_unlabeled:
                        u_row, u_frag = row_i, frag_i
                        v_row, v_frag = row_j, frag_j
                    else:
                        u_row, u_frag = row_j, frag_j
                        v_row, v_frag = row_i, frag_i

                    pair_key = (
                        min(u_row.standard_inchi_key, v_row.standard_inchi_key),
                        max(u_row.standard_inchi_key, v_row.standard_inchi_key),
                    )

                
                    existing = best_pair_edges.get(pair_key)
                    if existing is not None:
                        if (u_frag.constant_num_heavies, -num_cuts) <= (
                            existing["constant_num_heavies"],
                            -existing["num_cuts"],
                        ):
                            continue

                    delta_pchembl = float(v_row.pchembl_value - u_row.pchembl_value)
                    abs_delta = abs(delta_pchembl)

                
                    env_r1, env_r2 = extract_env_smarts_by_radius(
                        const_smi, const_symm, ordered_constant, env_cache
                    )

                    
                    is_single_atom = (max_var_heavies <= 1) or (num_cuts == 2 and max_var_heavies <= 2 and heavies_diff <= 1)
                    is_bioisostere = (1 <= max_var_heavies <= 6) and (heavies_diff <= 3)

                    if abs_delta >= 2.0:
                        cliff_cat = "cliff_100x"
                    elif abs_delta >= 1.0:
                        cliff_cat = "cliff_10x"
                    else:
                        cliff_cat = "non_cliff"

                    best_pair_edges[pair_key] = {
                        "target_key": u_row.target_key,
                        "target_chembl_id": u_row.target_chembl_id,
                        "target_category": u_row.target_category,
                        "assay_chembl_id": assay_id,
                        "document_chembl_id": u_row.document_chembl_id,
                        "conditions_hash": u_row.conditions_hash,
                        "standard_type": std_type,
                        "assay_type": u_row.assay_type,
                        # Directed 1-Cell Endpoints (u -> v aligned with canonical SMIRKS)
                        "u_mol_chembl_id": u_row.molecule_chembl_id,
                        "v_mol_chembl_id": v_row.molecule_chembl_id,
                        "u_inchi_key": u_row.standard_inchi_key,
                        "v_inchi_key": v_row.standard_inchi_key,
                        "u_smiles": u_row.clean_smiles,
                        "v_smiles": v_row.clean_smiles,
                        "u_pchembl": float(u_row.pchembl_value),
                        "v_pchembl": float(v_row.pchembl_value),
                        "delta_pchembl": delta_pchembl,
                        "abs_delta_pchembl": abs_delta,
                        # Structural Transformation & Core Topology
                        "num_cuts": int(num_cuts),
                        "canonical_smirks": smirks,
                        "lhs_var_smiles": lhs_var_smi,
                        "rhs_var_smiles": rhs_var_smi,
                        "constant_smiles": const_smi,
                        "ordered_constant_smiles": ordered_constant,
                        "constant_symmetry_class": const_symm,
                        "u_var_heavies": int(u_frag.variable_num_heavies),
                        "v_var_heavies": int(v_frag.variable_num_heavies),
                        "heavies_diff": int(v_frag.variable_num_heavies - u_frag.variable_num_heavies),
                        "constant_num_heavies": int(u_frag.constant_num_heavies),
                        "env_smarts_r1": env_r1,
                        "env_smarts_r2": env_r2,
                        # Mechanistic & Cliff Classifications
                        "is_single_atom_edit": bool(is_single_atom),
                        "is_bioisostere_swap": bool(is_bioisostere),
                        "cliff_category": cliff_cat,
                    }

        edge_rows.extend(best_pair_edges.values())

    df_edges = pd.DataFrame(edge_rows)
    if df_edges.empty:
        print("[!] No intra-assay MMP edges were extracted.")
        sys.exit(1)

    df_edges.to_parquet(OUTPUT_PARQUET, index=False, compression="zstd")

    # Step 3: DuckDB Summary Audit
    con = duckdb.connect()
    out_str = str(OUTPUT_PARQUET).replace("\\", "/")
    summary = con.execute(
        f"""
        SELECT
            target_key,
            standard_type,
            COUNT(*) AS total_1cell_edges,
            SUM(CASE WHEN num_cuts = 1 THEN 1 ELSE 0 END) AS cuts_1,
            SUM(CASE WHEN num_cuts = 2 THEN 1 ELSE 0 END) AS cuts_2,
            SUM(CASE WHEN is_single_atom_edit THEN 1 ELSE 0 END) AS single_atom_edits,
            SUM(CASE WHEN is_bioisostere_swap THEN 1 ELSE 0 END) AS bioisostere_swaps,
            SUM(CASE WHEN cliff_category = 'cliff_10x' THEN 1 ELSE 0 END) AS cliffs_10x,
            SUM(CASE WHEN cliff_category = 'cliff_100x' THEN 1 ELSE 0 END) AS cliffs_100x
        FROM read_parquet('{out_str}')
        GROUP BY target_key, standard_type
        HAVING COUNT(*) >= 10
        ORDER BY total_1cell_edges DESC;
        """
    ).df()

    print("\nIntra-Assay 1-Cell MMP Edges Summary")
    print(f"Total 1-Cell Directed Edges Extracted: {len(df_edges):,}")
    print(summary.to_string(index=False))
    print(f"\nSaved 1-cell edges to: {OUTPUT_PARQUET}")


if __name__ == "__main__":
    main()