import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple, Any

import duckdb
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EDGES_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_edges_1cells.parquet"
VERTICES_OUTPUT = PROJECT_ROOT / "data" / "curated" / "active_0cells_molecules.parquet"
CYCLES_PARQUET = PROJECT_ROOT / "data" / "curated" / "double_transformation_2cells.parquet"


def strip_wildcards_to_core_queries(constant_smiles: str) -> List[Tuple[Chem.Mol, List[int]]]:
    results: List[Tuple[Chem.Mol, List[int]]] = []
    for frag_smi in constant_smiles.split("."):
        mol = Chem.MolFromSmiles(frag_smi, sanitize=False)
        if mol is None:
            continue

        rw = Chem.RWMol(mol)
        dummy_indices = []

        for atom in rw.GetAtoms():
            if atom.GetAtomicNum() == 0:
                dummy_indices.append(atom.GetIdx())
                for nbr in atom.GetNeighbors():
                    nbr.SetIntProp("_is_anchor", 1)

        for d_idx in sorted(dummy_indices, reverse=True):
            rw.RemoveAtom(d_idx)

        core_mol = rw.GetMol()
        try:
            Chem.SanitizeMol(core_mol)
        except Exception:
            continue

        anchors = [a.GetIdx() for a in core_mol.GetAtoms() if a.HasProp("_is_anchor")]
        results.append((core_mol, anchors))

    return results


def find_attachment_atoms_in_molecule(
    mol: Chem.Mol,
    core_queries: List[Tuple[Chem.Mol, List[int]]],
) -> Tuple[List[int], List[int], List[int]]:
    n_atoms = mol.GetNumAtoms()
    all_indices = set(range(n_atoms))

    matched_core_atoms: Set[int] = set()
    attach_core_indices: Set[int] = set()

    for core_q, anchor_q_indices in core_queries:
        matches = mol.GetSubstructMatches(core_q)
        if not matches:
            continue
        
        best_match = matches[0]
        matched_core_atoms.update(best_match)
        for q_idx in anchor_q_indices:
            if q_idx < len(best_match):
                attach_core_indices.add(best_match[q_idx])

    var_atom_indices = sorted(all_indices - matched_core_atoms)
    attach_list = sorted(attach_core_indices)

    # Compute 2-hop boundary sphere around attach_core_indices (includes the attachment atom + R-group + 2 core hops)
    boundary_sphere: Set[int] = set(attach_list) | set(var_atom_indices)
    frontier = set(attach_list)
    for _ in range(2):
        next_frontier = set()
        for idx in frontier:
            atom = mol.GetAtomWithIdx(idx)
            for nbr in atom.GetNeighbors():
                n_idx = nbr.GetIdx()
                if n_idx not in boundary_sphere:
                    boundary_sphere.add(n_idx)
                    next_frontier.add(n_idx)
        frontier = next_frontier

    return attach_list, sorted(boundary_sphere), var_atom_indices


def main() -> None:
    if not EDGES_PARQUET.exists() or not CYCLES_PARQUET.exists():
        print(f"Error: Required input files not found. Please run 04_mine_4cycles.py first.")
        sys.exit(1)

    df_edges = pd.read_parquet(EDGES_PARQUET)
    df_cycles = pd.read_parquet(CYCLES_PARQUET)

    active_mols: Dict[str, Tuple[str, str]] = {}
    for row in df_edges[["u_inchi_key", "u_smiles", "u_mol_chembl_id"]].drop_duplicates().itertuples(index=False):
        active_mols[row.u_inchi_key] = (row.u_smiles, row.u_mol_chembl_id)
    for row in df_edges[["v_inchi_key", "v_smiles", "v_mol_chembl_id"]].drop_duplicates().itertuples(index=False):
        active_mols[row.v_inchi_key] = (row.v_smiles, row.v_mol_chembl_id)

    sorted_inchi_keys = sorted(active_mols.keys())
    inchi_to_vid = {ik: vid for vid, ik in enumerate(sorted_inchi_keys)}
    print(f"[1] Identified {len(sorted_inchi_keys):,} unique active 0-cell molecules participating in 1-cells/2-cells")

    # Compute RDKit Mol objects, physicochemical baseline controls (Guasch et al. 2024),
    # and aggregate all attachment atom indices across edges for each 0-cell molecule
    mol_cache: Dict[str, Chem.Mol] = {}
    vertex_rows: List[Dict[str, Any]] = []

    for ik in tqdm(sorted_inchi_keys, desc="  Computing 0-cell physchem & Mol cache", unit="mol"):
        smi, mol_id = active_mols[ik]
        mol = Chem.MolFromSmiles(smi)
        mol_cache[ik] = mol

        clogp = float(Crippen.MolLogP(mol))
        tpsa = float(rdMolDescriptors.CalcTPSA(mol))
        mw = float(Descriptors.MolWt(mol))
        hbd = int(rdMolDescriptors.CalcNumHBD(mol))
        hba = int(rdMolDescriptors.CalcNumHBA(mol))
        rot_bonds = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        num_rings = int(rdMolDescriptors.CalcNumRings(mol))
        fsp3 = float(rdMolDescriptors.CalcFractionCSP3(mol))

        vertex_rows.append(
            {
                "vertex_id": inchi_to_vid[ik],
                "standard_inchi_key": ik,
                "molecule_chembl_id": mol_id,
                "clean_smiles": smi,
                "num_heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "mol_wt": mw,
                "crippen_clogp": clogp,
                "tpsa": tpsa,
                "num_hbd": hbd,
                "num_hba": hba,
                "num_rotatable_bonds": rot_bonds,
                "num_rings": num_rings,
                "fraction_csp3": fsp3,
            }
        )

    df_vertices = pd.DataFrame(vertex_rows)
    clogp_map = dict(zip(df_vertices["standard_inchi_key"], df_vertices["crippen_clogp"]))
    tpsa_map = dict(zip(df_vertices["standard_inchi_key"], df_vertices["tpsa"]))

    
    unique_constants = df_edges["constant_smiles"].unique()
    const_query_cache: Dict[str, List[Tuple[Chem.Mol, List[int]]]] = {}
    for c_smi in tqdm(unique_constants, desc="  Compiling core substructure queries", unit="core"):
        const_query_cache[c_smi] = strip_wildcards_to_core_queries(c_smi)

    
    pair_align_cache: Dict[Tuple[str, str], Tuple[List[int], List[int], List[int]]] = {}
    mol_all_attachment_atoms: Dict[str, Set[int]] = defaultdict(set)

    u_attach_col = []
    v_attach_col = []
    u_boundary_col = []
    v_boundary_col = []

    for row in tqdm(
        df_edges[["u_inchi_key", "v_inchi_key", "constant_smiles"]].itertuples(index=False),
        total=len(df_edges),
        desc="  Aligning 1-cell cut-bond atom indices",
        unit="edge",
    ):
        c_smi = row.constant_smiles
        core_queries = const_query_cache.get(c_smi, [])

        u_key = (row.u_inchi_key, c_smi)
        if u_key not in pair_align_cache:
            pair_align_cache[u_key] = find_attachment_atoms_in_molecule(mol_cache[row.u_inchi_key], core_queries)
        u_att, u_bnd, _ = pair_align_cache[u_key]
        mol_all_attachment_atoms[row.u_inchi_key].update(u_att)

        v_key = (row.v_inchi_key, c_smi)
        if v_key not in pair_align_cache:
            pair_align_cache[v_key] = find_attachment_atoms_in_molecule(mol_cache[row.v_inchi_key], core_queries)
        v_att, v_bnd, _ = pair_align_cache[v_key]
        mol_all_attachment_atoms[row.v_inchi_key].update(v_att)

        u_attach_col.append(u_att)
        v_attach_col.append(v_att)
        u_boundary_col.append(u_bnd)
        v_boundary_col.append(v_bnd)

    
    df_vertices["reactive_core_atom_indices"] = [
        sorted(mol_all_attachment_atoms.get(ik, set())) for ik in df_vertices["standard_inchi_key"]
    ]
    df_vertices.to_parquet(VERTICES_OUTPUT, index=False, compression="zstd")
    
    df_edges["u_vertex_id"] = df_edges["u_inchi_key"].map(inchi_to_vid)
    df_edges["v_vertex_id"] = df_edges["v_inchi_key"].map(inchi_to_vid)
    df_edges["u_attach_core_indices"] = u_attach_col
    df_edges["v_attach_core_indices"] = v_attach_col
    df_edges["u_boundary_2hop_indices"] = u_boundary_col
    df_edges["v_boundary_2hop_indices"] = v_boundary_col

    u_clogp = df_edges["u_inchi_key"].map(clogp_map)
    v_clogp = df_edges["v_inchi_key"].map(clogp_map)
    df_edges["delta_clogp"] = (v_clogp - u_clogp).astype(float)
    df_edges["delta_tpsa"] = (df_edges["v_inchi_key"].map(tpsa_map) - df_edges["u_inchi_key"].map(tpsa_map)).astype(float)

    df_edges["delta_lle"] = (df_edges["delta_pchembl"] - df_edges["delta_clogp"]).astype(float)
    df_edges["is_lipophilicity_driven_cliff"] = (df_edges["abs_delta_pchembl"] >= 1.0) & (
        df_edges["delta_lle"].abs() < 0.5
    )


    tmp_edges = EDGES_PARQUET.with_suffix(".parquet.tmp")
    df_edges.to_parquet(tmp_edges, index=False, compression="zstd")
    os.replace(tmp_edges, EDGES_PARQUET)

    # Enrich 2-cell plaquettes with vertex_ids and Guasch (2024) mundane vs. surprising nonadditivity flags
    df_cycles["m00_vertex_id"] = df_cycles["m00_inchi_key"].map(inchi_to_vid)
    df_cycles["m10_vertex_id"] = df_cycles["m10_inchi_key"].map(inchi_to_vid)
    df_cycles["m01_vertex_id"] = df_cycles["m01_inchi_key"].map(inchi_to_vid)
    df_cycles["m11_vertex_id"] = df_cycles["m11_inchi_key"].map(inchi_to_vid)

    c00 = df_cycles["m00_inchi_key"].map(clogp_map)
    c10 = df_cycles["m10_inchi_key"].map(clogp_map)
    c01 = df_cycles["m01_inchi_key"].map(clogp_map)
    c11 = df_cycles["m11_inchi_key"].map(clogp_map)
    df_cycles["dd_clogp"] = ((c11 - c10) - (c01 - c00)).astype(float)
    df_cycles["dd_lle"] = (df_cycles["dd_y"] - df_cycles["dd_clogp"]).astype(float)


    tmp_cycles = CYCLES_PARQUET.with_suffix(".parquet.tmp")
    df_cycles.to_parquet(tmp_cycles, index=False, compression="zstd")
    os.replace(tmp_cycles, CYCLES_PARQUET)


    con = duckdb.connect()
    e_str = str(EDGES_PARQUET).replace("\\", "/")

    print(f"  * Active 0-Cells (Vertices M_0):  {len(df_vertices):,} unique molecules -> {VERTICES_OUTPUT.name}")
    print(f"  * Directed 1-Cells (Edges M_1):   {len(df_edges):,} intra-assay MMPs  -> {EDGES_PARQUET.name}")
    print(f"  * Plaquette 2-Cells (Cycles M_2): {len(df_cycles):,} 4-cycles          -> {CYCLES_PARQUET.name}")

    align_stats = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_edges,
            SUM(CASE WHEN len(u_attach_core_indices) > 0 AND len(v_attach_core_indices) > 0 THEN 1 ELSE 0 END) AS aligned_edges,
            ROUND(100.0 * SUM(CASE WHEN len(u_attach_core_indices) > 0 AND len(v_attach_core_indices) > 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS aligned_pct,
            SUM(CASE WHEN abs_delta_pchembl >= 1.0 AND NOT is_lipophilicity_driven_cliff THEN 1 ELSE 0 END) AS true_recognition_cliffs_10x
        FROM read_parquet('{e_str}');
        """
    ).df()
    print("\nCut-bond attachment alignment & Guasch (2024) cliff breakdown:")
    print(align_stats.to_string(index=False))


if __name__ == "__main__":
    main()