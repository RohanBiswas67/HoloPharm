import math
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors3D, rdFreeSASA, rdMolDescriptors, rdMolTransforms
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERTICES_PARQUET = PROJECT_ROOT / "data" / "curated" / "active_0cells_molecules.parquet"
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "curated" / "conformer_geometry_0cells.parquet"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "curated" / "checkpoints_task2_1"

KB_T_KCAL = 0.5924849  # k_B * 298.15 K in kcal/mol
NUM_CONFS = 8


def compute_out_of_plane_angle_deg(
    pos_center: np.ndarray,
    pos_a: np.ndarray,
    pos_b: np.ndarray,
    pos_c: np.ndarray,
) -> float:
    u_a = pos_a - pos_center
    u_b = pos_b - pos_center
    u_c = pos_c - pos_center

    na = float(np.linalg.norm(u_a))
    nb = float(np.linalg.norm(u_b))
    nc = float(np.linalg.norm(u_c))
    if na < 1e-6 or nb < 1e-6 or nc < 1e-6:
        return 0.0

    u_a /= na
    u_b /= nb
    u_c /= nc

    v1 = u_b - u_a
    v2 = u_c - u_a
    normal = np.cross(v1, v2)
    norm_n = float(np.linalg.norm(normal))
    if norm_n < 1e-6:
        return 0.0
    normal /= norm_n

    sin_chi = min(1.0, max(0.0, abs(float(np.dot(u_a, normal)))))
    return float(math.degrees(math.asin(sin_chi)))


def count_intramolecular_hbonds(mol_h: Chem.Mol, pos: np.ndarray) -> int:
    donors: List[Tuple[int, int]] = []
    acceptors: List[int] = []

    for atom in mol_h.GetAtoms():
        z = atom.GetAtomicNum()
        idx = atom.GetIdx()
        if z in (7, 8):
            if z == 8 or (z == 7 and atom.GetFormalCharge() <= 0):
                acceptors.append(idx)
            for nbr in atom.GetNeighbors():
                if nbr.GetAtomicNum() == 1:
                    donors.append((idx, nbr.GetIdx()))

    if not donors or not acceptors:
        return 0

    dist_mat = Chem.GetDistanceMatrix(mol_h)
    hb_count = 0

    for d_idx, h_idx in donors:
        p_d = pos[d_idx]
        p_h = pos[h_idx]
        v_hd = p_d - p_h
        norm_hd = float(np.linalg.norm(v_hd))
        if norm_hd < 1e-6:
            continue
        for a_idx in acceptors:
            if a_idx == d_idx or dist_mat[d_idx, a_idx] < 4:
                continue
            p_a = pos[a_idx]
            if float(np.linalg.norm(p_d - p_a)) <= 3.2:
                v_ha = p_a - p_h
                norm_ha = float(np.linalg.norm(v_ha))
                if norm_ha > 1e-6:
                    cos_ang = min(1.0, max(-1.0, float(np.dot(v_hd, v_ha) / (norm_hd * norm_ha))))
                    if math.degrees(math.acos(cos_ang)) >= 115.0:
                        hb_count += 1
    return hb_count


def find_cut_bond_dihedrals_and_exit_vectors(
    mol_h: Chem.Mol,
    reactive_core_indices: List[int],
    n_heavy: int,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
    core_set = set(reactive_core_indices)
    dihedrals: List[Tuple[int, int, int, int]] = []
    exit_bonds: List[Tuple[int, int]] = []

    for c_idx in reactive_core_indices:
        c_idx = int(c_idx)
        if c_idx >= n_heavy:
            continue
        c_atom = mol_h.GetAtomWithIdx(c_idx)
        c_heavy_nbrs = [n.GetIdx() for n in c_atom.GetNeighbors() if n.GetAtomicNum() > 1]
        if not c_heavy_nbrs:
            continue

        non_core_nbrs = [n for n in c_heavy_nbrs if n not in core_set]
        in_core_nbrs = [n for n in c_heavy_nbrs if n in core_set]

        target_nbrs = non_core_nbrs if non_core_nbrs else c_heavy_nbrs
        ref_nbrs = in_core_nbrs if in_core_nbrs else [n for n in c_heavy_nbrs if n != target_nbrs[0]]

        for v_idx in target_nbrs:
            exit_bonds.append((c_idx, int(v_idx)))
            v_atom = mol_h.GetAtomWithIdx(int(v_idx))
            v_nbrs = [n.GetIdx() for n in v_atom.GetNeighbors() if n.GetIdx() != c_idx]
            if ref_nbrs and v_nbrs:
                dihedrals.append((int(ref_nbrs[0]), c_idx, int(v_idx), int(v_nbrs[0])))

    return dihedrals, exit_bonds


def embed_and_optimize_ensemble(mol_h: Chem.Mol) -> List[Tuple[int, float]]:
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    params.timeout = 4  
    params.numThreads = 1

    try:
        AllChem.EmbedMultipleConfs(mol_h, numConfs=NUM_CONFS, params=params)
    except Exception:
        pass

    
    if mol_h.GetNumConformers() == 0:
        try:
            mol_h.RemoveAllConformers()
            params_rand = AllChem.ETKDGv3()
            params_rand.randomSeed = 42
            params_rand.useRandomCoords = True
            params_rand.maxIterations = 150
            params_rand.timeout = 3
            params_rand.numThreads = 1
            AllChem.EmbedMultipleConfs(mol_h, numConfs=4, params=params_rand)
        except Exception:
            pass


    if mol_h.GetNumConformers() == 0:
        mol_h.RemoveAllConformers()
        AllChem.Compute2DCoords(mol_h)

    valid_cids = [conf.GetId() for conf in mol_h.GetConformers()]
    if not valid_cids:
        
        conf = Chem.Conformer(mol_h.GetNumAtoms())
        cid = mol_h.AddConformer(conf, assignId=True)
        valid_cids = [cid]

    # MMFF94s optimization on ALL conformers
    energies: List[Tuple[int, float]] = []
    try:
        opt_res = AllChem.MMFFOptimizeMoleculeConfs(
            mol_h, maxIters=200, mmffVariant="MMFF94s", numThreads=1
        )
        if opt_res and len(opt_res) == len(valid_cids):
            for cid, (_, e_val) in zip(valid_cids, opt_res):
                e_float = float(e_val) if not (math.isnan(e_val) or math.isinf(e_val)) else 0.0
                energies.append((cid, e_float))
    except Exception:
        energies = []

    # Fallback to UFF 200-step optimization if MMFF94s parameters are missing for an atom type
    if not energies:
        try:
            uff_res = AllChem.UFFOptimizeMoleculeConfs(mol_h, maxIters=200, numThreads=1)
            if uff_res and len(uff_res) == len(valid_cids):
                for cid, (_, e_val) in zip(valid_cids, uff_res):
                    e_float = float(e_val) if not (math.isnan(e_val) or math.isinf(e_val)) else 0.0
                    energies.append((cid, e_float))
        except Exception:
            energies = []

    if not energies:
        energies = [(cid, 0.0) for cid in valid_cids]

    energies.sort(key=lambda x: x[1])
    return energies


def process_single_molecule(record: Dict[str, Any]) -> Dict[str, Any]:
    vid = int(record["vertex_id"])
    inchi_key = str(record["standard_inchi_key"])
    smi = str(record["clean_smiles"])
    reactive_indices = list(record.get("reactive_core_atom_indices", []))

    mol_no_h = Chem.MolFromSmiles(smi)
    n_heavy = mol_no_h.GetNumAtoms()
    mol_h = Chem.AddHs(mol_no_h)

    energies = embed_and_optimize_ensemble(mol_h)
    best_cid, e_min = energies[0]
    rel_energies = np.array([max(0.0, e - e_min) for _, e in energies], dtype=np.float64)

    boltz_unnorm = np.exp(-np.clip(rel_energies / KB_T_KCAL, 0.0, 50.0))
    boltz_weights = boltz_unnorm / np.sum(boltz_unnorm)

    s_conf = float(-np.sum(boltz_weights * np.log(np.clip(boltz_weights, 1e-12, 1.0))))
    p0_preorg = float(boltz_weights[0])
    e_strain_spread = float(np.sum(boltz_weights * rel_energies))

    conf_map = {c.GetId(): c for c in mol_h.GetConformers()}
    best_conf = conf_map.get(best_cid, mol_h.GetConformer())
    all_positions = best_conf.GetPositions()
    heavy_positions = all_positions[:n_heavy]

    # Out-of-plane pyramidality chi_i for heavy atoms (Smiesko et al. 2025)
    heavy_pyramidality = np.zeros(n_heavy, dtype=np.float32)
    n_pyramidalities: List[float] = []

    for idx in range(n_heavy):
        atom = mol_h.GetAtomWithIdx(idx)
        nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
        if len(nbrs) == 3:
            chi = compute_out_of_plane_angle_deg(
                all_positions[idx],
                all_positions[nbrs[0]],
                all_positions[nbrs[1]],
                all_positions[nbrs[2]],
            )
            heavy_pyramidality[idx] = chi
            if atom.GetAtomicNum() == 7:
                n_pyramidalities.append(chi)

    max_chi_n = float(max(n_pyramidalities)) if n_pyramidalities else 0.0
    mean_chi_n = float(np.mean(n_pyramidalities)) if n_pyramidalities else 0.0

    # Cut-Bond Torsion Profile (<sin tau>, <cos tau>, R_torsion) & 3D Exit Vectors (Ishikura 2026)
    dihedrals, exit_bonds = find_cut_bond_dihedrals_and_exit_vectors(mol_h, reactive_indices, n_heavy)
    sin_tau_boltz = 0.0
    cos_tau_boltz = 1.0
    r_torsion = 1.0

    if dihedrals:
        i_a, i_b, i_c, i_d = dihedrals[0]
        sin_vals = []
        cos_vals = []
        for (cid, _) in energies:
            conf_c = conf_map.get(cid, best_conf)
            try:
                tau_deg = rdMolTransforms.GetDihedralDeg(conf_c, i_a, i_b, i_c, i_d)
                if math.isnan(tau_deg) or math.isinf(tau_deg):
                    tau_deg = 0.0
            except Exception:
                tau_deg = 0.0
            tau_rad = math.radians(tau_deg)
            sin_vals.append(math.sin(tau_rad))
            cos_vals.append(math.cos(tau_rad))
        sin_tau_boltz = float(np.sum(boltz_weights * np.array(sin_vals)))
        cos_tau_boltz = float(np.sum(boltz_weights * np.array(cos_vals)))
        r_torsion = float(math.sqrt(sin_tau_boltz ** 2 + cos_tau_boltz ** 2))

    d_exit = 0.0
    theta_exit_deg = 0.0
    if len(exit_bonds) >= 2:
        (c1, v1), (c2, v2) = exit_bonds[0], exit_bonds[1]
        d_exit = float(np.linalg.norm(all_positions[c1] - all_positions[c2]))
        u1 = all_positions[v1] - all_positions[c1]
        u2 = all_positions[v2] - all_positions[c2]
        n1, n2 = float(np.linalg.norm(u1)), float(np.linalg.norm(u2))
        if n1 > 1e-6 and n2 > 1e-6:
            cos_th = min(1.0, max(-1.0, float(np.dot(u1 / n1, u2 / n2))))
            theta_exit_deg = float(math.degrees(math.acos(cos_th)))
    elif len(exit_bonds) == 1:
        c1, v1 = exit_bonds[0]
        d_exit = float(np.linalg.norm(all_positions[v1] - all_positions[c1]))

    # Intramolecular H-bond self-locking trap count (Smiesko et al. 2025)
    n_intra_hb = count_intramolecular_hbonds(mol_h, all_positions)

    # Per-atom Lee-Richards SASA (Thapa et al. 2020) and 3D shape descriptors
    atom_sasa_heavy = np.zeros(n_heavy, dtype=np.float32)
    total_sasa = 0.0
    try:
        radii = rdFreeSASA.classifyAtoms(mol_h)
        total_sasa = float(rdFreeSASA.CalcSASA(mol_h, radii, confIdx=best_conf.GetId()))
        for idx in range(n_heavy):
            a_sasa = float(mol_h.GetAtomWithIdx(idx).GetProp("SASA"))
            for nbr in mol_h.GetAtomWithIdx(idx).GetNeighbors():
                if nbr.GetAtomicNum() == 1 and nbr.HasProp("SASA"):
                    a_sasa += float(nbr.GetProp("SASA"))
            atom_sasa_heavy[idx] = a_sasa
    except Exception:
        total_sasa = float(rdMolDescriptors.CalcLabuteASA(mol_no_h))
        atom_sasa_heavy[:] = total_sasa / max(1, n_heavy)

    try:
        cid_valid = best_conf.GetId()
        npr1 = float(Descriptors3D.NPR1(mol_h, confId=cid_valid))
        npr2 = float(Descriptors3D.NPR2(mol_h, confId=cid_valid))
        asphericity = float(Descriptors3D.Asphericity(mol_h, confId=cid_valid))
        radius_gyr = float(Descriptors3D.RadiusOfGyration(mol_h, confId=cid_valid))
        if math.isnan(npr1) or math.isnan(npr2):
            npr1, npr2, asphericity, radius_gyr = 0.5, 0.5, 0.0, 0.0
    except Exception:
        npr1, npr2, asphericity, radius_gyr = 0.5, 0.5, 0.0, 0.0

    atomic_nums_all = [a.GetAtomicNum() for a in mol_h.GetAtoms()]

    return {
        "vertex_id": vid,
        "standard_inchi_key": inchi_key,
        "num_confs_generated": len(energies),
        "boltz_entropy_s_conf": s_conf,
        "boltz_preorg_p0": p0_preorg,
        "boltz_strain_spread_kcal": e_strain_spread,
        "num_intra_hbonds": int(n_intra_hb),
        "max_nitrogen_pyramidality_deg": max_chi_n,
        "mean_nitrogen_pyramidality_deg": mean_chi_n,
        "cut_sin_tau_boltz": sin_tau_boltz,
        "cut_cos_tau_boltz": cos_tau_boltz,
        "cut_r_torsion": r_torsion,
        "exit_vector_dist_A": d_exit,
        "exit_vector_angle_deg": theta_exit_deg,
        "total_sasa_A2": total_sasa,
        "npr1": npr1,
        "npr2": npr2,
        "asphericity": asphericity,
        "radius_of_gyration_A": radius_gyr,
        "heavy_atom_pyramidality_deg": heavy_pyramidality.tolist(),
        "heavy_atom_sasa_A2": atom_sasa_heavy.tolist(),
        "heavy_coords_xyz_A": heavy_positions.flatten().astype(np.float32).tolist(),
        "all_atomic_numbers": atomic_nums_all,
        "all_coords_xyz_A": all_positions.flatten().astype(np.float32).tolist(),
    }


def main() -> None:
    if not VERTICES_PARQUET.exists():
        print(f"Error: Required input file not found: {VERTICES_PARQUET}")
        sys.exit(1)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    df_vertices = pd.read_parquet(VERTICES_PARQUET)
    total_mols = len(df_vertices)

    print("Generating 8-conformer ETKDGv3 + MMFF94s ensembles...")
    print(f"[*] Target: {total_mols:,} active 0-cell molecules (Native C++ MMFFOptimizeMoleculeConfs)")

    completed_results: List[Dict[str, Any]] = []
    done_vids = set()
    for ckpt_file in sorted(CHECKPOINT_DIR.glob("chunk_*.parquet")):
        df_ckpt = pd.read_parquet(ckpt_file)
        for rec in df_ckpt.to_dict(orient="records"):
            completed_results.append(rec)
            done_vids.add(int(rec["vertex_id"]))

    if done_vids:
        print(f"[*] Resuming from checkpoint: {len(done_vids):,} / {total_mols:,} molecules already processed.")

    remaining_df = df_vertices[~df_vertices["vertex_id"].isin(done_vids)]
    records = remaining_df[
        ["vertex_id", "standard_inchi_key", "clean_smiles", "reactive_core_atom_indices"]
    ].to_dict(orient="records")

    num_workers = max(1, (os.cpu_count() or 4) - 1)
    save_every = 200

    if records:
        print(f"[*] Streaming multiprocessing Pool across {num_workers} CPU workers...")
        with mp.Pool(processes=num_workers, maxtasksperchild=200) as pool:
            batch_out: List[Dict[str, Any]] = []
            ckpt_idx = len(list(CHECKPOINT_DIR.glob("chunk_*.parquet")))

            for res in tqdm(
                pool.imap_unordered(process_single_molecule, records, chunksize=4),
                total=len(records),
                desc="  Full-Quality 3D Ensembles",
                unit="mol",
            ):
                batch_out.append(res)
                if len(batch_out) >= save_every:
                    batch_out.sort(key=lambda x: x["vertex_id"])
                    ckpt_path = CHECKPOINT_DIR / f"chunk_{ckpt_idx:04d}.parquet"
                    pd.DataFrame(batch_out).to_parquet(ckpt_path, index=False, compression="zstd")
                    completed_results.extend(batch_out)
                    batch_out = []
                    ckpt_idx += 1

            if batch_out:
                batch_out.sort(key=lambda x: x["vertex_id"])
                ckpt_path = CHECKPOINT_DIR / f"chunk_{ckpt_idx:04d}.parquet"
                pd.DataFrame(batch_out).to_parquet(ckpt_path, index=False, compression="zstd")
                completed_results.extend(batch_out)

    completed_results.sort(key=lambda x: x["vertex_id"])
    df_out = pd.DataFrame(completed_results)
    df_out.to_parquet(OUTPUT_PARQUET, index=False, compression="zstd")

    con = duckdb.connect()
    out_str = str(OUTPUT_PARQUET).replace("\\", "/")
    summary = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_0cells,
            ROUND(AVG(boltz_preorg_p0), 3) AS mean_preorg_p0,
            ROUND(AVG(boltz_entropy_s_conf), 3) AS mean_s_conf,
            ROUND(AVG(max_nitrogen_pyramidality_deg), 2) AS mean_max_chi_N_deg,
            SUM(CASE WHEN max_nitrogen_pyramidality_deg >= 7.0 THEN 1 ELSE 0 END) AS pyramidal_N_mols,
            SUM(CASE WHEN num_intra_hbonds > 0 THEN 1 ELSE 0 END) AS intra_hbond_trap_mols,
            ROUND(AVG(cut_r_torsion), 3) AS mean_cut_r_torsion,
            ROUND(AVG(total_sasa_A2), 1) AS mean_sasa_A2
        FROM read_parquet('{out_str}');
        """
    ).df()
    print("\nSummary of Conformer Torsion and 3D Geometry Features for Active 0-Cell Molecules:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    mp.freeze_support()
    main()