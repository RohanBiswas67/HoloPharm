import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from scipy.special import erf
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERTICES_PARQUET = PROJECT_ROOT / "data" / "curated" / "active_0cells_molecules.parquet"
CONFORMER_PARQUET = PROJECT_ROOT / "data" / "curated" / "conformer_geometry_0cells.parquet"
EDGES_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_edges_1cells.parquet"
CYCLES_PARQUET = PROJECT_ROOT / "data" / "curated" / "double_transformation_2cells.parquet"
OUTPUT_QM_PARQUET = PROJECT_ROOT / "data" / "curated" / "quantum_stalks_0cells.parquet"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "curated" / "checkpoints_task2_2"

FEATURES_DIR = PROJECT_ROOT / "data" / "features"
CONFORMER_PT = FEATURES_DIR / "conformer_geometry.pt"
QUANTUM_PT = FEATURES_DIR / "quantum_stalk_tensors.pt"

ANGSTROM_TO_BOHR = 1.8897261246257702
HARTREE_TO_KCAL = 627.5094740631
HARTREE_TO_EV = 27.211386245988

ELEMENT_BASIC: Dict[int, Tuple[float, float, float]] = {
    1:  (0.80, 1.0,  47.25),
    5:  (1.45, 3.0,  78.50),
    6:  (1.38, 4.0,  73.06),
    7:  (1.28, 5.0,  65.40),
    8:  (1.20, 6.0,  58.20),
    9:  (1.12, 7.0,  52.80),
    14: (1.95, 4.0, 125.00),
    15: (1.85, 5.0, 114.50),
    16: (1.76, 6.0, 108.40),
    17: (1.68, 7.0, 102.60),
    34: (2.02, 6.0, 128.00),
    35: (1.92, 7.0, 126.40),
    53: (2.25, 7.0, 156.80),
}
DEFAULT_BASIC = (1.45, 4.0, 80.00)

IONIZABLE_SMARTS_DEFS: List[Tuple[str, str, float, bool, int]] = [
    ("sulfonic_acid", "[$(S(=O)(=O)[OH])]", 1.5, True, 0),
    ("carboxylic_acid", "[CX3](=O)[OX2H1]", 4.2, True, 2),
    ("tetrazole", "[cX3]1[nX2][nX2][nX2][nX3H1]1", 4.8, True, 4),
    ("acyl_sulfonamide", "[SX4](=O)(=O)[NX3H1][CX3](=O)", 4.9, True, 3),
    ("aromatic_thiol", "[sX2H1,SX2H1][c]", 6.5, True, 0),
    ("sulfonamide", "[SX4](=O)(=O)[NX3H1,NX3H2]", 9.8, True, 3),
    ("phenol", "[OX2H1][c]", 9.9, True, 0),
    ("guanidine", "[NX3][CX3](=[NX2])[NX3]", 12.5, False, 2),
    ("amidine", "[CX3](=[NX2])[NX3]", 11.2, False, 1),
    ("aliphatic_amine", "[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N[c]);!$(N=*)][CX4]", 9.6, False, 0),
    ("imidazole", "[nX2]1[c][nX3H1][c][c]1", 6.8, False, 0),
    ("pyridine_like", "[nX2;H0;r6]", 5.2, False, 0),
    ("aniline", "[NX3;H2,H1;!$(NC=O);!$(NS=O)][c]", 4.6, False, 0),
]
COMPILED_IONIZABLE_SMARTS = [
    (name, Chem.MolFromSmarts(sma), pka0, is_acid, idx_pos)
    for name, sma, pka0, is_acid, idx_pos in IONIZABLE_SMARTS_DEFS
]

_WORKER_DIR: Optional[Path] = None
_WORKER_XTB_BIN: Optional[str] = None
_WORKER_ENV: Optional[Dict[str, str]] = None
_PTABLE = Chem.GetPeriodicTable()


def _init_worker(xtb_bin_path: str) -> None:
    global _WORKER_DIR, _WORKER_XTB_BIN, _WORKER_ENV
    _WORKER_XTB_BIN = xtb_bin_path
    _WORKER_DIR = Path(tempfile.mkdtemp(prefix=f"holopharm_xtb_w{os.getpid()}_"))
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    _WORKER_ENV = env


def rbf_expand_vector(
    values: np.ndarray,
    nu: float,
    delta: float,
    n_centers: int,
) -> np.ndarray:
    centers = nu + np.arange(n_centers, dtype=np.float64) * delta
    diff = values[:, None] - centers[None, :]
    rbf_matrix = np.exp(-(diff ** 2) / delta)
    return np.mean(rbf_matrix, axis=0).astype(np.float32)

# QM-modulated empirical Henderson-Hasselbalch estimator (not a full thermodynamic-cycle pKa)
def compute_ph74_micro_pka_and_protonation(
    mol_no_h: Chem.Mol,
    vn_kcal_heavy: np.ndarray,
    deloc_sum_heavy: np.ndarray,
    q_heavy: np.ndarray,
) -> Dict[str, Any]:
    n_heavy = mol_no_h.GetNumAtoms()
    atom_ion_charge_74 = np.zeros(n_heavy, dtype=np.float32)
    acid_pkas: List[float] = []
    base_pkas: List[float] = []
    visited_atoms = set()

    for _, patt, pka0, is_acid, idx_pos in COMPILED_IONIZABLE_SMARTS:
        if patt is None:
            continue
        matches = mol_no_h.GetSubstructMatches(patt)
        for m in matches:
            atom_idx = int(m[min(idx_pos, len(m) - 1)])
            if atom_idx in visited_atoms or atom_idx >= n_heavy:
                continue
            visited_atoms.add(atom_idx)

            vn_val = float(vn_kcal_heavy[atom_idx])
            deloc_val = float(deloc_sum_heavy[atom_idx])
            q_val = float(q_heavy[atom_idx])

            dpka_mesp = -0.085 * vn_val
            dpka_deloc = -0.35 * (deloc_val - 1.5) if is_acid else -0.25 * (deloc_val - 1.5)
            dpka_charge = -1.20 * q_val
            pka_site = float(np.clip(pka0 + dpka_mesp + dpka_deloc + dpka_charge, 0.5, 14.0))

            if is_acid:
                acid_pkas.append(pka_site)
                f_deprot = 1.0 / (1.0 + (10.0 ** (pka_site - 7.4)))
                atom_ion_charge_74[atom_idx] = float(-f_deprot)
            else:
                base_pkas.append(pka_site)
                f_prot = 1.0 / (1.0 + (10.0 ** (7.4 - pka_site)))
                atom_ion_charge_74[atom_idx] = float(+f_prot)

    most_acidic_pka = float(min(acid_pkas)) if acid_pkas else 14.0
    most_basic_pka = float(max(base_pkas)) if base_pkas else 0.0

    net_charge_ph74 = float(np.sum(atom_ion_charge_74))
    total_abs_ion_ph74 = float(np.sum(np.abs(atom_ion_charge_74)))
    formal_q = float(Chem.GetFormalCharge(mol_no_h))
    protonation_shift_74 = float(abs(net_charge_ph74 - formal_q))
    is_zwitterion_74 = int(
        (any(atom_ion_charge_74 < -0.25) and any(atom_ion_charge_74 > 0.25))
    )

    return {
        "most_acidic_pka": most_acidic_pka,
        "most_basic_pka": most_basic_pka,
        "net_charge_ph74": net_charge_ph74,
        "total_abs_ion_ph74": total_abs_ion_ph74,
        "protonation_shift_ph74": protonation_shift_74,
        "is_zwitterion_ph74": is_zwitterion_74,
        "atom_ion_charge_ph74": atom_ion_charge_74.tolist(),
    }


def run_native_xtb_on_molecule(
    mol_no_h: Chem.Mol,
    atomic_nums: List[int],
    coords_A: np.ndarray,
    n_heavy: int,
    heavy_sasa_A2: np.ndarray,
    net_charge: int,
) -> Dict[str, Any]:
    global _WORKER_DIR, _WORKER_XTB_BIN, _WORKER_ENV
    if _WORKER_DIR is None:
        _init_worker(shutil.which("xtb") or "xtb")

    wdir = _WORKER_DIR
    n_total = len(atomic_nums)
    coords_bohr = coords_A * ANGSTROM_TO_BOHR

    for fname in ("charges", "wbo", "xtbrestart", "xtbtopo.mol"):
        fpath = wdir / fname
        if fpath.exists():
            try:
                fpath.unlink()
            except Exception:
                pass

    xyz_lines = [f"{n_total}", "holopharm_0cell"]
    for z, (x, y, zc) in zip(atomic_nums, coords_A):
        sym = _PTABLE.GetElementSymbol(int(z))
        xyz_lines.append(f"{sym:<3s} {x:12.6f} {y:12.6f} {zc:12.6f}")
    (wdir / "m.xyz").write_text("\n".join(xyz_lines), encoding="utf-8")

    cmd = [_WORKER_XTB_BIN, "m.xyz", "--gfn", "2", "--alpb", "water", "--vfukui"]
    if net_charge != 0:
        cmd.extend(["--chrg", str(net_charge)])

    xtb_ok = False
    stdout = ""
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(wdir),
            env=_WORKER_ENV,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
        )
        stdout = proc.stdout
        if (wdir / "charges").exists() and "HOMO-LUMO GAP" in stdout:
            xtb_ok = True
    except Exception:
        xtb_ok = False

    alpha_arr = np.zeros(n_total, dtype=np.float64)
    z_val_arr = np.zeros(n_total, dtype=np.float64)
    v_vdw_arr = np.zeros(n_total, dtype=np.float64)
    for i, z in enumerate(atomic_nums):
        a_b, zv, vv = ELEMENT_BASIC.get(int(z), DEFAULT_BASIC)
        alpha_arr[i], z_val_arr[i], v_vdw_arr[i] = a_b, zv, vv

    diff_xyz_bohr = coords_bohr[:, None, :] - coords_bohr[None, :, :]
    dist_bohr = np.linalg.norm(diff_xyz_bohr, axis=-1)
    dist_A_mat = dist_bohr / ANGSTROM_TO_BOHR
    np.fill_diagonal(dist_bohr, 1.0e10)

    q_water = np.zeros(n_total, dtype=np.float64)
    cov_cn = np.zeros(n_total, dtype=np.float64)
    c6_aa = np.zeros(n_total, dtype=np.float64)
    alpha_pol = np.zeros(n_total, dtype=np.float64)
    fukui_plus = np.zeros(n_total, dtype=np.float64)
    fukui_minus = np.zeros(n_total, dtype=np.float64)
    fukui_rad = np.zeros(n_total, dtype=np.float64)
    wbo_mat = np.zeros((n_total, n_total), dtype=np.float64)

    eps_homo_ev = -9.50
    eps_lumo_ev = -6.00
    gap_hl_ev = 3.50
    dg_solv_total_kcal = -6.50
    dg_elec_kcal = -5.50
    dg_sasa_kcal = 0.50
    dg_hb_kcal = -1.50
    dipole_debye = 3.00

    if xtb_ok:
        try:
            q_lines = (wdir / "charges").read_text(encoding="utf-8").split()
            if len(q_lines) == n_total:
                q_water = np.array([float(x) for x in q_lines], dtype=np.float64)
        except Exception:
            pass

        if (wdir / "wbo").exists():
            try:
                for line in (wdir / "wbo").read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 3:
                        u_idx = int(parts[0]) - 1
                        v_idx = int(parts[1]) - 1
                        w_val = float(parts[2])
                        if 0 <= u_idx < n_total and 0 <= v_idx < n_total:
                            wbo_mat[u_idx, v_idx] = w_val
                            wbo_mat[v_idx, u_idx] = w_val
            except Exception:
                pass

        lines = stdout.splitlines()
        n_lines = len(lines)
        i = 0
        while i < n_lines:
            line = lines[i]
            if "(HOMO)" in line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        eps_homo_ev = float(parts[-2])
                    except Exception:
                        pass
            elif "(LUMO)" in line:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        eps_lumo_ev = float(parts[-2])
                    except Exception:
                        pass
            elif "-> Gsolv" in line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        dg_solv_total_kcal = float(parts[3]) * HARTREE_TO_KCAL
                    except Exception:
                        pass
            elif "-> Gelec" in line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        dg_elec_kcal = float(parts[3]) * HARTREE_TO_KCAL
                    except Exception:
                        pass
            elif "-> Gsasa" in line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        dg_sasa_kcal = float(parts[3]) * HARTREE_TO_KCAL
                    except Exception:
                        pass
            elif "-> Ghb" in line:
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        dg_hb_kcal = float(parts[3]) * HARTREE_TO_KCAL
                    except Exception:
                        pass
            elif "molecular dipole:" in line:
                for k in range(i + 1, min(n_lines, i + 5)):
                    if "full:" in lines[k]:
                        dp = lines[k].split()
                        if len(dp) >= 5:
                            try:
                                dipole_debye = float(dp[-1])
                            except Exception:
                                pass
                        break
            elif "f(+)" in line and "f(-)" in line and "f(0)" in line:
                for a_idx in range(n_total):
                    if i + 1 + a_idx >= n_lines:
                        break
                    fl = lines[i + 1 + a_idx].split()
                    if len(fl) >= 4:
                        try:
                            fukui_plus[a_idx] = float(fl[-3])
                            fukui_minus[a_idx] = float(fl[-2])
                            fukui_rad[a_idx] = float(fl[-1])
                        except Exception:
                            pass
                i += n_total
            elif "covCN" in line and "C6AA" in line:
                for a_idx in range(n_total):
                    if i + 1 + a_idx >= n_lines:
                        break
                    cl = lines[i + 1 + a_idx].split()
                    if len(cl) >= 7:
                        try:
                            cov_cn[a_idx] = float(cl[3])
                            c6_aa[a_idx] = float(cl[5])
                            alpha_pol[a_idx] = float(cl[6])
                        except Exception:
                            pass
                i += n_total
            i += 1

        gap_hl_ev = max(0.05, float(eps_lumo_ev - eps_homo_ev))

    ip_ev = -eps_homo_ev
    ea_ev = -eps_lumo_ev
    mu_chem_ev = 0.5 * (eps_homo_ev + eps_lumo_ev)
    eta_hard_ev = 0.5 * gap_hl_ev
    omega_parr_ev = (mu_chem_ev ** 2) / (2.0 * max(0.05, eta_hard_ev))

    gamma_ij = 1.0 / np.sqrt(alpha_arr[:, None] ** 2 + alpha_arr[None, :] ** 2)
    coulomb_offdiag = erf(gamma_ij * dist_bohr) / dist_bohr
    np.fill_diagonal(coulomb_offdiag, 0.0)
    vn_hartree = -(coulomb_offdiag @ q_water)
    vn_kcal = vn_hartree * HARTREE_TO_KCAL

    q_heavy = q_water[:n_heavy].copy()
    vn_heavy = vn_kcal[:n_heavy].copy()
    cn_heavy = cov_cn[:n_heavy].copy()
    alpha_heavy = alpha_pol[:n_heavy].copy()
    f_plus_heavy = fukui_plus[:n_heavy].copy()
    f_minus_heavy = fukui_minus[:n_heavy].copy()
    f_rad_heavy = fukui_rad[:n_heavy].copy()
    pop_all = z_val_arr - q_water
    pop_heavy = pop_all[:n_heavy].copy()
    vol_heavy = v_vdw_arr[:n_heavy].copy()
    wbo_heavy = wbo_mat[:n_heavy, :n_heavy].copy()

    for h_idx in range(n_heavy, n_total):
        dists_to_heavy = dist_bohr[h_idx, :n_heavy]
        parent_idx = int(np.argmin(dists_to_heavy))
        q_heavy[parent_idx] += q_water[h_idx]
        alpha_heavy[parent_idx] += alpha_pol[h_idx]
        f_plus_heavy[parent_idx] += fukui_plus[h_idx]
        f_minus_heavy[parent_idx] += fukui_minus[h_idx]
        f_rad_heavy[parent_idx] += fukui_rad[h_idx]
        pop_heavy[parent_idx] += pop_all[h_idx]
        vol_heavy[parent_idx] += v_vdw_arr[h_idx]
        wbo_heavy[parent_idx, parent_idx] += float(wbo_mat[parent_idx, h_idx])

    aed_heavy = pop_heavy / np.maximum(1.0, vol_heavy)

    sasa_h = np.maximum(0.0, heavy_sasa_A2[:n_heavy])
    w_solv = (q_heavy ** 2) + 0.02 * (sasa_h / max(1.0, float(np.sum(sasa_h))))
    w_solv_sum = float(np.sum(w_solv))
    if w_solv_sum > 1e-8:
        dg_solv_heavy = dg_solv_total_kcal * (w_solv / w_solv_sum)
    else:
        dg_solv_heavy = np.full(n_heavy, dg_solv_total_kcal / max(1, n_heavy))

    h_deloc_heavy = np.diag(wbo_heavy).copy()
    np.fill_diagonal(wbo_heavy, 0.0)
    dm_heavy = 0.5 * wbo_heavy
    deloc_sum_heavy = np.sum(dm_heavy, axis=1) + 0.5 * h_deloc_heavy
    loc_diag_heavy = np.maximum(0.1, pop_heavy - deloc_sum_heavy)
    ldm_heavy = dm_heavy.copy()
    np.fill_diagonal(ldm_heavy, loc_diag_heavy)

    n_bonds = mol_no_h.GetNumBonds()
    bond_u_idx = np.zeros(n_bonds, dtype=np.int32)
    bond_v_idx = np.zeros(n_bonds, dtype=np.int32)
    bond_wbo_arr = np.zeros(n_bonds, dtype=np.float32)
    bond_len_3d_arr = np.zeros(n_bonds, dtype=np.float32)
    bond_q_diff_arr = np.zeros(n_bonds, dtype=np.float32)
    bond_vn_diff_arr = np.zeros(n_bonds, dtype=np.float32)

    for b_idx, bond in enumerate(mol_no_h.GetBonds()):
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bond_u_idx[b_idx] = u
        bond_v_idx[b_idx] = v
        w_val = float(wbo_mat[u, v])
        if w_val <= 1e-4:
            w_val = float(bond.GetBondTypeAsDouble())
        bond_wbo_arr[b_idx] = w_val
        bond_len_3d_arr[b_idx] = float(dist_A_mat[u, v])
        bond_q_diff_arr[b_idx] = float(abs(q_heavy[u] - q_heavy[v]))
        bond_vn_diff_arr[b_idx] = float(abs(vn_heavy[u] - vn_heavy[v]))

    csi_all = float(np.sum(np.abs(q_water)))
    csi_heavy = float(np.sum(np.abs(q_heavy)))
    total_vol_au = float(np.sum(v_vdw_arr))
    total_aed_au = float(np.sum(pop_all) / max(1.0, total_vol_au))
    total_polarizability_au = float(np.sum(alpha_pol))

    return {
        "xtb_converged": bool(xtb_ok),
        "q_water_all": q_water,
        "q_heavy": q_heavy,
        "alpha_pol_heavy": alpha_heavy,
        "vn_kcal_heavy": vn_heavy,
        "cn_heavy": cn_heavy,
        "fukui_minus_heavy": f_minus_heavy,
        "fukui_plus_heavy": f_plus_heavy,
        "fukui_rad_heavy": f_rad_heavy,
        "aed_heavy": aed_heavy,
        "pop_heavy": pop_heavy,
        "vol_heavy": vol_heavy,
        "dg_solv_heavy": dg_solv_heavy,
        "deloc_sum_heavy": deloc_sum_heavy,
        "loc_diag_heavy": loc_diag_heavy,
        "dm_heavy": dm_heavy,
        "ldm_heavy": ldm_heavy,
        "bond_u_idx": bond_u_idx,
        "bond_v_idx": bond_v_idx,
        "bond_wiberg_order": bond_wbo_arr,
        "bond_length_3d_A": bond_len_3d_arr,
        "bond_q_diff": bond_q_diff_arr,
        "bond_vn_diff_kcal": bond_vn_diff_arr,
        "eps_homo_ev": eps_homo_ev,
        "eps_lumo_ev": eps_lumo_ev,
        "gap_hl_ev": gap_hl_ev,
        "ip_ev": ip_ev,
        "ea_ev": ea_ev,
        "mu_chem_ev": mu_chem_ev,
        "eta_hard_ev": eta_hard_ev,
        "omega_parr_ev": omega_parr_ev,
        "dipole_debye": dipole_debye,
        "dg_solv_total_kcal": dg_solv_total_kcal,
        "dg_elec_kcal": dg_elec_kcal,
        "dg_sasa_kcal": dg_sasa_kcal,
        "dg_hb_kcal": dg_hb_kcal,
        "csi_all": csi_all,
        "csi_heavy": csi_heavy,
        "total_vol_au": total_vol_au,
        "total_aed_au": total_aed_au,
        "total_polarizability_au": total_polarizability_au,
    }


def compute_attachment_locus_descriptors(
    mol_no_h: Chem.Mol,
    reactive_indices: List[int],
    qm: Dict[str, Any],
) -> Dict[str, Any]:
    n_heavy = mol_no_h.GetNumAtoms()
    vn = qm["vn_kcal_heavy"]
    q_h = qm["q_heavy"]
    pop_h = qm["pop_heavy"]
    vol_h = qm["vol_heavy"]
    f_m = qm["fukui_minus_heavy"]
    f_p = qm["fukui_plus_heavy"]
    dm = qm["dm_heavy"]
    ldm = qm["ldm_heavy"]

    valid_anchors = [int(i) for i in reactive_indices if int(i) < n_heavy]
    if not valid_anchors:
        valid_anchors = [0]

    dist_top = Chem.GetDistanceMatrix(mol_no_h)
    min_dist_from_anchor = np.min(dist_top[valid_anchors, :], axis=0)

    mask_d0 = min_dist_from_anchor == 0
    mask_d1 = min_dist_from_anchor == 1
    mask_d2 = min_dist_from_anchor == 2
    mask_d3 = min_dist_from_anchor == 3

    vn_attach = float(np.mean(vn[mask_d0])) if np.any(mask_d0) else float(np.mean(vn))
    vn_ortho = float(np.mean(vn[mask_d1])) if np.any(mask_d1) else vn_attach
    vn_meta = float(np.mean(vn[mask_d2])) if np.any(mask_d2) else vn_ortho
    vn_para = float(np.mean(vn[mask_d3])) if np.any(mask_d3) else vn_meta

    suresh_sigma_r_v = float(vn_para - vn_meta)
    suresh_sigma_i_v = float(vn_ortho - vn_attach)

    q_attach = float(np.mean(q_h[mask_d0])) if np.any(mask_d0) else 0.0
    f_minus_attach = float(np.max(f_m[mask_d0 | mask_d1])) if np.any(mask_d0 | mask_d1) else float(np.max(f_m))
    f_plus_attach = float(np.max(f_p[mask_d0 | mask_d1])) if np.any(mask_d0 | mask_d1) else float(np.max(f_p))

    local_indices = np.where(min_dist_from_anchor <= 2)[0]
    locus_pop = float(np.sum(pop_h[local_indices]))
    locus_vol = float(np.sum(vol_h[local_indices]))
    aed_locus_au = float(locus_pop / max(1.0, locus_vol))
    csi_locus = float(np.sum(np.abs(q_h[local_indices])))

    k_pad = 12
    dm_sub = dm[np.ix_(local_indices, local_indices)]
    ldm_sub = ldm[np.ix_(local_indices, local_indices)]

    dm_eigs = np.sort(np.linalg.eigvalsh(dm_sub))[::-1]
    ldm_eigs = np.sort(np.linalg.eigvalsh(ldm_sub))[::-1]

    dm_spec = np.zeros(k_pad, dtype=np.float32)
    ldm_spec = np.zeros(k_pad, dtype=np.float32)
    n_copy = min(k_pad, len(dm_eigs))
    dm_spec[:n_copy] = dm_eigs[:n_copy]
    ldm_spec[:n_copy] = ldm_eigs[:n_copy]

    return {
        "vn_attach_kcal": vn_attach,
        "vn_ortho_kcal": vn_ortho,
        "vn_meta_kcal": vn_meta,
        "vn_para_kcal": vn_para,
        "suresh_sigma_inductive_kcal": suresh_sigma_i_v,
        "suresh_sigma_resonance_kcal": suresh_sigma_r_v,
        "q_attach": q_attach,
        "fukui_minus_attach": f_minus_attach,
        "fukui_plus_attach": f_plus_attach,
        "osman_arabi_aed_locus_au": aed_locus_au,
        "matta_csi_locus": csi_locus,
        "dm_local_spectrum_12": dm_spec.tolist(),
        "ldm_local_spectrum_12": ldm_spec.tolist(),
    }


def process_quantum_vertex(record: Dict[str, Any]) -> Dict[str, Any]:
    vid = int(record["vertex_id"])
    inchi_key = str(record["standard_inchi_key"])
    smi = str(record["clean_smiles"])
    reactive_indices = list(record.get("reactive_core_atom_indices", []))
    atomic_nums = [int(z) for z in record["all_atomic_numbers"]]
    coords_flat = np.array(record["all_coords_xyz_A"], dtype=np.float64)
    coords_A = coords_flat.reshape((-1, 3))
    heavy_sasa = np.array(record["heavy_atom_sasa_A2"], dtype=np.float64)

    mol_no_h = Chem.MolFromSmiles(smi)
    n_heavy = mol_no_h.GetNumAtoms()
    net_charge = int(Chem.GetFormalCharge(mol_no_h))

    qm = run_native_xtb_on_molecule(
        mol_no_h=mol_no_h,
        atomic_nums=atomic_nums,
        coords_A=coords_A,
        n_heavy=n_heavy,
        heavy_sasa_A2=heavy_sasa,
        net_charge=net_charge,
    )

    loc_ops = compute_attachment_locus_descriptors(mol_no_h, reactive_indices, qm)
    pka_ops = compute_ph74_micro_pka_and_protonation(
        mol_no_h=mol_no_h,
        vn_kcal_heavy=qm["vn_kcal_heavy"],
        deloc_sum_heavy=qm["deloc_sum_heavy"],
        q_heavy=qm["q_heavy"],
    )

    rbf_q = rbf_expand_vector(qm["q_heavy"], nu=-0.6, delta=0.17, n_centers=8)
    rbf_vn = rbf_expand_vector(qm["vn_kcal_heavy"] / 25.0, nu=-1.5, delta=0.43, n_centers=8)
    rbf_fukui = rbf_expand_vector(qm["fukui_minus_heavy"], nu=-0.05, delta=0.04, n_centers=8)
    rbf_24 = np.concatenate([rbf_q, rbf_vn, rbf_fukui]).tolist()

    return {
        "vertex_id": vid,
        "standard_inchi_key": inchi_key,
        "xtb_converged": qm["xtb_converged"],
        "eps_homo_ev": qm["eps_homo_ev"],
        "eps_lumo_ev": qm["eps_lumo_ev"],
        "gap_hl_ev": qm["gap_hl_ev"],
        "ip_ev": qm["ip_ev"],
        "ea_ev": qm["ea_ev"],
        "mu_chem_ev": qm["mu_chem_ev"],
        "eta_hard_ev": qm["eta_hard_ev"],
        "omega_parr_ev": qm["omega_parr_ev"],
        "dipole_debye": qm["dipole_debye"],
        "dg_solv_total_kcal": qm["dg_solv_total_kcal"],
        "dg_born_kcal": qm["dg_elec_kcal"],
        "dg_sasa_kcal": qm["dg_sasa_kcal"],
        "dg_hb_kcal": qm["dg_hb_kcal"],
        "matta_csi_all": qm["csi_all"],
        "matta_csi_heavy": qm["csi_heavy"],
        "matta_csi_locus": loc_ops["matta_csi_locus"],
        "total_vdw_vol_au": qm["total_vol_au"],
        "total_polarizability_au": qm["total_polarizability_au"],
        "osman_arabi_aed_au": qm["total_aed_au"],
        "osman_arabi_aed_locus_au": loc_ops["osman_arabi_aed_locus_au"],
        "vn_attach_kcal": loc_ops["vn_attach_kcal"],
        "suresh_sigma_inductive_kcal": loc_ops["suresh_sigma_inductive_kcal"],
        "suresh_sigma_resonance_kcal": loc_ops["suresh_sigma_resonance_kcal"],
        "q_attach": loc_ops["q_attach"],
        "fukui_minus_attach": loc_ops["fukui_minus_attach"],
        "fukui_plus_attach": loc_ops["fukui_plus_attach"],
        "most_acidic_pka": pka_ops["most_acidic_pka"],
        "most_basic_pka": pka_ops["most_basic_pka"],
        "net_charge_ph74": pka_ops["net_charge_ph74"],
        "total_abs_ion_ph74": pka_ops["total_abs_ion_ph74"],
        "protonation_shift_ph74": pka_ops["protonation_shift_ph74"],
        "is_zwitterion_ph74": pka_ops["is_zwitterion_ph74"],
        "dm_local_spectrum_12": loc_ops["dm_local_spectrum_12"],
        "ldm_local_spectrum_12": loc_ops["ldm_local_spectrum_12"],
        "li_green_rbf_24": rbf_24,
        "atom_q_heavy": qm["q_heavy"].astype(np.float32).tolist(),
        "atom_dq_pol_heavy": qm["alpha_pol_heavy"].astype(np.float32).tolist(),
        "atom_vn_kcal_heavy": qm["vn_kcal_heavy"].astype(np.float32).tolist(),
        "atom_cn_heavy": qm["cn_heavy"].astype(np.float32).tolist(),
        "atom_fukui_minus_heavy": qm["fukui_minus_heavy"].astype(np.float32).tolist(),
        "atom_fukui_plus_heavy": qm["fukui_plus_heavy"].astype(np.float32).tolist(),
        "atom_fukui_rad_heavy": qm["fukui_rad_heavy"].astype(np.float32).tolist(),
        "atom_aed_heavy": qm["aed_heavy"].astype(np.float32).tolist(),
        "atom_pop_heavy": qm["pop_heavy"].astype(np.float32).tolist(),
        "atom_vol_heavy": qm["vol_heavy"].astype(np.float32).tolist(),
        "atom_dg_solv_heavy": qm["dg_solv_heavy"].astype(np.float32).tolist(),
        "atom_deloc_sum_heavy": qm["deloc_sum_heavy"].astype(np.float32).tolist(),
        "atom_loc_diag_heavy": qm["loc_diag_heavy"].astype(np.float32).tolist(),
        "atom_ion_charge_ph74": pka_ops["atom_ion_charge_ph74"],
        "bond_u_idx": qm["bond_u_idx"].tolist(),
        "bond_v_idx": qm["bond_v_idx"].tolist(),
        "bond_wiberg_order": qm["bond_wiberg_order"].tolist(),
        "bond_length_3d_A": qm["bond_length_3d_A"].tolist(),
        "bond_q_diff": qm["bond_q_diff"].tolist(),
        "bond_vn_diff_kcal": qm["bond_vn_diff_kcal"].tolist(),
    }


def export_memory_mapped_pytorch_tensors(
    df_conf: pd.DataFrame,
    df_stalks: pd.DataFrame,
) -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df_conf = df_conf.sort_values("vertex_id").reset_index(drop=True)
    df_stalks = df_stalks.sort_values("vertex_id").reset_index(drop=True)

    conf_global_cols = [
        "boltz_entropy_s_conf",
        "boltz_preorg_p0",
        "boltz_strain_spread_kcal",
        "num_intra_hbonds",
        "max_nitrogen_pyramidality_deg",
        "mean_nitrogen_pyramidality_deg",
        "cut_sin_tau_boltz",
        "cut_cos_tau_boltz",
        "cut_r_torsion",
        "exit_vector_dist_A",
        "exit_vector_angle_deg",
        "total_sasa_A2",
        "npr1",
        "npr2",
        "asphericity",
        "radius_of_gyration_A",
    ]
    x_conf_global = torch.tensor(df_conf[conf_global_cols].to_numpy(dtype=np.float32), dtype=torch.float32)

    node_counts = [len(x) for x in df_conf["heavy_atom_sasa_A2"]]
    node_ptr = torch.zeros(len(node_counts) + 1, dtype=torch.int64)
    node_ptr[1:] = torch.cumsum(torch.tensor(node_counts, dtype=torch.int64), dim=0)

    flat_pyr = torch.tensor(np.concatenate(df_conf["heavy_atom_pyramidality_deg"].values).astype(np.float32))
    flat_sasa = torch.tensor(np.concatenate(df_conf["heavy_atom_sasa_A2"].values).astype(np.float32))
    flat_xyz = torch.tensor(
        np.concatenate(df_conf["heavy_coords_xyz_A"].values).astype(np.float32).reshape((-1, 3))
    )

    torch.save(
        {
            "vertex_id": torch.tensor(df_conf["vertex_id"].to_numpy(dtype=np.int64)),
            "node_ptr": node_ptr,
            "global_geom_16": x_conf_global,
            "global_geom_names": conf_global_cols,
            "atom_pyramidality_deg": flat_pyr,
            "atom_sasa_A2": flat_sasa,
            "heavy_coords_xyz_A": flat_xyz,
        },
        CONFORMER_PT,
    )

    qm_global_cols = [
        "eps_homo_ev",
        "eps_lumo_ev",
        "gap_hl_ev",
        "ip_ev",
        "ea_ev",
        "mu_chem_ev",
        "eta_hard_ev",
        "omega_parr_ev",
        "dipole_debye",
        "dg_solv_total_kcal",
        "dg_born_kcal",
        "matta_csi_all",
        "matta_csi_heavy",
        "matta_csi_locus",
        "total_vdw_vol_au",
        "osman_arabi_aed_au",
        "osman_arabi_aed_locus_au",
        "vn_attach_kcal",
        "suresh_sigma_inductive_kcal",
        "suresh_sigma_resonance_kcal",
        "q_attach",
        "fukui_minus_attach",
        "fukui_plus_attach",
        "most_acidic_pka",
        "most_basic_pka",
        "net_charge_ph74",
        "total_abs_ion_ph74",
        "protonation_shift_ph74",
        "is_zwitterion_ph74",
        "boltz_entropy_s_conf",
        "boltz_preorg_p0",
        "num_intra_hbonds",
        "max_nitrogen_pyramidality_deg",
        "cut_r_torsion",
        "exit_vector_dist_A",
        "exit_vector_angle_deg",
        "total_sasa_A2",
    ]
    x_qm_global = torch.tensor(df_stalks[qm_global_cols].to_numpy(dtype=np.float32), dtype=torch.float32)
    dm_spec_12 = torch.tensor(np.vstack(df_stalks["dm_local_spectrum_12"].values).astype(np.float32))
    ldm_spec_12 = torch.tensor(np.vstack(df_stalks["ldm_local_spectrum_12"].values).astype(np.float32))
    rbf_24 = torch.tensor(np.vstack(df_stalks["li_green_rbf_24"].values).astype(np.float32))

    atom_cols = [
        "atom_q_heavy",
        "atom_dq_pol_heavy",
        "atom_vn_kcal_heavy",
        "atom_cn_heavy",
        "atom_fukui_minus_heavy",
        "atom_fukui_plus_heavy",
        "atom_fukui_rad_heavy",
        "atom_aed_heavy",
        "atom_dg_solv_heavy",
        "atom_deloc_sum_heavy",
        "atom_loc_diag_heavy",
        "atom_ion_charge_ph74",
    ]
    atom_arrays = [np.concatenate(df_stalks[c].values).astype(np.float32) for c in atom_cols]
    x_atom_qm_12 = torch.tensor(np.column_stack(atom_arrays), dtype=torch.float32)

    bond_counts = [len(b) for b in df_stalks["bond_wiberg_order"]]
    bond_ptr = torch.zeros(len(bond_counts) + 1, dtype=torch.int64)
    bond_ptr[1:] = torch.cumsum(torch.tensor(bond_counts, dtype=torch.int64), dim=0)

    bond_u = torch.tensor(np.concatenate(df_stalks["bond_u_idx"].values).astype(np.int32))
    bond_v = torch.tensor(np.concatenate(df_stalks["bond_v_idx"].values).astype(np.int32))
    bond_feat_cols = ["bond_wiberg_order", "bond_length_3d_A", "bond_q_diff", "bond_vn_diff_kcal"]
    bond_arrays = [np.concatenate(df_stalks[c].values).astype(np.float32) for c in bond_feat_cols]
    x_bond_qm_4 = torch.tensor(np.column_stack(bond_arrays), dtype=torch.float32)

    torch.save(
        {
            "vertex_id": torch.tensor(df_stalks["vertex_id"].to_numpy(dtype=np.int64)),
            "node_ptr": node_ptr,
            "bond_ptr": bond_ptr,
            "global_stalk_37": x_qm_global,
            "global_stalk_names": qm_global_cols,
            "dm_local_spectrum_12": dm_spec_12,
            "ldm_local_spectrum_12": ldm_spec_12,
            "li_green_rbf_24": rbf_24,
            "x_atom_qm_12": x_atom_qm_12,
            "atom_qm_names": atom_cols,
            "bond_u_idx": bond_u,
            "bond_v_idx": bond_v,
            "x_bond_qm_4": x_bond_qm_4,
            "bond_qm_names": bond_feat_cols,
        },
        QUANTUM_PT,
    )
    print(f"[+] Exported CSR-packed PyTorch tensors -> {CONFORMER_PT.name} & {QUANTUM_PT.name}")


def main() -> None:
    if not VERTICES_PARQUET.exists() or not CONFORMER_PARQUET.exists():
        print("[!] Required input Parquet files not found. Please run the previous curation steps first.")
        sys.exit(1)

    xtb_bin = shutil.which("xtb")
    if not xtb_bin:
        print("[!] Native xtb.exe not found on PATH.")
        sys.exit(1)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    print("Native Fortran GFN2-xTB + ALPB Water + VFukui Edition")
    print(f"[*] Using native Fortran binary: {xtb_bin}")

    df_vert = pd.read_parquet(
        VERTICES_PARQUET,
        columns=["vertex_id", "standard_inchi_key", "clean_smiles", "reactive_core_atom_indices"],
    )
    df_conf = pd.read_parquet(CONFORMER_PARQUET)

    df_merged = pd.merge(
        df_vert,
        df_conf[
            [
                "vertex_id",
                "boltz_entropy_s_conf",
                "boltz_preorg_p0",
                "num_intra_hbonds",
                "max_nitrogen_pyramidality_deg",
                "cut_sin_tau_boltz",
                "cut_cos_tau_boltz",
                "cut_r_torsion",
                "exit_vector_dist_A",
                "exit_vector_angle_deg",
                "total_sasa_A2",
                "heavy_atom_sasa_A2",
                "all_atomic_numbers",
                "all_coords_xyz_A",
            ]
        ],
        on="vertex_id",
        how="inner",
    )

    total_mols = len(df_merged)
    completed_results: List[Dict[str, Any]] = []
    done_vids = set()

    for ckpt_file in sorted(CHECKPOINT_DIR.glob("chunk_*.parquet")):
        df_ckpt = pd.read_parquet(ckpt_file)
        for rec in df_ckpt.to_dict(orient="records"):
            completed_results.append(rec)
            done_vids.add(int(rec["vertex_id"]))

    if done_vids:
        print(f"[*] Resuming from checkpoint: {len(done_vids):,} / {total_mols:,} 0-cells already computed.")

    remaining_df = df_merged[~df_merged["vertex_id"].isin(done_vids)]
    records = remaining_df.to_dict(orient="records")

    num_workers = max(1, (os.cpu_count() or 4) - 1)
    save_every = 200

    if records:
        print(f"[*] Streaming native GFN2-xTB + ALPB + VFukui across {num_workers} CPU workers (checkpointing every {save_every} mols)...")
        with mp.Pool(processes=num_workers, initializer=_init_worker, initargs=(xtb_bin,), maxtasksperchild=500) as pool:
            batch_out: List[Dict[str, Any]] = []
            ckpt_idx = len(list(CHECKPOINT_DIR.glob("chunk_*.parquet")))

            for res in tqdm(
                pool.imap_unordered(process_quantum_vertex, records, chunksize=4),
                total=len(records),
                desc="  Native GFN2-xTB + ALPB + VFukui",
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
    df_qm = pd.DataFrame(completed_results)

    df_stalks = pd.merge(
        df_qm,
        df_conf[
            [
                "vertex_id",
                "boltz_entropy_s_conf",
                "boltz_preorg_p0",
                "num_intra_hbonds",
                "max_nitrogen_pyramidality_deg",
                "cut_sin_tau_boltz",
                "cut_cos_tau_boltz",
                "cut_r_torsion",
                "exit_vector_dist_A",
                "exit_vector_angle_deg",
                "total_sasa_A2",
            ]
        ],
        on="vertex_id",
        how="left",
    )
    df_stalks.to_parquet(OUTPUT_QM_PARQUET, index=False, compression="zstd")
    print(f"[+] Saved unified 0-cell Vertex Stalk table -> {OUTPUT_QM_PARQUET.name}")

    export_memory_mapped_pytorch_tensors(df_conf, df_stalks)

    print("[*] Enriching 101,675 1-cell edges and 3,860 2-cell plaquettes with exact GFN2-xTB shifts...")
    df_edges = pd.read_parquet(EDGES_PARQUET)

    vid_to_solv = dict(zip(df_stalks["vertex_id"], df_stalks["dg_solv_total_kcal"]))
    vid_to_csi_loc = dict(zip(df_stalks["vertex_id"], df_stalks["matta_csi_locus"]))
    vid_to_aed_loc = dict(zip(df_stalks["vertex_id"], df_stalks["osman_arabi_aed_locus_au"]))
    vid_to_vn = dict(zip(df_stalks["vertex_id"], df_stalks["vn_attach_kcal"]))
    vid_to_sig_r = dict(zip(df_stalks["vertex_id"], df_stalks["suresh_sigma_resonance_kcal"]))
    vid_to_gap = dict(zip(df_stalks["vertex_id"], df_stalks["gap_hl_ev"]))
    vid_to_chi_n = dict(zip(df_stalks["vertex_id"], df_stalks["max_nitrogen_pyramidality_deg"]))
    vid_to_sconf = dict(zip(df_stalks["vertex_id"], df_stalks["boltz_entropy_s_conf"]))
    vid_to_q74 = dict(zip(df_stalks["vertex_id"], df_stalks["net_charge_ph74"]))
    vid_to_dm = {
        int(r["vertex_id"]): np.array(r["dm_local_spectrum_12"], dtype=np.float32)
        for r in completed_results
    }

    u_vid = df_edges["u_vertex_id"]
    v_vid = df_edges["v_vertex_id"]

    df_edges["delta_dg_solv_kcal"] = (v_vid.map(vid_to_solv) - u_vid.map(vid_to_solv)).astype(np.float32)
    df_edges["delta_matta_csi"] = (v_vid.map(vid_to_csi_loc) - u_vid.map(vid_to_csi_loc)).astype(np.float32)
    u_aed = u_vid.map(vid_to_aed_loc)
    v_aed = v_vid.map(vid_to_aed_loc)
    df_edges["rel_pct_aed_diff"] = (100.0 * (v_aed - u_aed).abs() / u_aed.clip(lower=1e-4)).astype(np.float32)
    df_edges["delta_vn_attach_kcal"] = (v_vid.map(vid_to_vn) - u_vid.map(vid_to_vn)).astype(np.float32)
    df_edges["delta_suresh_sigma_r_kcal"] = (v_vid.map(vid_to_sig_r) - u_vid.map(vid_to_sig_r)).astype(np.float32)
    df_edges["delta_chi_n_deg"] = (v_vid.map(vid_to_chi_n) - u_vid.map(vid_to_chi_n)).astype(np.float32)
    df_edges["delta_s_conf"] = (v_vid.map(vid_to_sconf) - u_vid.map(vid_to_sconf)).astype(np.float32)
    df_edges["delta_gap_hl_ev"] = (v_vid.map(vid_to_gap) - u_vid.map(vid_to_gap)).astype(np.float32)
    df_edges["delta_net_charge_ph74"] = (v_vid.map(vid_to_q74) - u_vid.map(vid_to_q74)).astype(np.float32)

    dm_u = np.vstack([vid_to_dm[int(i)] for i in u_vid])
    dm_v = np.vstack([vid_to_dm[int(i)] for i in v_vid])
    df_edges["matta_d_deloc"] = np.linalg.norm(dm_v - dm_u, axis=1).astype(np.float32)

    df_edges.to_parquet(EDGES_PARQUET, index=False, compression="zstd")

    df_cycles = pd.read_parquet(CYCLES_PARQUET)
    m00 = df_cycles["m00_vertex_id"]
    m10 = df_cycles["m10_vertex_id"]
    m01 = df_cycles["m01_vertex_id"]
    m11 = df_cycles["m11_vertex_id"]

    df_cycles["dd_dg_solv_kcal"] = (
        (m11.map(vid_to_solv) - m10.map(vid_to_solv)) - (m01.map(vid_to_solv) - m00.map(vid_to_solv))
    ).astype(np.float32)
    df_cycles["dd_vn_attach_kcal"] = (
        (m11.map(vid_to_vn) - m10.map(vid_to_vn)) - (m01.map(vid_to_vn) - m00.map(vid_to_vn))
    ).astype(np.float32)
    df_cycles["dd_s_conf"] = (
        (m11.map(vid_to_sconf) - m10.map(vid_to_sconf)) - (m01.map(vid_to_sconf) - m00.map(vid_to_sconf))
    ).astype(np.float32)
    df_cycles["dd_chi_n_deg"] = (
        (m11.map(vid_to_chi_n) - m10.map(vid_to_chi_n)) - (m01.map(vid_to_chi_n) - m00.map(vid_to_chi_n))
    ).astype(np.float32)
    df_cycles["dd_net_charge_ph74"] = (
        (m11.map(vid_to_q74) - m10.map(vid_to_q74)) - (m01.map(vid_to_q74) - m00.map(vid_to_q74))
    ).astype(np.float32)

    df_cycles.to_parquet(CYCLES_PARQUET, index=False, compression="zstd")

    con = duckdb.connect()
    q_str = str(OUTPUT_QM_PARQUET).replace("\\", "/")
    e_str = str(EDGES_PARQUET).replace("\\", "/")

    print("\nAudit Summary: Native GFN2-xTB + ALPB + VFukui (0-Cell Vertex Stalks)")
    stalk_audit = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_0cells,
            SUM(CASE WHEN xtb_converged THEN 1 ELSE 0 END) AS xtb_converged_mols,
            ROUND(AVG(gap_hl_ev), 3) AS mean_gfn2_gap_ev,
            ROUND(AVG(dipole_debye), 2) AS mean_gfn2_dipole_D,
            ROUND(AVG(dg_solv_total_kcal), 2) AS mean_alpb_gsolv_kcal,
            ROUND(AVG(dg_hb_kcal), 2) AS mean_alpb_ghb_kcal,
            ROUND(AVG(matta_csi_locus), 2) AS mean_csi_locus,
            ROUND(AVG(osman_arabi_aed_locus_au), 4) AS mean_aed_locus_au
        FROM read_parquet('{q_str}');
        """
    ).df()
    print(stalk_audit.to_string(index=False))

    print("\nAudit: 1-Cell Edge Perturbations (Cliffs vs. Smooth SAR)")
    edge_audit = con.execute(
        f"""
        SELECT
            CASE WHEN abs_delta_pchembl >= 1.0 THEN 'Activity Cliff (>=10x)' ELSE 'Smooth SAR (<10x)' END AS regime,
            COUNT(*) AS n_edges,
            ROUND(AVG(ABS(delta_dg_solv_kcal)), 3) AS mean_abs_ddg_solv_kcal,
            ROUND(AVG(matta_d_deloc), 4) AS mean_matta_d_deloc,
            ROUND(AVG(rel_pct_aed_diff), 2) AS mean_locus_aed_pct_diff,
            ROUND(AVG(ABS(delta_vn_attach_kcal)), 3) AS mean_abs_dvn_kcal,
            ROUND(AVG(ABS(delta_net_charge_ph74)), 3) AS mean_abs_dq_ph74,
            ROUND(AVG(ABS(delta_chi_n_deg)), 3) AS mean_abs_dchi_n_deg
        FROM read_parquet('{e_str}')
        GROUP BY 1
        ORDER BY 1;
        """
    ).df()
    print(edge_audit.to_string(index=False))


if __name__ == "__main__":
    mp.freeze_support()
    main()