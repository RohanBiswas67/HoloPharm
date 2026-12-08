import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_clean.parquet"
VERTICES_PARQUET = PROJECT_ROOT / "data" / "curated" / "active_0cells_molecules.parquet"
OUT_KINETICS_PARQUET = PROJECT_ROOT / "data" / "curated" / "cyp_kinetics_params.parquet"
OUT_ANCHORS_PARQUET = PROJECT_ROOT / "data" / "curated" / "cyp_clinical_anchors.parquet"

CYP_TARGET_MAP = {
    "CHEMBL340": "CYP3A4",
    "CHEMBL289": "CYP2D6",
    "CHEMBL3397": "CYP2C9",
    "CHEMBL3622": "CYP2C19",
    "CHEMBL3356": "CYP1A2",
}

# 41 metabolic soft-spot & blocker SMARTS from CypGEM SI Table S4 (Zhang et al., 2026)
CYPGEM_SMARTS_41: List[Tuple[str, str]] = [
    ("tertiary_amine_aliph", "[NX3;H0;!$(NC=O);!$(Nc)]"),
    ("aniline_primary", "[NX3;H2]c"),
    ("piperazine_ring", "[N;R1]1CC[N;R1]CC1"),
    ("morpholine_ring", "[N;R1]1CCOCC1"),
    ("benzylic_carbon", "[CH2,CH3]a"),
    ("allylic_carbon", "[CH2,CH3]C=C"),
    ("alpha_c_carbonyl", "[CH2,CH3]C(=O)"),
    ("alpha_c_heteroatom", "[CH2,CH3][O,N,S]"),
    ("thioether", "[#16X2]([#6])[#6]"),
    ("methoxy", "[OX2][CH3]"),
    ("phenol", "[OX2H]c"),
    ("primary_alcohol", "[CH2][OX2H]"),
    ("indole", "c1nccc2ccccc12"),
    ("furan", "o1cccc1"),
    ("thiophene", "s1cccc1"),
    ("phenyl", "c1ccccc1"),
    ("methyl", "[CH3]"),
    ("ethyl", "[CH2][CH3]"),
    ("isopropyl", "[CH](C)C"),
    ("cyclohexyl", "C1CCCCC1"),
    ("cyclopropyl", "C1CC1"),
    ("ether", "[OD2]([#6])[#6]"),
    ("secondary_amine", "[NX3;H1;!$(NC=O)]"),
    ("trifluoromethyl", "C(F)(F)F"),
    ("difluoromethyl", "C(F)(F)[H]"),
    ("nitrile", "N#C"),
    ("nitro", "[N+](=O)[O-]"),
    ("sulfonyl", "[S](=O)(=O)"),
    ("sulfonamide", "S(=O)(=O)[N]"),
    ("fluorine", "[F]"),
    ("chlorine", "[Cl]"),
    ("bromine", "[Br]"),
    ("pyridine", "c1ncccc1"),
    ("pyrimidine", "c1ncncc1"),
    ("pyrazine", "c1cnccn1"),
    ("triazole", "c1n[nH]cn1"),
    ("amide", "[NX3][CX3](=[OX1])"),
    ("carboxylic_acid", "C(=O)[OH]"),
    ("ester", "C(=O)O[C;!$(C=O)]"),
    ("tert_butyl", "C(C)(C)C"),
    ("gem_dimethyl", "C(C)(C)"),
]

# Woo et al. (Pharmaceuticals, 2026) key CYP3A4 inhibitory / protective ring motifs
WOO_RING_SMARTS: Dict[str, str] = {
    "woo_benzodioxole": "c1ccc2c(c1)OCO2",
    "woo_imidazole": "c1cnc[nH]1",
    "woo_piperidine": "C1CCNCC1",
}


def build_clinical_anchors_df() -> pd.DataFrame:
    records = [
        {
            "drug_name": "Ritonavir",
            "smiles": "CC(C)c1nc(CN(C)C(=O)N[C@@H](C(C)C)C(=O)N[C@@H](Cc2ccccc2)C[C@H](O)[C@H](Cc2ccccc2)NC(=O)OCc2cncs2)cs1",
            "CYP3A4_Ki_uM": 0.030, "CYP3A4_Km_uM": 0.068, "CYP3A4_Vmax": 2.93,
            "CYP3A4_KI_half_uM": 0.031, "CYP3A4_kinact_min": 0.242, "CYP3A4_Emax": 68.5, "CYP3A4_EC50_uM": 1.0,
            "CYP2D6_Ki_uM": 2.50, "CYP2D6_Km_uM": 1.00, "CYP2D6_Vmax": 0.215,
            "Pgp_Ki_uM": 0.20, "Pgp_Km_uM": 0.00643, "fu_plasma": 0.005,
            "source": "Ngo_2025_Table1",
        },
        {
            "drug_name": "Nirmatrelvir",
            "smiles": "CC1(C)[C@@H]2[C@H]1[C@H](N(C2)C(=O)[C@@H](NC(=O)C(F)(F)F)C(C)(C)C)C(=O)N[C@@H](C[C@@H]3CCNC3=O)C#N",
            "CYP3A4_Ki_uM": 15.0, "CYP3A4_Km_uM": 12.0, "CYP3A4_Vmax": 4.50,
            "CYP3A4_KI_half_uM": 25.0, "CYP3A4_kinact_min": 0.015, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": 20.0, "Pgp_Km_uM": 15.0, "fu_plasma": 0.310,
            "source": "Gerhart_2024_Cox_2023",
        },
        {
            "drug_name": "Midazolam",
            "smiles": "Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": 3.50, "CYP3A4_Vmax": 12.5,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": np.nan, "fu_plasma": 0.032,
            "source": "Rohr_2024_Ngo_2025",
        },
        {
            "drug_name": "Rivaroxaban",
            "smiles": "O=C(NC[C@H]1CN(c2ccc(N3CCOCC3=O)cc2)C(=O)O1)c1ccc(Cl)s1",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": 18.0, "CYP3A4_Vmax": 2.1,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": 10.0, "fu_plasma": 0.065,
            "source": "Rohr_2024_Ngo_2025",
        },
        {
            "drug_name": "Apixaban",
            "smiles": "COc1ccc(-n2nc(C(N)=O)c3c2C(=O)N(c2ccc(N4CCCCC4=O)cc2)CC3)cc1",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": 25.0, "CYP3A4_Vmax": 1.4,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": 15.0, "fu_plasma": 0.13,
            "source": "Rohr_2024",
        },
        {
            "drug_name": "Edoxaban",
            "smiles": "CN(C)C(=O)C(=O)N[C@@H]1CC[C@H](C(=O)Nc2ccc(Cl)cn2)[C@@H](NC(=O)c2nc3c(s2)CN(C)CC3)C1",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": 60.0, "CYP3A4_Vmax": 0.4,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": 5.0, "fu_plasma": 0.45,
            "source": "Rohr_2024",
        },
        {
            "drug_name": "Itraconazole",
            "smiles": "CCC(C)n1ncn(-c2ccc(N3CCN(c4ccc(OC[C@H]5CO[C@](Cn6cncn6)(c6ccc(Cl)cc6Cl)O5)cc4)CC3)cc2)c1=O",
            "CYP3A4_Ki_uM": 0.006, "CYP3A4_Km_uM": 0.05, "CYP3A4_Vmax": 0.3,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": 0.50, "Pgp_Km_uM": np.nan, "fu_plasma": 0.002,
            "source": "Cox_2023",
        },
        {
            "drug_name": "Carbamazepine",
            "smiles": "NC(=O)N1c2ccccc2C=Cc2ccccc21",
            "CYP3A4_Ki_uM": 50.0, "CYP3A4_Km_uM": 100.0, "CYP3A4_Vmax": 2.0,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 12.0, "CYP3A4_EC50_uM": 20.0,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": np.nan, "fu_plasma": 0.24,
            "source": "Cox_2023",
        },
        {
            "drug_name": "Clarithromycin",
            "smiles": "CC[C@H]1OC(=O)[C@H](C)[C@@H](O[C@H]2C[C@@](C)(OC)[C@@H](O)[C@H](C)O2)[C@H](C)[C@@H](O[C@@H]2O[C@H](C)C[C@H](N(C)C)[C@H]2O)[C@](C)(OC)C[C@@H](C)C(=O)[C@H](C)[C@@H](O)[C@]1(C)O",
            "CYP3A4_Ki_uM": 5.0, "CYP3A4_Km_uM": 20.0, "CYP3A4_Vmax": 1.8,
            "CYP3A4_KI_half_uM": 5.5, "CYP3A4_kinact_min": 0.072, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": 4.0, "Pgp_Km_uM": np.nan, "fu_plasma": 0.30,
            "source": "Ngo_2025",
        },
        {
            "drug_name": "Fluconazole",
            "smiles": "OC(Cn1cncn1)(Cn1cncn1)c1ccc(F)cc1F",
            "CYP3A4_Ki_uM": 10.0, "CYP3A4_Km_uM": np.nan, "CYP3A4_Vmax": np.nan,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2C9_Ki_uM": 7.0, "CYP2C19_Ki_uM": 2.0,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": np.nan, "fu_plasma": 0.89,
            "source": "Ngo_2025",
        },
        {
            "drug_name": "Omeprazole",
            "smiles": "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": 45.0, "CYP3A4_Vmax": 3.0,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2C19_Km_uM": 3.0, "CYP2C19_Ki_uM": 2.0,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": np.nan, "fu_plasma": 0.05,
            "source": "Rohr_2024",
        },
        {
            "drug_name": "Yohimbine",
            "smiles": "COC(=O)[C@H]1[C@@H](O)CC[C@H]2CN3CCc4c([nH]c5ccccc45)[C@H]3C[C@H]21",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": np.nan, "CYP3A4_Vmax": np.nan,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": 0.5, "CYP2D6_Km_uM": 1.2, "CYP2D6_Vmax": 5.0,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": np.nan, "fu_plasma": 0.18,
            "source": "Rohr_2024",
        },
        {
            "drug_name": "Sildenafil",
            "smiles": "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": 5.0, "CYP3A4_Vmax": 6.0,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": np.nan, "fu_plasma": 0.04,
            "source": "Ngo_2025",
        },
        {
            "drug_name": "Alprazolam",
            "smiles": "Cc1nnc2n1-c1ccc(Cl)cc1C(c1ccccc1)=NC2",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": 40.0, "CYP3A4_Vmax": 1.5,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": np.nan, "fu_plasma": 0.29,
            "source": "Ngo_2025",
        },
        {
            "drug_name": "Digoxin",
            "smiles": "C[C@H]1O[C@@H](O[C@H]2[C@@H](O)C[C@H](O[C@H]3[C@@H](O)C[C@H](O[C@H]4CC[C@@]5(C)[C@H](CC[C@@H]6[C@@H]5C[C@@H](O)[C@]5(C)[C@H](C7=CC(=O)OC7)CC[C@]65O)C4)O[C@@H]3C)O[C@@H]2C)C[C@H](O)[C@@H]1O",
            "CYP3A4_Ki_uM": np.nan, "CYP3A4_Km_uM": np.nan, "CYP3A4_Vmax": np.nan,
            "CYP3A4_KI_half_uM": np.nan, "CYP3A4_kinact_min": 0.0, "CYP3A4_Emax": 0.0, "CYP3A4_EC50_uM": np.nan,
            "CYP2D6_Ki_uM": np.nan, "CYP2D6_Km_uM": np.nan, "CYP2D6_Vmax": np.nan,
            "Pgp_Ki_uM": np.nan, "Pgp_Km_uM": 1.5, "fu_plasma": 0.75,
            "source": "Ngo_2025",
        },
    ]
    df = pd.DataFrame(records)
    
    canon = []
    for smi in df["smiles"]:
        m = Chem.MolFromSmiles(smi)
        canon.append(Chem.MolToSmiles(m, canonical=True) if m is not None else smi)
    df["clean_smiles"] = canon
    return df


def compute_cyp_molecular_descriptors(smiles_list: List[str]) -> pd.DataFrame:
    compiled_41 = [(name, Chem.MolFromSmarts(sma)) for name, sma in CYPGEM_SMARTS_41]
    compiled_woo = [(name, Chem.MolFromSmarts(sma)) for name, sma in WOO_RING_SMARTS.items()]

    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            row = {
                "physchem_mr": 0.0, "physchem_mw": 0.0, "physchem_slogp": 0.0,
                "physchem_arom_rings": 0.0, "physchem_tpsa": 0.0, "physchem_qed": 0.0,
            }
            for name, _ in compiled_woo:
                row[name] = 0
            for name, _ in compiled_41:
                row[f"smarts_{name}"] = 0
            rows.append(row)
            continue

        row = {
            "physchem_mr": float(Crippen.MolMR(mol)),
            "physchem_mw": float(Descriptors.MolWt(mol)),
            "physchem_slogp": float(Crippen.MolLogP(mol)),
            "physchem_arom_rings": float(rdMolDescriptors.CalcNumAromaticRings(mol)),
            "physchem_tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "physchem_qed": float(QED.qed(mol)),
        }
        for name, pat in compiled_woo:
            row[name] = int(len(mol.GetSubstructMatches(pat))) if pat is not None else 0
        for name, pat in compiled_41:
            row[f"smarts_{name}"] = int(len(mol.GetSubstructMatches(pat))) if pat is not None else 0
        rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    if not CLEAN_PARQUET.exists() or not VERTICES_PARQUET.exists():
        print("[!] Missing Epic 1 curated parquet files.")
        sys.exit(1)

    print("Quantitative CYP450 & Transporter Kinetics Curation: \n")
    df_clean = pd.read_parquet(CLEAN_PARQUET)
    df_verts = pd.read_parquet(
        VERTICES_PARQUET,
        columns=["vertex_id", "clean_smiles", "umap_fold_id", "scaffold_fold_id"],
    )

    smi_col = "clean_smiles" if "clean_smiles" in df_clean.columns else "canonical_smiles"
    p_col = "pchembl_value" if "pchembl_value" in df_clean.columns else "y_value"

    df_cyp = df_clean[df_clean["target_chembl_id"].isin(CYP_TARGET_MAP.keys())].copy()
    df_cyp["isoform"] = df_cyp["target_chembl_id"].map(CYP_TARGET_MAP)

    # Standard CYP probe assay approximation ([S] ≈ Km -> Ki ≈ IC50 / 2, Kalliokoski et al. 2013)
    log10_2 = math.log10(2.0)
    is_ic50 = df_cyp["standard_type"].astype(str).str.upper() == "IC50"
    df_cyp["pKi_harmonized"] = df_cyp[p_col].astype(np.float32) + np.where(is_ic50, log10_2, 0.0)
    df_cyp["Ki_uM_harmonized"] = np.power(10.0, 6.0 - df_cyp["pKi_harmonized"])

    print(f"[*] Extracted {len(df_cyp):,} curated ChEMBL CYP450 records across 5 isoforms.")

    piv_pki = (
        df_cyp.pivot_table(
            index=smi_col,
            columns="isoform",
            values="pKi_harmonized",
            aggfunc="median",
        )
        .reset_index()
        .rename(columns={smi_col: "clean_smiles"})
    )
    for iso in ["CYP3A4", "CYP2D6", "CYP2C9", "CYP2C19", "CYP1A2"]:
        if iso in piv_pki.columns:
            piv_pki = piv_pki.rename(columns={iso: f"{iso}_pKi"})
        else:
            piv_pki[f"{iso}_pKi"] = np.nan

    df_kin = piv_pki.merge(df_verts, on="clean_smiles", how="left")
    df_kin["vertex_id"] = df_kin["vertex_id"].fillna(-1).astype(np.int64)
    df_kin["umap_fold_id"] = df_kin["umap_fold_id"].fillna(-1).astype(np.int64)
    df_kin["scaffold_fold_id"] = df_kin["scaffold_fold_id"].fillna(-1).astype(np.int64)

    print(f"[*] Computing Woo (2026) + CypGEM 41-SMARTS features for {len(df_kin):,} unique CYP molecules...")
    df_desc = compute_cyp_molecular_descriptors(df_kin["clean_smiles"].tolist())
    df_kin = pd.concat([df_kin.reset_index(drop=True), df_desc.reset_index(drop=True)], axis=1)


    df_kin.to_parquet(OUT_KINETICS_PARQUET, index=False, compression="zstd")

    df_anchors = build_clinical_anchors_df()
    df_anchors_desc = compute_cyp_molecular_descriptors(df_anchors["clean_smiles"].tolist())
    df_anchors = pd.concat([df_anchors.reset_index(drop=True), df_anchors_desc.reset_index(drop=True)], axis=1)
    df_anchors.to_parquet(OUT_ANCHORS_PARQUET, index=False, compression="zstd")

    print(f"[+] Saved quantitative CYP kinetics dataset -> {OUT_KINETICS_PARQUET.relative_to(PROJECT_ROOT)}")
    print(f"[+] Saved clinical PBPK/MBI anchor table   -> {OUT_ANCHORS_PARQUET.relative_to(PROJECT_ROOT)}")

    audit_rows = []
    for iso in ["CYP3A4", "CYP2D6", "CYP2C9", "CYP2C19", "CYP1A2"]:
        col = f"{iso}_pKi"
        vals = df_kin[col].dropna()
        matched_v = df_kin.loc[df_kin[col].notna() & (df_kin["vertex_id"] >= 0)]
        audit_rows.append({
            "Isoform": iso,
            "Unique_Mols": int(len(vals)),
            "In_Stage1_CW_Complex": int(len(matched_v)),
            "Mean_pKi": round(float(vals.mean()), 3) if len(vals) > 0 else np.nan,
            "Std_pKi": round(float(vals.std()), 3) if len(vals) > 0 else np.nan,
            "Min_pKi": round(float(vals.min()), 3) if len(vals) > 0 else np.nan,
            "Max_pKi": round(float(vals.max()), 3) if len(vals) > 0 else np.nan,
        })
    print("\nQuantitative ChEMBL CYP450 pKi coverage:")
    print(pd.DataFrame(audit_rows).to_string(index=False))

    print("\nClinical PBPK / MBI / Transporter Anchor Drugs Audit: ")
    print(
        df_anchors[
            ["drug_name", "CYP3A4_Ki_uM", "CYP3A4_Km_uM", "CYP3A4_KI_half_uM", "CYP3A4_kinact_min", "Pgp_Ki_uM", "fu_plasma", "source"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()