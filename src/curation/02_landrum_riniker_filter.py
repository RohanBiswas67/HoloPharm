import hashlib
import re
import sys
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import duckdb
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PARQUET = PROJECT_ROOT / "data" / "raw" / "target_bioactivities.parquet"
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "curated" / "intra_assay_clean.parquet"

# Regex from Landrum & Riniker (2024) to catch unannotated mutant/variant assays
MUTANT_REGEX = re.compile(r"\b(?:mutant|mutation|mutations|variant|variants)\b", re.IGNORECASE)

# Standard organic counterions allowed to have >= 6 heavy atoms when stripping salts
KNOWN_LARGE_COUNTERIONS = {
    "O=C(O)C(F)(F)F",          # Trifluoroacetate (TFA)
    "CC(=O)O",                 # Acetate
    "O=S(=O)(O)c1ccc(C)cc1",   # Tosylate
    "O=S(=O)(O)C(F)(F)F",      # Triflate
    "O=C(O)/C=C/C(=O)O",       # Fumarate / Maleate
    "O=C(O)CC(O)(CC(=O)O)C(=O)O",  # Citrate
    "O=C(O)C(O)C(O)C(=O)O",    # Tartrate
    "CS(=O)(=O)O",             # Mesylate
}

ALLOWED_ORGANIC_ATOMS = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53}  # H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I


def compute_conditions_hash(row: pd.Series) -> str:
    fields = [
        str(row.get("target_chembl_id") or ""),
        str(row.get("standard_type") or ""),
        str(row.get("assay_type") or ""),
        str(row.get("assay_organism") or ""),
        str(row.get("assay_category") or ""),
        str(row.get("assay_tax_id") or ""),
        str(row.get("assay_strain") or ""),
        str(row.get("assay_tissue") or ""),
        str(row.get("assay_cell_type") or ""),
        str(row.get("assay_subcellular_fraction") or ""),
        str(row.get("bao_format") or ""),
        str(row.get("variant_accession") or ""),
        str(row.get("variant_mutation") or ""),
    ]
    joined = "|".join(fields)
    return hashlib.md5(joined.encode("utf-8")).hexdigest()


def standardize_molecule_structure(
    raw_smiles: str,
    uncharger: rdMolStandardize.Uncharger,
) -> Optional[Tuple[str, str, int]]:
    if not raw_smiles or not isinstance(raw_smiles, str):
        return None

    try:
        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None:
            return None

        mol = rdMolStandardize.Cleanup(mol)

        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if len(frags) > 1:
            large_non_salt_frags = 0
            for f in frags:
                if f.GetNumHeavyAtoms() >= 6:
                    f_smi = Chem.MolToSmiles(uncharger.uncharge(f), isomericSmiles=False)
                    if f_smi not in KNOWN_LARGE_COUNTERIONS:
                        large_non_salt_frags += 1

            if large_non_salt_frags >= 2:
                unique_large = {
                    Chem.MolToSmiles(uncharger.uncharge(f), isomericSmiles=True)
                    for f in frags
                    if f.GetNumHeavyAtoms() >= 6
                    and Chem.MolToSmiles(uncharger.uncharge(f), isomericSmiles=False)
                    not in KNOWN_LARGE_COUNTERIONS
                }
                if len(unique_large) > 1:
                    return None  

        parent_mol = rdMolStandardize.FragmentParent(mol)
        neutral_mol = uncharger.uncharge(parent_mol)
        Chem.SanitizeMol(neutral_mol)

        
        num_heavies = neutral_mol.GetNumHeavyAtoms()
        # Exclude inorganic ions and large peptides before mmpdb fragmentation
        if num_heavies < 4 or num_heavies > 70:
            return None

        for atom in neutral_mol.GetAtoms():
            if atom.GetAtomicNum() not in ALLOWED_ORGANIC_ATOMS:
                return None

        clean_smiles = Chem.MolToSmiles(neutral_mol, isomericSmiles=True, canonical=True)
        inchi_key = Chem.MolToInchiKey(neutral_mol)
        if not clean_smiles or not inchi_key:
            return None

        return clean_smiles, inchi_key, num_heavies

    except Exception:
        return None


def main() -> None:
    if not INPUT_PARQUET.exists():
        print(f"[!] Input file not found: {INPUT_PARQUET}")
        sys.exit(1)

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(INPUT_PARQUET)
    n_initial = len(df)
    print(f"Landrum -Riniker -Esaki Curation Pipeline")
    print(f"[0] Loaded initial raw records:                 {n_initial:,} rows ({df['assay_chembl_id'].nunique():,} assays)")

    
    mask_exact = (
        (df["standard_relation"] == "=")
        & (df["standard_units"] == "nM")
        & (df["pchembl_value"].notna())
        & (df["pchembl_value"] >= 3.0)
        & (df["pchembl_value"] <= 12.0)
        & (df["data_validity_comment"].isna())
        & (df["assay_type"].isin(["B", "F", "A"]))
        & (df["confidence_score"] == 9)
        & (df["document_chembl_id"].notna())
    )
    df = df[mask_exact].copy()
    print(f"[1] After exact relation ('='), nM, B/F, conf=9: {len(df):,} rows ({df['assay_chembl_id'].nunique():,} assays)")

    desc_series = df["assay_description"].fillna("")
    has_mutant_text = desc_series.str.contains(MUTANT_REGEX, regex=True)
    has_explicit_variant = df["variant_mutation"].notna() & (df["variant_mutation"].astype(str).str.len() > 0)

    
    is_metabolic_or_transporter = df["target_category"].isin(
        ["metabolism_cyp", "metabolism_ugt", "transporter_hepatic", "transporter_renal", "nuclear_receptor_induction"]
    )
    drop_mutant_mask = (has_mutant_text & ~has_explicit_variant) | (
        is_metabolic_or_transporter & (has_mutant_text | has_explicit_variant)
    )
    df = df[~drop_mutant_mask].copy()
    print(f"[2] After unannotated/CYP mutant filtering:      {len(df):,} rows ({df['assay_chembl_id'].nunique():,} assays)")

    unique_raw_smiles = df["canonical_smiles"].dropna().unique()
    print(f"[3] Standardizing {len(unique_raw_smiles):,} unique chemical structures via RDKit MolStandardize...")

    uncharger = rdMolStandardize.Uncharger()
    smiles_cache: Dict[str, Tuple[str, str, int]] = {}
    for smi in tqdm(unique_raw_smiles, desc="  RDKit Standardize", unit="mol", leave=False):
        res = standardize_molecule_structure(smi, uncharger)
        if res is not None:
            smiles_cache[smi] = res

    mapped = df["canonical_smiles"].map(smiles_cache)
    df = df[mapped.notna()].copy()
    df["clean_smiles"] = [m[0] for m in mapped.dropna()]
    df["standard_inchi_key"] = [m[1] for m in mapped.dropna()]
    df["num_heavy_atoms"] = [m[2] for m in mapped.dropna()]
    print(
        f"    -> Retained {len(df):,} structurally valid organic records "
        f"({df['standard_inchi_key'].nunique():,} unique InChIKeys)"
    )

    grp_cols = ["assay_chembl_id", "standard_type", "standard_inchi_key"]
    agg_stats = (
        df.groupby(grp_cols, as_index=False)
        .agg(
            pchembl_median=("pchembl_value", "median"),
            pchembl_mean=("pchembl_value", "mean"),
            pchembl_min=("pchembl_value", "min"),
            pchembl_max=("pchembl_value", "max"),
            pchembl_std=("pchembl_value", "std"),
            intra_replicate_count=("pchembl_value", "count"),
        )
    )
    agg_stats["intra_assay_spread"] = agg_stats["pchembl_max"] - agg_stats["pchembl_min"]
    agg_stats["pchembl_std"] = agg_stats["pchembl_std"].fillna(0.0)

    n_before_dedup = len(agg_stats)
    
    clean_groups = agg_stats[agg_stats["intra_assay_spread"] <= 0.30].copy()
    n_purged_conflicts = n_before_dedup - len(clean_groups)

    meta_cols = [
        "target_key",
        "target_chembl_id",
        "target_category",
        "target_organism_group",
        "assay_chembl_id",
        "document_chembl_id",
        "document_year",
        "src_id",
        "standard_type",
        "standard_units",
        "molecule_chembl_id",
        "clean_smiles",
        "standard_inchi_key",
        "num_heavy_atoms",
        "confidence_score",
        "assay_type",
        "assay_organism",
        "assay_category",
        "assay_tax_id",
        "assay_strain",
        "assay_tissue",
        "assay_cell_type",
        "assay_subcellular_fraction",
        "bao_format",
        "variant_accession",
        "variant_mutation",
        "assay_description",
    ]
    df_first = df.drop_duplicates(subset=grp_cols)[meta_cols]
    df_dedup = pd.merge(df_first, clean_groups, on=grp_cols, how="inner")
    df_dedup.rename(columns={"pchembl_median": "pchembl_value"}, inplace=True)
    print(
        f"[4] After intra-assay deduplication (purged {n_purged_conflicts:,} conflicting replicates > 0.30 log): "
        f"{len(df_dedup):,} unique (assay, compound) pairs"
    )

    df_dedup.sort_values(
        by=["target_chembl_id", "standard_type", "standard_inchi_key", "document_year", "assay_chembl_id"],
        inplace=True,
    )

    is_copy_or_unit_err = []
    seen_vals: Dict[Tuple[str, str, str], list] = {}

    for row in df_dedup.itertuples(index=False):
        key = (row.target_chembl_id, row.standard_type, row.standard_inchi_key)
        val = row.pchembl_value
        doc = row.document_chembl_id
        prior_list = seen_vals.get(key, [])

        flagged = False
        for prior_val, prior_doc in prior_list:
            if prior_doc != doc:
                diff = abs(val - prior_val)
                if diff < 1e-4 or abs(diff - 3.0) < 1e-3:
                    flagged = True
                    break
        is_copy_or_unit_err.append(flagged)
        prior_list.append((val, doc))
        seen_vals[key] = prior_list

    df_dedup["is_cross_assay_copy_or_unit_err"] = is_copy_or_unit_err
    n_flagged_copies = sum(is_copy_or_unit_err)
    print(f"[5] Flagged cross-document exact copies / 3.0-log unit errors: {n_flagged_copies:,} records")

    df_dedup["conditions_hash"] = df_dedup.apply(compute_conditions_hash, axis=1)

    assay_sizes = df_dedup.groupby(["assay_chembl_id", "standard_type"])["standard_inchi_key"].transform("count")
    df_dedup["assay_compound_count"] = assay_sizes

    doc_grp = ["document_chembl_id", "target_chembl_id", "standard_type", "conditions_hash"]
    max_assay_per_doc = (
        df_dedup.groupby(doc_grp + ["assay_chembl_id"], as_index=False)["assay_compound_count"]
        .first()
        .sort_values(by=["assay_compound_count", "assay_chembl_id"], ascending=[False, True])
        .drop_duplicates(subset=doc_grp)
    )
    primary_assays = set(max_assay_per_doc["assay_chembl_id"])
    df_dedup["is_primary_doc_assay"] = df_dedup["assay_chembl_id"].isin(primary_assays)

    df_dedup.to_parquet(OUTPUT_PARQUET, index=False, compression="zstd")

    con = duckdb.connect()
    out_str = str(OUTPUT_PARQUET).replace("\\", "/")
    summary = con.execute(
        f"""
        SELECT
            target_key,
            standard_type,
            COUNT(*) AS clean_records,
            COUNT(DISTINCT standard_inchi_key) AS unique_compounds,
            COUNT(DISTINCT assay_chembl_id) AS total_assays,
            COUNT(DISTINCT CASE WHEN assay_compound_count >= 5 THEN assay_chembl_id END) AS assays_ge5_cmpds,
            SUM(CASE WHEN assay_compound_count >= 2 THEN 1 ELSE 0 END) AS intra_mmp_eligible_records,
            COUNT(DISTINCT conditions_hash) AS condition_buckets
        FROM read_parquet('{out_str}')
        WHERE NOT is_cross_assay_copy_or_unit_err
        GROUP BY target_key, standard_type
        HAVING COUNT(*) >= 20
        ORDER BY target_key, clean_records DESC;
        """
    ).df()

    print("\nLandrum -Riniker -Esaki Curated Dataset Summary")
    print(summary.to_string(index=False))
    print(f"\nSaved curated dataset to: {OUTPUT_PARQUET}")


if __name__ == "__main__":
    main()