import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import duckdb
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from config.targets import CORE_CHEMBL_TARGETS

CHEMBL_BASE_URL = "https://www.ebi.ac.uk/chembl/api/data"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "raw" / "checkpoints"
FINAL_PARQUET_PATH = PROJECT_ROOT / "data" / "raw" / "target_bioactivities.parquet"

ALLOWED_STANDARD_TYPES = ["IC50", "Ki", "Kd", "EC50"]

def safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        return float(str(val).lstrip("><~="))
    except (ValueError, TypeError):
        return None


def create_robust_session() -> requests.Session:
    session = requests.Session()
    retry_strategy = Retry(
        total=6,
        backoff_factor=2.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"Accept": "application/json", "User-Agent": "HoloPharm-Research/1.0"})
    return session


def get_total_count(session: requests.Session, endpoint: str, params: Dict[str, Any]) -> int:
    url = f"{CHEMBL_BASE_URL}/{endpoint}.json"
    peek_params = dict(params)
    peek_params["limit"] = 1
    peek_params["offset"] = 0
    resp = session.get(url, params=peek_params, timeout=30)
    resp.raise_for_status()
    return int(resp.json().get("page_meta", {}).get("total_count", 0))


def fetch_paginated(
    session: requests.Session,
    endpoint: str,
    params: Dict[str, Any],
    list_key: str,
    desc: str = "",
) -> List[Dict[str, Any]]:
    url = f"{CHEMBL_BASE_URL}/{endpoint}.json"
    query_params = dict(params)
    query_params["limit"] = 1000
    query_params["offset"] = 0
    

    records: List[Dict[str, Any]] = []
    pbar = None

    while True:
        resp = session.get(url, params=query_params, timeout=45)
        resp.raise_for_status()
        payload = resp.json()

        batch = payload.get(list_key, [])
        page_meta = payload.get("page_meta", {})
        total_count = page_meta.get("total_count", 0)

        if pbar is None and total_count > 0:
            pbar = tqdm(total=min(total_count, 10000), desc=desc, unit="rec", leave=False)

        records.extend(batch)
        if pbar is not None:
            pbar.update(len(batch))

        next_url = page_meta.get("next")
        if not next_url or not batch:
            break

        query_params["offset"] += len(batch)
        # ChEMBL Elasticsearch backend 500s past offset ~10k
        if query_params["offset"] >= 9500:
            break
        # Light throttle to avoid EBI 429s
        time.sleep(0.08)

    if pbar is not None:
        pbar.close()
    return records


def fetch_target_assays(session: requests.Session, target_chembl_id: str) -> Dict[str, Dict[str, Any]]:
    raw_assays = fetch_paginated(
        session=session,
        endpoint="assay",
        params={"target_chembl_id": target_chembl_id, "confidence_score": 9},
        list_key="assays",
        desc=f"  Assays ({target_chembl_id})",
    )

    assay_map: Dict[str, Dict[str, Any]] = {}
    for a in raw_assays:
        aid = a.get("assay_chembl_id")
        if not aid:
            continue
        variant_seq = a.get("variant_sequence") or {}
        assay_map[aid] = {
            "assay_type": a.get("assay_type"),
            "assay_organism": a.get("assay_organism"),
            "assay_category": a.get("assay_category"),
            "assay_tax_id": str(a.get("assay_tax_id")) if a.get("assay_tax_id") is not None else None,
            "assay_strain": a.get("assay_strain"),
            "assay_tissue": a.get("assay_tissue"),
            "assay_cell_type": a.get("assay_cell_type"),
            "assay_subcellular_fraction": a.get("assay_subcellular_fraction"),
            "bao_format": a.get("bao_format"),
            "confidence_score": int(a.get("confidence_score", 0)),
            "variant_accession": variant_seq.get("accession"),
            "variant_mutation": variant_seq.get("mutation"),
            "assay_description": a.get("description"),
        }
    return assay_map


def fetch_target_activities(
    session: requests.Session,
    target_key: str,
    target_info: Dict[str, str],
    assay_map: Dict[str, Dict[str, Any]],
) -> pd.DataFrame:
    target_chembl_id = target_info["target_chembl_id"]
    if not assay_map:
        return pd.DataFrame()

    raw_activities: List[Dict[str, Any]] = []

    for stype in ALLOWED_STANDARD_TYPES:
        base_params = {
            "target_chembl_id": target_chembl_id,
            "standard_type": stype,
            "pchembl_value__isnull": "false",
        }
        count = get_total_count(session, "activity", base_params)
        if count == 0:
            continue

        if count <= 8500:
            batch = fetch_paginated(
                session=session,
                endpoint="activity",
                params=base_params,
                list_key="activities",
                desc=f"  {stype:4s} ({target_chembl_id})",
            )
            raw_activities.extend(batch)
        else:
            # Split large targets by pChEMBL bands to stay below the 10k offset cap
            bands = [
                ("pchembl<5", {"pchembl_value__lt": "5.0"}),
                ("5<=pchembl<6", {"pchembl_value__gte": "5.0", "pchembl_value__lt": "6.0"}),
                ("6<=pchembl<7", {"pchembl_value__gte": "6.0", "pchembl_value__lt": "7.0"}),
                ("pchembl>=7", {"pchembl_value__gte": "7.0"}),
            ]
            for band_label, band_filter in bands:
                band_params = dict(base_params)
                band_params.update(band_filter)
                b_count = get_total_count(session, "activity", band_params)
                if b_count == 0:
                    continue
                batch = fetch_paginated(
                    session=session,
                    endpoint="activity",
                    params=band_params,
                    list_key="activities",
                    desc=f"  {stype:4s} [{band_label}] ({target_chembl_id})",
                )
                raw_activities.extend(batch)

    seen_activity_ids = set()
    rows: List[Dict[str, Any]] = []

    for act in raw_activities:
        act_id = act.get("activity_id")
        if act_id is None or act_id in seen_activity_ids:
            continue
        seen_activity_ids.add(act_id)

        aid = act.get("assay_chembl_id")
        if aid not in assay_map:
            continue

        meta = assay_map[aid]
        smiles = act.get("canonical_smiles")
        pchembl = act.get("pchembl_value")
        if not smiles or pchembl is None:
            continue

        rows.append(
            {
                "target_key": target_key,
                "target_chembl_id": target_chembl_id,
                "target_category": target_info["category"],
                "target_organism_group": target_info["pathogen"],
                "activity_id": int(act_id),
                "molecule_chembl_id": act.get("molecule_chembl_id"),
                "canonical_smiles": smiles,
                "standard_type": act.get("standard_type"),
                "standard_relation": act.get("standard_relation"),
                "standard_value": safe_float(act.get("standard_value")) if act.get("standard_value") is not None else None,
                "standard_units": act.get("standard_units"),
                "pchembl_value": safe_float(pchembl),
                "data_validity_comment": act.get("data_validity_comment"),
                "potential_duplicate": int(act.get("potential_duplicate") or 0),
                "assay_chembl_id": aid,
                "document_chembl_id": act.get("document_chembl_id"),
                "document_year": int(act.get("document_year")) if act.get("document_year") is not None else None,
                "src_id": int(act.get("src_id")) if act.get("src_id") is not None else None,
                "confidence_score": meta["confidence_score"],
                "assay_type": meta["assay_type"],
                "assay_organism": meta["assay_organism"],
                "assay_category": meta["assay_category"],
                "assay_tax_id": meta["assay_tax_id"],
                "assay_strain": meta["assay_strain"],
                "assay_tissue": meta["assay_tissue"],
                "assay_cell_type": meta["assay_cell_type"],
                "assay_subcellular_fraction": meta["assay_subcellular_fraction"],
                "bao_format": meta["bao_format"],
                "variant_accession": meta["variant_accession"],
                "variant_mutation": meta["variant_mutation"],
                "assay_description": meta["assay_description"],
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)

    session = create_robust_session()
    all_targets = CORE_CHEMBL_TARGETS

    print(f"Fetching conf=9 assays and bioactivities for {len(all_targets)} targets...")
    for key, info in all_targets.items():
        cid = info["target_chembl_id"]
        ckpt_file = CHECKPOINT_DIR / f"{key}_{cid}.parquet"

        if ckpt_file.exists():
            df_existing = pd.read_parquet(ckpt_file)
            print(f"  [SKIP] {key:18s} ({cid}) already checkpointed ({len(df_existing):,} records)")
            continue

        print(f"  [FETCH] {key:18s} ({cid}) - {info['description']}")
        assay_map = fetch_target_assays(session, cid)
        df_target = fetch_target_activities(session, key, info, assay_map)

        tmp_file = ckpt_file.with_suffix(".parquet.tmp")
        if not df_target.empty:
            df_target.to_parquet(tmp_file, index=False)
            os.replace(tmp_file, ckpt_file)
            print(
                f"          -> Saved {len(df_target):,} confidence=9 records across "
                f"{df_target['assay_chembl_id'].nunique():,} assays"
            )
        else:
            pd.DataFrame({"target_key": pd.Series(dtype="str")}).to_parquet(tmp_file, index=False)
            os.replace(tmp_file, ckpt_file)
            print("          -> 0 qualifying records found.")

    print("\nConsolidating checkpoints with DuckDB...")
    con = duckdb.connect()

    valid_files = [
        str(p).replace("\\", "/")
        for p in sorted(CHECKPOINT_DIR.glob("*.parquet"))
        if pd.read_parquet(p, columns=["target_key"]).shape[0] > 0
    ]

    if not valid_files:
        print("[!] Error: No bioactivity records were fetched.")
        sys.exit(1)

    files_sql_list = ", ".join(f"'{f}'" for f in valid_files)
    final_out_str = str(FINAL_PARQUET_PATH).replace("\\", "/")

    con.execute(
        f"""
        COPY (
            SELECT *
            FROM read_parquet([{files_sql_list}], union_by_name=true)
            ORDER BY target_key, assay_chembl_id, molecule_chembl_id
        ) TO '{final_out_str}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    summary_df = con.execute(
        f"""
        SELECT
            target_key,
            target_chembl_id,
            target_category,
            COUNT(*) AS total_records,
            COUNT(DISTINCT assay_chembl_id) AS unique_assays,
            COUNT(DISTINCT molecule_chembl_id) AS unique_molecules
        FROM read_parquet('{final_out_str}')
        GROUP BY target_key, target_chembl_id, target_category
        ORDER BY total_records DESC;
        """
    ).df()

    print("\nConsolidated target bioactivities summary:")
    print(summary_df.to_string(index=False))
    print(f"\nSaved master dataset to: {FINAL_PARQUET_PATH}")


if __name__ == "__main__":
    main()