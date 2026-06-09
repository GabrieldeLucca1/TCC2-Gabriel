#!/usr/bin/env python3
"""Substitui registros GCP no CSV principal pelos dados do extrator expandido."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ETL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ETL_DIR.parent
sys.path.insert(0, str(ETL_DIR))

from src.config import DEFAULT_DATA_CSV, GCP_API_KEY, GCP_REGIONS
from src.etl.transform import transform
from src.extractors.gcp import GCPExtractor

BACKUP_PATH = REPO_ROOT / "data" / "cloud_instances_training_data_backup.csv"


def main() -> None:
    if not GCP_API_KEY:
        raise SystemExit("GCP_API_KEY não configurada no .env")

    print("Extraindo GCP (catálogo expandido)...")
    extractor = GCPExtractor(GCP_API_KEY, regions=GCP_REGIONS)
    gcp_new = pd.DataFrame(transform(extractor.extract_all()))

    base = pd.read_csv(DEFAULT_DATA_CSV, low_memory=False)
    base.to_csv(BACKUP_PATH, index=False)
    print(f"Backup salvo em {BACKUP_PATH}")

    non_gcp = base[base["provider"] != "GCP"].copy()
    max_id = int(non_gcp["id"].max()) if "id" in non_gcp.columns and len(non_gcp) else 0

    for col in base.columns:
        if col not in gcp_new.columns:
            gcp_new[col] = pd.NA

    gcp_new = gcp_new[base.columns]
    gcp_new["id"] = range(max_id + 1, max_id + 1 + len(gcp_new))

    merged = pd.concat([non_gcp, gcp_new], ignore_index=True)
    merged.to_csv(DEFAULT_DATA_CSV, index=False)

    od = merged[merged["price_type"] == "on_demand"]
    spot = merged[merged["price_type"] == "spot"]
    gcp = merged[merged["provider"] == "GCP"]

    print(f"\nDataset atualizado: {len(merged):,} registros")
    print(f"  On-Demand: {len(od):,}")
    print(f"  Spot:      {len(spot):,}")
    print(f"  GCP:       {len(gcp):,}")
    print(f"Salvo em: {DEFAULT_DATA_CSV}")


if __name__ == "__main__":
    main()
