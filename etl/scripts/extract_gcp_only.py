#!/usr/bin/env python3
"""Extrai apenas GCP e salva CSV intermediário para validação."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ETL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ETL_DIR.parent
sys.path.insert(0, str(ETL_DIR))

from src.config import GCP_API_KEY, GCP_REGIONS
from src.etl.transform import transform
from src.extractors.gcp import GCPExtractor


def main() -> None:
    if not GCP_API_KEY:
        raise SystemExit("GCP_API_KEY não configurada no .env")

    extractor = GCPExtractor(GCP_API_KEY, regions=GCP_REGIONS)
    cleaned = transform(extractor.extract_all())

    out = REPO_ROOT / "data" / "gcp_extracted.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cleaned).to_csv(out, index=False)

    od = sum(1 for r in cleaned if r["price_type"] == "on_demand")
    spot = sum(1 for r in cleaned if r["price_type"] == "spot")
    families = sorted({r["instance_family"] for r in cleaned})
    types = len({r["instance_type"] for r in cleaned})

    print(f"Extraído: {len(cleaned):,} registros ({od:,} on_demand + {spot:,} spot)")
    print(f"Tipos únicos: {types}")
    print(f"Famílias: {families}")
    print(f"Salvo em: {out}")


if __name__ == "__main__":
    main()
