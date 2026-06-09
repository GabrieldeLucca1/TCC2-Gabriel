#!/usr/bin/env python3
"""Executa o pipeline ETL e grava o dataset unificado em CSV."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ETL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ETL_DIR.parent
sys.path.insert(0, str(ETL_DIR))

from src.config import DEFAULT_DATA_CSV
from src.etl.pipeline_csv import run_etl_csv

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline ETL multi-cloud → CSV")
    parser.add_argument(
        "--providers",
        nargs="*",
        default=None,
        help="Provedores a extrair (padrão: todos). Opções: AWS Azure GCP",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA_CSV,
        help="Caminho do CSV de saída",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Substitui o CSV inteiro em vez de mesclar por provedor",
    )
    args = parser.parse_args()

    results = run_etl_csv(
        providers=args.providers,
        output_path=args.output,
        merge_existing=not args.no_merge,
    )

    print("\n--- Resultado ETL ---")
    for provider, count in results.items():
        print(f"  {provider}: {count:,} instâncias")
    print(f"  Total extraído: {sum(results.values()):,}")
    print(f"  Arquivo: {args.output}")


if __name__ == "__main__":
    main()
