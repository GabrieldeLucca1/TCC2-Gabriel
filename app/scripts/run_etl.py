#!/usr/bin/env python3
"""CLI to run the ETL pipeline."""

import argparse
import logging
import sys

sys.path.insert(0, ".")

from src.database.connection import SessionLocal, init_db
from src.etl.pipeline import run_etl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cloud pricing ETL")
    parser.add_argument(
        "--providers",
        nargs="*",
        default=None,
        help="Providers to extract (default: all). Options: AWS Azure GCP",
    )
    args = parser.parse_args()

    init_db()
    db = SessionLocal()
    try:
        results = run_etl(db, providers=args.providers)
        print("\n--- ETL Results ---")
        for provider, count in results.items():
            print(f"  {provider}: {count} instances")
        print(f"  Total: {sum(results.values())} instances")
    finally:
        db.close()


if __name__ == "__main__":
    main()
