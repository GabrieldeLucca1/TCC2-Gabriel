#!/usr/bin/env python3
"""CLI to train all ML models from data in PostgreSQL."""

import json
import logging
import sys

sys.path.insert(0, ".")

from src.database.connection import SessionLocal
from src.ml.trainer import train_all

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> None:
    db = SessionLocal()
    try:
        summary = train_all(db)
        print("\n--- Training Summary ---")
        print(json.dumps(summary, indent=2))
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        db.close()


if __name__ == "__main__":
    main()
