"""Regressão Linear (Ridge) — baseline."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.linear_model import Ridge

from _shared.regression_runner import run_regression_experiment

if __name__ == "__main__":
    print("01 — Regressão Linear (Ridge)")
    run_regression_experiment(
        Path(__file__).resolve().parent,
        "Regressão Linear (Ridge)",
        Ridge(alpha=1.0),
    )
