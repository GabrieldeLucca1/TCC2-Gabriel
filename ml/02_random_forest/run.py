"""Random Forest — concorrente ensemble."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import RandomForestRegressor

from _shared.config import RF_PARAMS
from _shared.regression_runner import run_regression_experiment

if __name__ == "__main__":
    print("02 — Random Forest")
    run_regression_experiment(
        Path(__file__).resolve().parent,
        "Random Forest",
        RandomForestRegressor(**RF_PARAMS),
        plot_importance=True,
    )
