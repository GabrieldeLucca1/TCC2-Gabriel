"""XGBoost — modelo selecionado."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _shared.config import XGB_PARAMS
from _shared.regression_runner import run_regression_experiment

if __name__ == "__main__":
    print("03 — XGBoost")
    try:
        from xgboost import XGBRegressor

        model = XGBRegressor(**XGB_PARAMS)
    except ImportError:
        from sklearn.ensemble import GradientBoostingRegressor

        print("  (xgboost não instalado — usando GradientBoostingRegressor)")
        model = GradientBoostingRegressor(
            n_estimators=XGB_PARAMS["n_estimators"],
            max_depth=XGB_PARAMS["max_depth"],
            learning_rate=XGB_PARAMS["learning_rate"],
            subsample=XGB_PARAMS["subsample"],
            random_state=XGB_PARAMS["random_state"],
        )

    run_regression_experiment(
        Path(__file__).resolve().parent,
        "XGBoost",
        model,
        plot_importance=True,
        plot_provider_r2=True,
    )
