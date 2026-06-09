"""Compara split 80/20 vs 70/30 nos regressores."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from _shared.config import (
    CV_FOLDS,
    DATA_CSV,
    REG_CATEGORICAL,
    REG_NUMERIC,
    RF_PARAMS,
    SEED,
    TARGET_COL,
    XGB_PARAMS,
)
from _shared.metrics import regression_metrics

OUT = Path(__file__).resolve().parent / "comparacao_split_treino_teste.json"


def prepare_xy():
    df = pd.read_csv(DATA_CSV, low_memory=False)
    df = df[df["price_type"] == "on_demand"].copy()
    df["ram_per_vcpu"] = df["ram_gb"] / df["vcpus"].replace(0, np.nan)
    df["gpu_count"] = df["gpu_count"].fillna(0)
    for col in REG_CATEGORICAL:
        df[col] = df[col].fillna("unknown").astype(str)

    work = df[REG_NUMERIC + REG_CATEGORICAL + [TARGET_COL]].dropna(subset=[TARGET_COL]).copy()
    work[REG_NUMERIC] = work[REG_NUMERIC].fillna(0)

    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), REG_NUMERIC),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), REG_CATEGORICAL),
        ]
    )
    X = pre.fit_transform(work[REG_NUMERIC + REG_CATEGORICAL])
    y_log = np.log1p(work[TARGET_COL].values)
    y_usd = work[TARGET_COL].values
    return X, y_log, y_usd


def main() -> None:
    X, y_log, y_usd = prepare_xy()
    idx = np.arange(len(y_log))

    models = {
        "Ridge": Ridge(alpha=1.0, random_state=SEED),
        "Random Forest": RandomForestRegressor(**RF_PARAMS),
        "XGBoost": xgb.XGBRegressor(**XGB_PARAMS),
    }

    results = []
    for split_name, test_size in [("80/20 (atual)", 0.2), ("70/30", 0.3)]:
        idx_tr, idx_te = train_test_split(idx, test_size=test_size, random_state=SEED)
        X_tr, X_te = X[idx_tr], X[idx_te]
        y_tr, y_te = y_log[idx_tr], y_log[idx_te]
        y_usd_te = y_usd[idx_te]

        for mname, model in models.items():
            m = clone(model)
            m.fit(X_tr, y_tr)
            pred_te = m.predict(X_te)
            pred_usd = np.expm1(pred_te)
            te = regression_metrics(y_te, pred_te, y_usd_te, pred_usd)
            kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
            cv = cross_val_score(clone(model), X_tr, y_tr, cv=kf, scoring="r2")
            results.append(
                {
                    "split": split_name,
                    "test_size": test_size,
                    "n_treino": len(y_tr),
                    "n_teste": len(y_te),
                    "modelo": mname,
                    "r2_teste_log": te["r2_log"],
                    "mae_teste_log": te["mae_log"],
                    "rmse_teste_log": te["rmse_log"],
                    "r2_teste_usd": te["r2_usd"],
                    "mae_teste_usd": te["mae_usd"],
                    "r2_cv": float(cv.mean()),
                    "r2_cv_std": float(cv.std()),
                }
            )

    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("=" * 78)
    print(f"{'Split':<16} {'Modelo':<16} {'R2 log':>8} {'MAE log':>8} {'R2 CV':>8}  n_test")
    print("-" * 78)
    for r in results:
        print(
            f"{r['split']:<16} {r['modelo']:<16} "
            f"{r['r2_teste_log']:8.4f} {r['mae_teste_log']:8.4f} "
            f"{r['r2_cv']:8.4f}  {r['n_teste']}"
        )

    print("\nDelta 70/30 vs 80/20 (R2 teste log):")
    for mname in models:
        a = next(x for x in results if x["split"].startswith("80") and x["modelo"] == mname)
        b = next(x for x in results if x["split"].startswith("70") and x["modelo"] == mname)
        d = b["r2_teste_log"] - a["r2_teste_log"]
        winner = "70/30" if d > 0 else "80/20"
        print(f"  {mname:<16} {a['r2_teste_log']:.4f} -> {b['r2_teste_log']:.4f}  ({d:+.4f})  melhor: {winner}")


if __name__ == "__main__":
    main()
