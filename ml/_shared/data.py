"""Carregamento e preparação de dados."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CLUST_CATEGORICAL,
    CLUST_NUMERIC,
    DATA_CSV,
    REG_CATEGORICAL,
    REG_NUMERIC,
    SEED,
    TARGET_COL,
    TEST_SIZE,
)


def load_on_demand() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV, low_memory=False)
    df = df[df["price_type"] == "on_demand"].copy()
    df["ram_per_vcpu"] = df["ram_gb"] / df["vcpus"].replace(0, np.nan)
    df["gpu_count"] = df["gpu_count"].fillna(0)
    for col in set(REG_CATEGORICAL + CLUST_CATEGORICAL):
        if col in df.columns:
            df[col] = df[col].fillna("unknown").astype(str)
    return df


def build_regression_xy(df: pd.DataFrame) -> dict:
    cols = REG_NUMERIC + REG_CATEGORICAL + [TARGET_COL]
    work = df[cols].dropna(subset=[TARGET_COL]).copy()
    work[REG_NUMERIC] = work[REG_NUMERIC].fillna(0)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), REG_NUMERIC),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), REG_CATEGORICAL),
        ]
    )
    X = preprocessor.fit_transform(work[REG_NUMERIC + REG_CATEGORICAL])
    y_usd = work[TARGET_COL].values

    feature_names = REG_NUMERIC + list(
        preprocessor.named_transformers_["cat"].get_feature_names_out(REG_CATEGORICAL)
    )

    idx = np.arange(len(work))
    idx_tr, idx_te = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED)

    X_tr = X[idx_tr]
    X_te = X[idx_te]
    y_tr = y_usd[idx_tr]
    y_te = y_usd[idx_te]
    meta_te = work.iloc[idx_te].reset_index(drop=True)

    return {
        "X_tr": X_tr,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_te": y_te,
        "meta_te": meta_te.reset_index(drop=True),
        "feature_names": feature_names,
        "n_samples": len(work),
        "n_train": len(y_tr),
        "n_test": len(y_te),
    }


def build_clustering_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    cols = CLUST_NUMERIC + CLUST_CATEGORICAL
    work = df[cols + [TARGET_COL]].dropna(subset=CLUST_NUMERIC).copy()
    work[CLUST_NUMERIC] = work[CLUST_NUMERIC].fillna(0)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CLUST_NUMERIC),
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CLUST_CATEGORICAL),
        ]
    )
    X = preprocessor.fit_transform(work[CLUST_NUMERIC + CLUST_CATEGORICAL])
    return work.reset_index(drop=True), X
