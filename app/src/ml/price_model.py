"""Enhanced price prediction with ensemble of GradientBoosting, RandomForest, and XGBoost.

Predicts log1p(price_per_hour_usd) from instance specs + categorical features.
Generates value_ratio = predicted/actual to identify good-value instances.
Supports time-based cross-validation and hyperparameter tuning.
"""

from __future__ import annotations

import logging
import pickle
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

NUMERIC_COLS = [
    "vcpus",
    "ram_gb",
    "ram_per_vcpu",
    "gpu_count",
]

CATEGORICAL_COLS = ["provider", "region", "os", "category"]

VALUE_LABELS = [
    (1.3, "Excelente valor"),
    (1.1, "Bom valor"),
    (0.9, "Preco justo"),
    (0.0, "Caro"),
]

PRICE_TYPE_WEIGHT = {
    "on_demand": 1.0,
    "reserved_1yr": 0.6,
    "reserved_3yr": 0.4,
    "spot": 0.2,
}


class PricePredictor:
    def __init__(
        self,
        *,
        use_ensemble: bool = True,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        use_xgboost: bool = True,
    ) -> None:
        self.use_ensemble = use_ensemble
        self.use_xgboost = use_xgboost
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate

        self.scaler = StandardScaler()
        self.encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        self.feature_names: list[str] = []

        self.gb_model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=0.8,
            random_state=42,
        )

        self.rf_model = RandomForestRegressor(
            n_estimators=n_estimators // 2,
            max_depth=max_depth,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )

        self._xgboost_model: Optional[object] = None
        self._models_trained: list[str] = []

    def _build_features(self, df: pd.DataFrame, *, fit: bool = False) -> np.ndarray:
        numeric = df[NUMERIC_COLS].fillna(0).values
        categorical = df[CATEGORICAL_COLS].fillna("unknown").values

        if fit:
            numeric_scaled = self.scaler.fit_transform(numeric)
            cat_encoded = self.encoder.fit_transform(categorical)
        else:
            numeric_scaled = self.scaler.transform(numeric)
            cat_encoded = self.encoder.transform(categorical)

        return np.hstack([numeric_scaled, cat_encoded])

    def fit(self, df: pd.DataFrame) -> dict:
        """Train on the full dataset. Returns metrics dict."""
        X = self._build_features(df, fit=True)
        y = np.log1p(df["price_per_hour_usd"].values)

        self._models_trained = ["gradient_boosting"]
        self.gb_model.fit(X, y)

        if self.use_ensemble:
            self.rf_model.fit(X, y)
            self._models_trained.append("random_forest")

            if self.use_xgboost:
                try:
                    from xgboost import XGBRegressor

                    self._xgboost_model = XGBRegressor(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        learning_rate=self.learning_rate,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        n_jobs=-1,
                    )
                    self._xgboost_model.fit(X, y)
                    self._models_trained.append("xgboost")
                except ImportError:
                    logger.warning("XGBoost not available, using GB + RF ensemble")

        self.feature_names = NUMERIC_COLS + list(
            self.encoder.get_feature_names_out(CATEGORICAL_COLS)
        )

        y_pred = self.predict_raw(X)
        return {
            "r2": round(r2_score(y, y_pred), 4),
            "mae": round(mean_absolute_error(y, y_pred), 6),
            "rmse": round(np.sqrt(mean_squared_error(y, y_pred)), 6),
        }

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using ensemble or single model."""
        if self.use_ensemble and len(self._models_trained) > 1:
            preds = []
            preds.append(self.gb_model.predict(X))
            preds.append(self.rf_model.predict(X))
            if self._xgboost_model is not None:
                preds.append(self._xgboost_model.predict(X))
            return np.mean(preds, axis=0)
        return self.gb_model.predict(X)

    def cross_validate(
        self, df: pd.DataFrame, n_folds: int = 5, temporal: bool = False
    ) -> dict:
        """Cross-validation with optional temporal split."""
        y_all = np.log1p(df["price_per_hour_usd"].values)
        kf = TimeSeriesSplit(n_splits=n_folds) if temporal else KFold(
            n_splits=n_folds, shuffle=True, random_state=42
        )

        r2_scores, mae_scores, rmse_scores = [], [], []

        for train_idx, val_idx in kf.split(df):
            train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
            y_train, y_val = y_all[train_idx], y_all[val_idx]

            scaler = StandardScaler()
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

            X_train = np.hstack([
                scaler.fit_transform(train_df[NUMERIC_COLS].fillna(0).values),
                encoder.fit_transform(train_df[CATEGORICAL_COLS].fillna("unknown").values),
            ])
            X_val = np.hstack([
                scaler.transform(val_df[NUMERIC_COLS].fillna(0).values),
                encoder.transform(val_df[CATEGORICAL_COLS].fillna("unknown").values),
            ])

            if self.use_ensemble:
                gb = GradientBoostingRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    subsample=0.8,
                    random_state=42,
                )
                rf = RandomForestRegressor(
                    n_estimators=self.n_estimators // 2,
                    max_depth=self.max_depth,
                    random_state=42,
                    n_jobs=-1,
                )
                gb.fit(X_train, y_train)
                rf.fit(X_train, y_train)
                y_pred = (gb.predict(X_val) + rf.predict(X_val)) / 2
            else:
                model = GradientBoostingRegressor(
                    n_estimators=self.n_estimators,
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    subsample=0.8,
                    random_state=42,
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)

            r2_scores.append(r2_score(y_val, y_pred))
            mae_scores.append(mean_absolute_error(y_val, y_pred))
            rmse_scores.append(np.sqrt(mean_squared_error(y_val, y_pred)))

        return {
            "cv_r2_mean": round(float(np.mean(r2_scores)), 4),
            "cv_r2_std": round(float(np.std(r2_scores)), 4),
            "cv_mae_mean": round(float(np.mean(mae_scores)), 6),
            "cv_rmse_mean": round(float(np.mean(rmse_scores)), 6),
            "cv_type": "temporal" if temporal else "random",
        }

    def predict_value_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add value_ratio and value_label columns to a copy of df."""
        X = self._build_features(df, fit=False)
        predicted_log = self.predict_raw(X)
        predicted_price = np.expm1(predicted_log)
        actual_price = df["price_per_hour_usd"].values

        ratio = np.where(actual_price > 0, predicted_price / actual_price, 1.0)

        result = df.copy()
        result["value_ratio"] = np.round(ratio, 4)
        result["value_label"] = [self._label(r) for r in ratio]

        if "price_type" in df.columns:
            result["effective_price_ratio"] = result.apply(
                lambda row: row["value_ratio"]
                * PRICE_TYPE_WEIGHT.get(row.get("price_type", "on_demand"), 1.0),
                axis=1,
            )

        return result

    def predict_custom(
        self, vcpus: float, ram_gb: float, gpu_count: float, provider: str, region: str, os: str
    ) -> float:
        """Predict the fair price for a custom set of specifications."""
        if not self._models_trained:
            raise RuntimeError("Model is not trained.")

        # Create a single-row dataframe to pass through the same feature building
        df_custom = pd.DataFrame(
            [
                {
                    "vcpus": vcpus,
                    "ram_gb": ram_gb,
                    "ram_per_vcpu": ram_gb / max(1.0, vcpus),
                    "gpu_count": gpu_count,
                    "provider": provider,
                    "region": region,
                    "os": os,
                    "category": "General purpose",  # Default fallback
                }
            ]
        )

        X = self._build_features(df_custom, fit=False)
        pred_log = self.predict_raw(X)[0]
        return float(np.expm1(pred_log))

    def get_feature_importance(self) -> dict[str, float]:
        if not self.feature_names:
            return {}
        importances = self.gb_model.feature_importances_
        return {
            name: round(float(imp), 4)
            for name, imp in sorted(
                zip(self.feature_names, importances), key=lambda x: -x[1]
            )
        }

    @staticmethod
    def _label(ratio: float) -> str:
        for threshold, label in VALUE_LABELS:
            if ratio >= threshold:
                return label
        return "Caro"

    def to_bytes(self) -> bytes:
        return pickle.dumps(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> PricePredictor:
        return pickle.loads(data)
