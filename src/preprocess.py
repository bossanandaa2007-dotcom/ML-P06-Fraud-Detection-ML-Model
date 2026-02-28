from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "is_fraud"

NUMERIC_FEATURES = [
    "amount",
    "time_delta_seconds",
    "account_age_days",
    "txn_hour",
    "txn_dayofweek",
    "distance_km",
    "velocity_1h",
    "velocity_24h",
    "num_prev_declines_7d",
    "merchant_risk_score",
    "device_trust_score",
]

CATEGORICAL_FEATURES = [
    "payment_method",
    "merchant_category",
    "country",
    "is_foreign_transaction",
    "is_high_risk_merchant",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def validate_dataset_columns(df: pd.DataFrame) -> None:
    """Validate required feature and target columns exist."""
    required = set(ALL_FEATURES + [TARGET_COLUMN])
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return X and y after validation."""
    validate_dataset_columns(df)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Build preprocessing pipeline with imputers, scaler, and one-hot encoder."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
