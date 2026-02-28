from __future__ import annotations

from typing import Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from preprocess import build_preprocessor


def build_logistic_regression_pipeline(random_state: int = 42) -> Pipeline:
    """
    Build Logistic Regression fraud pipeline.

    This includes:
    - full preprocessing (impute + scale + one-hot encode)
    - LogisticRegression classifier
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(random_state: int = 42) -> Pipeline:
    """
    Build Random Forest fraud pipeline.

    This includes:
    - full preprocessing (impute + scale + one-hot encode)
    - RandomForest classifier
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def get_baseline_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """Return all baseline model pipelines used in training."""
    return {
        "logistic_regression": build_logistic_regression_pipeline(random_state=random_state),
        "random_forest": build_random_forest_pipeline(random_state=random_state),
    }


def get_param_grid(model_name: str) -> Dict[str, list]:
    """Return GridSearch parameter grid for a given model key."""
    if model_name == "logistic_regression":
        return {
            "model__C": [0.01, 0.1, 1, 10],
            "model__penalty": ["l1", "l2"],
            "model__solver": ["liblinear"],
        }

    if model_name == "random_forest":
        return {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_split": [2, 5, 10],
            "model__class_weight": [None, "balanced"],
        }

    raise ValueError(f"Unsupported model for tuning: {model_name}")
