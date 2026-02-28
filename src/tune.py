from __future__ import annotations

import warnings
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from model_definition import get_param_grid


def tune_model(
    model_name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42,
) -> Tuple[Pipeline, Dict[str, object], pd.DataFrame]:
    """
    Run GridSearchCV for the selected model.
    Refit metric is F1, while PR-AUC and ROC-AUC are also tracked.
    """
    param_grid = get_param_grid(model_name)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        refit="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=False,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=".*'penalty' was deprecated.*",
            category=FutureWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=".*Inconsistent values: penalty=l1.*",
            category=UserWarning,
        )
        grid.fit(X_train, y_train)

    cols = [
        "params",
        "mean_test_f1",
        "std_test_f1",
        "mean_test_pr_auc",
        "mean_test_roc_auc",
        "rank_test_f1",
    ]
    results_df = pd.DataFrame(grid.cv_results_)[cols].sort_values("rank_test_f1")

    return grid.best_estimator_, grid.best_params_, results_df
