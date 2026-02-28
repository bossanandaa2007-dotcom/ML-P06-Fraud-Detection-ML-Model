from __future__ import annotations

from sklearn.pipeline import Pipeline

from src.model_definition import get_baseline_models

SELECTED_MODEL = 'logistic_regression'
BEST_PARAMS = {'model__C': 0.1, 'model__penalty': 'l1', 'model__solver': 'liblinear'}

def build_model(random_state: int = 42) -> Pipeline:
    """Build the selected tuned model as a sklearn Pipeline."""
    models = get_baseline_models(random_state=random_state)
    model = models[SELECTED_MODEL]
    model.set_params(**BEST_PARAMS)
    return model
