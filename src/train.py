from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from data_loader import load_or_create_dataset
from evaluate import evaluate_and_save, save_feature_importance
from model_definition import get_baseline_models
from preprocess import split_features_target
from tune import tune_model
from utils import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, ensure_project_dirs, get_logger, save_json


def build_baseline_models(random_state: int) -> dict[str, Pipeline]:
    """Create baseline model pipelines from centralized model_definition.py."""
    return get_baseline_models(random_state=random_state)


def write_python_model_file(model_name: str, best_params: dict, output_path) -> None:
    """Write a readable Python model file in models/best_model.py."""
    lines = [
        "from __future__ import annotations",
        "",
        "from sklearn.pipeline import Pipeline",
        "",
        "from src.model_definition import get_baseline_models",
        "",
        f"SELECTED_MODEL = {model_name!r}",
        f"BEST_PARAMS = {best_params!r}",
        "",
        "def build_model(random_state: int = 42) -> Pipeline:",
        '    """Build the selected tuned model as a sklearn Pipeline."""',
        "    models = get_baseline_models(random_state=random_state)",
        "    model = models[SELECTED_MODEL]",
        "    model.set_params(**BEST_PARAMS)",
        "    return model",
        "",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def run_baseline_comparison(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
) -> pd.DataFrame:
    """Cross-validated baseline comparison."""
    # Stratified CV preserves fraud/non-fraud ratio in each fold.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    rows = []
    for name, pipe in models.items():
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "model": name,
                "precision": scores["test_precision"].mean(),
                "recall": scores["test_recall"].mean(),
                "f1": scores["test_f1"].mean(),
                "roc_auc": scores["test_roc_auc"].mean(),
                "pr_auc": scores["test_pr_auc"].mean(),
            }
        )

    results = pd.DataFrame(rows).sort_values(["pr_auc", "f1"], ascending=False)
    results.to_csv(OUTPUTS_DIR / "baseline_comparison.csv", index=False)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fraud detection model.")
    parser.add_argument("--regenerate", action="store_true", help="Regenerate synthetic dataset.")
    parser.add_argument("--n-samples", type=int, default=20_000, help="Number of transactions to generate.")
    parser.add_argument("--random-state", type=int, default=42, help="Random state.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = get_logger("train")
    ensure_project_dirs()

    data_path = DATA_DIR / "transactions.csv"

    # Step 1: Load existing CSV, or generate synthetic data if requested/missing.
    logger.info("Loading or generating dataset...")
    df = load_or_create_dataset(
        data_path=data_path,
        regenerate=args.regenerate,
        n_samples=args.n_samples,
        random_state=args.random_state,
    )

    fraud_rate = float(df["is_fraud"].mean())
    logger.info("Dataset loaded: %d rows | fraud_rate=%.2f%%", len(df), fraud_rate * 100)

    # Step 2: Build supervised learning inputs.
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=args.random_state,
        stratify=y,
    )

    # Step 3: Compare baseline models first (before expensive tuning).
    logger.info("Running baseline model comparison...")
    baseline_models = build_baseline_models(args.random_state)
    baseline_results = run_baseline_comparison(
        models=baseline_models, X_train=X_train, y_train=y_train, random_state=args.random_state
    )
    logger.info("\n%s", baseline_results.to_string(index=False))

    best_model_name = baseline_results.iloc[0]["model"]
    logger.info("Selected for tuning: %s", best_model_name)

    # Step 4: Tune only the selected best baseline model.
    logger.info("Running GridSearchCV tuning...")
    best_estimator, best_params, grid_results = tune_model(
        model_name=best_model_name,
        pipeline=baseline_models[best_model_name],
        X_train=X_train,
        y_train=y_train,
        random_state=args.random_state,
    )

    save_json(best_params, OUTPUTS_DIR / "best_params.json")
    grid_results.to_csv(OUTPUTS_DIR / "gridsearch_results.csv", index=False)

    # Step 5: Evaluate on untouched hold-out set and persist artifacts.
    logger.info("Evaluating tuned model on hold-out test set...")
    metrics = evaluate_and_save(
        model=best_estimator,
        X_test=X_test,
        y_test=y_test,
        outputs_dir=OUTPUTS_DIR,
        threshold=args.threshold,
    )

    save_feature_importance(best_estimator, OUTPUTS_DIR / "feature_importance.csv")

    # Step 6: Do not save binary pickle; keep model definition in Python code.
    legacy_model_path = MODELS_DIR / "best_model.pkl"
    if legacy_model_path.exists():
        legacy_model_path.unlink()
        logger.info("Removed legacy binary model file: %s", legacy_model_path)
    python_model_path = MODELS_DIR / "best_model.py"
    write_python_model_file(
        model_name=best_model_name,
        best_params=best_params,
        output_path=python_model_path,
    )
    logger.info("Saved readable Python model file: %s", python_model_path)

    summary = {
        "selected_model": best_model_name,
        "fraud_rate": fraud_rate,
        "test_metrics": metrics,
        "best_params": best_params,
    }
    save_json(summary, OUTPUTS_DIR / "training_summary.json")
    logger.info("Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
