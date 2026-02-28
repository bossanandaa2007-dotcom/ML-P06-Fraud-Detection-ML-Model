from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from evaluate import explain_instance_signals
from model_definition import get_baseline_models
from preprocess import ALL_FEATURES, split_features_target
from utils import DATA_DIR, OUTPUTS_DIR, get_logger


DEFAULT_INPUT = {
    "amount": 3200.0,
    "time_delta_seconds": 60.0,
    "account_age_days": 90,
    "txn_hour": 2,
    "txn_dayofweek": 6,
    "distance_km": 850.0,
    "velocity_1h": 9,
    "velocity_24h": 25,
    "num_prev_declines_7d": 3,
    "merchant_risk_score": 0.82,
    "device_trust_score": 0.22,
    "payment_method": "card",
    "merchant_category": "electronics",
    "country": "US",
    "is_foreign_transaction": "yes",
    "is_high_risk_merchant": "yes",
}

CATEGORICAL_OPTIONS = {
    "payment_method": ["card", "upi", "netbanking", "wallet"],
    "merchant_category": ["grocery", "electronics", "travel", "fuel", "food", "others"],
    "country": ["IN", "US", "UK", "SG", "AE", "others"],
    "is_foreign_transaction": ["yes", "no"],
    "is_high_risk_merchant": ["yes", "no"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict fraud for a new transaction.")
    parser.add_argument(
        "--input-json",
        type=str,
        default=None,
        help="Path to JSON file with feature:value transaction fields.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fraud decision threshold (default: 0.5).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for rebuilding model pipeline.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip interactive prompts and use default example transaction.",
    )
    return parser.parse_args()


def _prompt_value(feature: str, default: Any) -> Any:
    prompt = f"{feature} [default={default}]: "
    raw = input(prompt).strip()
    if raw == "":
        return default

    if feature in CATEGORICAL_OPTIONS:
        options = CATEGORICAL_OPTIONS[feature]
        if raw not in options:
            print(f"Invalid option. Using default '{default}'. Allowed: {options}")
            return default
        return raw

    if isinstance(default, int):
        try:
            return int(raw)
        except ValueError:
            print(f"Invalid integer. Using default {default}.")
            return default

    try:
        return float(raw)
    except ValueError:
        print(f"Invalid number. Using default {default}.")
        return default


def load_input_from_json(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [f for f in ALL_FEATURES if f not in data]
    if missing:
        raise ValueError(f"JSON missing required fields: {missing}")
    return {k: data[k] for k in ALL_FEATURES}


def interactive_input() -> Dict[str, Any]:
    print("Interactive mode: enter transaction fields (press Enter to use defaults).")
    print("Tip: categorical options are shown below.")
    for col, opts in CATEGORICAL_OPTIONS.items():
        print(f"  - {col}: {opts}")
    values: Dict[str, Any] = {}
    for feature in ALL_FEATURES:
        values[feature] = _prompt_value(feature, DEFAULT_INPUT[feature])
    return values


def load_best_model_info(summary_path: Path) -> tuple[str, Dict[str, Any]]:
    """Read selected model name and tuned params saved by train.py."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model_name = str(summary["selected_model"])
    best_params = dict(summary["best_params"])
    return model_name, best_params


def rebuild_trained_model(data_path: Path, summary_path: Path, random_state: int):
    """
    Rebuild and fit model from Python code using saved best params.
    No pickle model is used.
    """
    model_name, best_params = load_best_model_info(summary_path=summary_path)
    models = get_baseline_models(random_state=random_state)
    if model_name not in models:
        raise ValueError(f"Unknown model in training summary: {model_name}")

    model = models[model_name]
    model.set_params(**best_params)

    df = pd.read_csv(data_path)
    X, y = split_features_target(df)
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
        model.fit(X, y)
    return model


def main() -> None:
    args = parse_args()
    logger = get_logger("predict")

    data_path = DATA_DIR / "transactions.csv"
    summary_path = OUTPUTS_DIR / "training_summary.json"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}. Run train.py first.")
    if not summary_path.exists():
        raise FileNotFoundError(f"Training summary not found: {summary_path}. Run train.py first.")

    logger.info("Rebuilding trained model from Python code (no pickle)...")
    model = rebuild_trained_model(
        data_path=data_path,
        summary_path=summary_path,
        random_state=args.random_state,
    )

    # Mode 1: read full transaction from JSON.
    if args.input_json:
        input_data = load_input_from_json(Path(args.input_json))
    # Mode 2: fast prediction using a built-in default transaction.
    elif args.quick:
        input_data = DEFAULT_INPUT.copy()
    # Mode 2: ask feature-by-feature in CLI.
    else:
        input_data = interactive_input()

    # Model expects a DataFrame with exact training feature columns/order.
    row = pd.DataFrame([input_data], columns=ALL_FEATURES)
    fraud_prob = float(model.predict_proba(row)[0, 1])
    pred_label = int(fraud_prob >= args.threshold)

    print("\nPrediction Result")
    print("-" * 40)
    print(f"Fraud probability : {fraud_prob:.4f}")
    print(f"Threshold         : {args.threshold:.2f}")
    print(f"Predicted label   : {pred_label} ({'FRAUD' if pred_label == 1 else 'LEGIT'})")

    signals = explain_instance_signals(model, row, top_n=5)
    if signals:
        print("\nTop contributing signals (approx):")
        for feat, score in signals:
            print(f"- {feat}: {score:.4f}")

    logger.info("Prediction completed.")


if __name__ == "__main__":
    main()
