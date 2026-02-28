from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils import get_feature_names


def evaluate_predictions(
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Compute fraud-focused metrics."""
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }
    return metrics, y_pred


def save_confusion_matrix_plot(y_true: pd.Series, y_pred: np.ndarray, output_path: Path) -> None:
    """Save confusion matrix figure."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_roc_curve_plot(y_true: pd.Series, y_prob: np.ndarray, output_path: Path) -> None:
    """Save ROC curve figure."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_pr_curve_plot(y_true: pd.Series, y_prob: np.ndarray, output_path: Path) -> None:
    """Save Precision-Recall curve figure."""
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(recall, precision, label=f"PR-AUC = {pr_auc:.4f}")
    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def save_metrics_reports(
    metrics: Dict[str, float],
    y_true: pd.Series,
    y_pred: np.ndarray,
    output_json_path: Path,
    output_txt_path: Path,
) -> None:
    """Save metrics in both JSON and TXT formats."""
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(y_true, y_pred, digits=4, zero_division=0)
    lines = [
        "Fraud Detection Metrics",
        "=" * 32,
        *(f"{k}: {v:.6f}" for k, v in metrics.items()),
        "",
        "Classification Report:",
        report,
    ]
    output_txt_path.write_text("\n".join(lines), encoding="utf-8")


def evaluate_and_save(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    outputs_dir: Path,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Run prediction, compute metrics, and save plots/reports."""
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics, y_pred = evaluate_predictions(y_test, y_prob, threshold=threshold)

    save_confusion_matrix_plot(y_test, y_pred, outputs_dir / "confusion_matrix.png")
    save_roc_curve_plot(y_test, y_prob, outputs_dir / "roc_curve.png")
    save_pr_curve_plot(y_test, y_prob, outputs_dir / "pr_curve.png")
    save_metrics_reports(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        output_json_path=outputs_dir / "metrics_report.json",
        output_txt_path=outputs_dir / "metrics_report.txt",
    )
    return metrics


def save_feature_importance(model, output_path: Path) -> Optional[pd.DataFrame]:
    """
    Save feature importances/coefficients if available.
    Works for LogisticRegression and RandomForest inside pipeline.
    """
    if "preprocessor" not in model.named_steps or "model" not in model.named_steps:
        return None

    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = get_feature_names(preprocessor)

    if hasattr(estimator, "coef_"):
        values = estimator.coef_.ravel()
        df = pd.DataFrame({"feature": feature_names, "importance": values})
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_.ravel()
        df = pd.DataFrame({"feature": feature_names, "importance": values})
    else:
        return None

    df = df.sort_values("importance", key=np.abs, ascending=False).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def explain_instance_signals(model, X_one_row: pd.DataFrame, top_n: int = 5) -> List[Tuple[str, float]]:
    """
    Return top fraud-driving signals for a single transaction.
    For LR: per-feature contribution approximation.
    For RF: importance-weighted transformed values approximation.
    """
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = np.array(get_feature_names(preprocessor))

    transformed = preprocessor.transform(X_one_row)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    row = transformed[0]

    if hasattr(estimator, "coef_"):
        weights = estimator.coef_.ravel()
        contrib = row * weights
        idx = np.argsort(contrib)[::-1]
        positive = [i for i in idx if contrib[i] > 0]
        selected = positive[:top_n] if positive else idx[:top_n]
        return [(str(feature_names[i]), float(contrib[i])) for i in selected]

    if hasattr(estimator, "feature_importances_"):
        imp = estimator.feature_importances_.ravel()
        approx = np.abs(row) * imp
        idx = np.argsort(approx)[::-1][:top_n]
        return [(str(feature_names[i]), float(approx[i])) for i in idx]

    return []
