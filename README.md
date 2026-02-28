# ML-P06 FRAUD DETECTION MODEL

A portfolio-grade, offline, beginner-friendly fraud detection project using synthetic transaction data.

## Problem

Fraud detection is highly imbalanced and cost-sensitive. This project builds a full ML workflow:

1. Generate realistic synthetic transaction data (no external downloads).
2. Train and compare baseline models.
3. Tune the best model with `GridSearchCV`.
4. Evaluate with fraud-focused metrics.
5. Save best pipeline and run predictions on new transactions.

## Project Structure

```text
ML-P06-Fraud-Detection-Model/
  data/
    transactions.csv
  models/
    best_model.pkl
  notebooks/
    01_eda.ipynb
    02_model_comparison.ipynb
  outputs/
    confusion_matrix.png
    roc_curve.png
    pr_curve.png
    metrics_report.json
    metrics_report.txt
    best_params.json
    gridsearch_results.csv
    feature_importance.csv
  src/
    data_generator.py
    data_loader.py
    preprocess.py
    train.py
    tune.py
    evaluate.py
    predict.py
    utils.py
  README.md
  requirements.txt
  .gitignore
```

## Dataset

- Synthetic but realistic fraud-like transactions.
- Default size: `20,000` rows (configurable).
- Fraud rate: around `1% to 5%`.
- Fraud label generated from risk rules + noise:
  - high amount
  - foreign transactions
  - high merchant risk
  - low device trust
  - high transaction velocity

## Setup (Windows PowerShell)

```powershell
cd ML-P06-Fraud-Detection-Model
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Training

```powershell
python src/train.py
```

Regenerate fresh data with more samples:

```powershell
python src/train.py --regenerate --n-samples 50000
```

## Run Prediction

Interactive CLI mode:

```powershell
python src/predict.py
```

JSON input mode:

```powershell
python src/predict.py --input-json sample_txn.json --threshold 0.3
```

Example `sample_txn.json`:

```json
{
  "amount": 2100.0,
  "time_delta_seconds": 45.0,
  "account_age_days": 120,
  "txn_hour": 1,
  "txn_dayofweek": 5,
  "distance_km": 900.0,
  "velocity_1h": 8,
  "velocity_24h": 20,
  "num_prev_declines_7d": 2,
  "merchant_risk_score": 0.78,
  "device_trust_score": 0.25,
  "payment_method": "card",
  "merchant_category": "electronics",
  "country": "US",
  "is_foreign_transaction": "yes",
  "is_high_risk_merchant": "yes"
}
```

## Evaluation Metrics

Accuracy is not primary. Reported metrics:

- Precision
- Recall
- F1
- ROC-AUC
- PR-AUC (Average Precision)

Saved artifacts in `outputs/`:

- `confusion_matrix.png`
- `roc_curve.png`
- `pr_curve.png`
- `metrics_report.json`
- `metrics_report.txt`
- `best_params.json`
- `gridsearch_results.csv`
- `feature_importance.csv` (if supported)

## Models

- Logistic Regression (`class_weight="balanced"`)
- Random Forest
- Best baseline model selected by PR-AUC/F1 and then tuned via `GridSearchCV` with `StratifiedKFold(cv=5)`.

## Future Improvements

1. Threshold tuning based on business costs (false positives vs false negatives).
2. Drift detection on transaction behavior over time.
3. Streaming ingestion and near real-time model scoring.
