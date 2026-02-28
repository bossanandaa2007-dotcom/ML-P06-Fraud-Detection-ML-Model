from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PAYMENT_METHODS = ["card", "upi", "netbanking", "wallet"]
MERCHANT_CATEGORIES = ["grocery", "electronics", "travel", "fuel", "food", "others"]
COUNTRIES = ["IN", "US", "UK", "SG", "AE", "others"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_shift(score: np.ndarray, target_rate: float = 0.03) -> float:
    low, high = -8.0, 8.0
    for _ in range(60):
        mid = (low + high) / 2.0
        p = _sigmoid(score + mid).mean()
        if p > target_rate:
            high = mid
        else:
            low = mid
    return (low + high) / 2.0


def generate_synthetic_transactions(
    n_samples: int = 20_000,
    random_state: int = 42,
    target_fraud_rate: float = 0.03,
    missing_rate: float = 0.01,
) -> pd.DataFrame:
    """
    Generate synthetic fraud transaction data with realistic risk signals.
    Fraud probability is rule-based plus noise and calibrated to target rate.
    """
    rng = np.random.default_rng(random_state)
    n = n_samples

    # Numeric behavioral signals.
    amount = np.clip(rng.lognormal(mean=4.5, sigma=1.0, size=n), 1, 6000)
    time_delta_seconds = np.clip(rng.exponential(scale=2500, size=n), 1, 86_400)
    account_age_days = np.clip(rng.gamma(shape=2.0, scale=360.0, size=n), 1, 5000)
    txn_hour = rng.integers(0, 24, size=n)
    txn_dayofweek = rng.integers(0, 7, size=n)

    base_distance = rng.gamma(shape=1.8, scale=7.0, size=n)
    long_trip_flag = rng.random(n) < 0.08
    base_distance[long_trip_flag] += rng.uniform(100, 1500, size=long_trip_flag.sum())
    distance_km = np.clip(base_distance, 0, 5000)

    velocity_1h = rng.poisson(lam=1.4, size=n)
    burst_flag = rng.random(n) < 0.06
    velocity_1h[burst_flag] += rng.integers(4, 15, size=burst_flag.sum())

    velocity_24h = velocity_1h + rng.poisson(lam=4.5, size=n)
    num_prev_declines_7d = rng.poisson(lam=0.35, size=n)

    merchant_risk_score = np.clip(rng.beta(a=2.2, b=5.8, size=n), 0, 1)
    device_trust_score = np.clip(rng.beta(a=5.5, b=2.2, size=n), 0, 1)

    # Categorical context signals.
    payment_method = rng.choice(PAYMENT_METHODS, size=n, p=[0.58, 0.21, 0.13, 0.08])
    merchant_category = rng.choice(
        MERCHANT_CATEGORIES, size=n, p=[0.28, 0.12, 0.11, 0.14, 0.26, 0.09]
    )
    country = rng.choice(COUNTRIES, size=n, p=[0.63, 0.12, 0.09, 0.05, 0.04, 0.07])

    is_foreign_flag = np.where(country == "IN", rng.random(n) < 0.03, rng.random(n) < 0.96)
    is_foreign_transaction = np.where(is_foreign_flag, "yes", "no")

    high_risk_logic = (
        (merchant_category == "electronics")
        | (merchant_category == "travel")
        | (merchant_risk_score > 0.7)
    )
    high_risk_noise = rng.random(n) < 0.08
    is_high_risk_merchant = np.where(high_risk_logic | high_risk_noise, "yes", "no")

    # Rule-based fraud risk score + random noise to keep data realistic.
    score = (
        -5.6
        + 0.0012 * amount
        + 0.0008 * np.maximum(distance_km - 20, 0)
        + 0.23 * np.log1p(velocity_1h)
        + 0.16 * np.log1p(velocity_24h)
        + 0.18 * num_prev_declines_7d
        + 1.15 * merchant_risk_score
        - 1.35 * device_trust_score
        + 0.62 * (is_foreign_transaction == "yes").astype(float)
        + 0.73 * (is_high_risk_merchant == "yes").astype(float)
        + 0.29 * ((txn_hour <= 4) | (txn_hour >= 23)).astype(float)
        + 0.45 * ((amount > 1800) & (is_foreign_transaction == "yes")).astype(float)
        + 0.40 * ((velocity_1h >= 8) & (device_trust_score < 0.35)).astype(float)
        + rng.normal(0, 0.55, size=n)
    )

    # Calibrate score so overall fraud rate stays near the requested target.
    shift = _calibrate_shift(score=score, target_rate=target_fraud_rate)
    fraud_prob = np.clip(_sigmoid(score + shift), 0.0005, 0.999)
    is_fraud = rng.binomial(n=1, p=fraud_prob, size=n)

    df = pd.DataFrame(
        {
            "amount": amount.round(2),
            "time_delta_seconds": time_delta_seconds.round(2),
            "account_age_days": account_age_days.round(0).astype(int),
            "txn_hour": txn_hour.astype(int),
            "txn_dayofweek": txn_dayofweek.astype(int),
            "distance_km": distance_km.round(2),
            "velocity_1h": velocity_1h.astype(int),
            "velocity_24h": velocity_24h.astype(int),
            "num_prev_declines_7d": num_prev_declines_7d.astype(int),
            "merchant_risk_score": merchant_risk_score.round(4),
            "device_trust_score": device_trust_score.round(4),
            "payment_method": payment_method,
            "merchant_category": merchant_category,
            "country": country,
            "is_foreign_transaction": is_foreign_transaction,
            "is_high_risk_merchant": is_high_risk_merchant,
            "is_fraud": is_fraud.astype(int),
        }
    )

    feature_cols = [c for c in df.columns if c != "is_fraud"]
    for col in feature_cols:
        mask = rng.random(n) < missing_rate
        df.loc[mask, col] = np.nan

    return df


def save_generated_data(df: pd.DataFrame, output_path: Path) -> None:
    """Save generated dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
