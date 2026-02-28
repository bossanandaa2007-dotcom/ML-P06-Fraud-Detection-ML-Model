from __future__ import annotations

from pathlib import Path

import pandas as pd

from data_generator import generate_synthetic_transactions, save_generated_data


def load_or_create_dataset(
    data_path: Path,
    regenerate: bool = False,
    n_samples: int = 20_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Load dataset if present, otherwise generate and save a new one."""
    if regenerate or (not data_path.exists()):
        df = generate_synthetic_transactions(
            n_samples=n_samples,
            random_state=random_state,
            target_fraud_rate=0.03,
        )
        save_generated_data(df, data_path)

    return pd.read_csv(data_path)
