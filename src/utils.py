from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from sklearn.compose import ColumnTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"


def ensure_project_dirs() -> None:
    """Create required project directories if missing."""
    for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR, NOTEBOOKS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str) -> logging.Logger:
    """Return a consistent console logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(levelname)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Save dictionary to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_text(text: str, path: Path) -> None:
    """Save plain text to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Extract transformed feature names from fitted ColumnTransformer."""
    names = preprocessor.get_feature_names_out()
    cleaned = []
    for name in names:
        cleaned.append(name.replace("num__", "").replace("cat__", ""))
    return cleaned
