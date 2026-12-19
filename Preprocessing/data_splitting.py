"""Reproducible dataset splitting helpers."""

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(
    data: pd.DataFrame,
    target: str,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into train/test sets with a fixed seed."""
    if target not in data.columns:
        raise ValueError(f"Target column {target!r} is not present")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    features = data.drop(columns=[target])
    labels = data[target]
    stratification: Any = labels if stratify else None
    return train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=stratification,
    )
