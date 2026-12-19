"""Categorical feature encoding helpers."""

import pandas as pd


def encode_country(data: pd.DataFrame, column: str = "Country_Grouped") -> pd.DataFrame:
    """One-hot encode the grouped country column without mutating input."""
    if column not in data.columns:
        raise ValueError(f"Cannot encode country: column {column!r} is missing")
    return pd.get_dummies(data.copy(), columns=[column], dtype="int8")