"""Simple correlation-based numeric feature ranking."""

import pandas as pd


def rank_features(data: pd.DataFrame, target: str) -> pd.Series:
	"""Rank numeric predictors by absolute Pearson correlation to a target."""
	if target not in data.columns:
		raise ValueError(f"Target column {target!r} is not present")
	if not pd.api.types.is_numeric_dtype(data[target]):
		raise TypeError(f"Target column {target!r} must be numeric")
	numeric = data.select_dtypes(include="number").drop(columns=[target], errors="ignore")
	correlations = numeric.corrwith(data[target]).dropna().abs().sort_values(ascending=False)
	correlations.name = "absolute_correlation"
	return correlations
