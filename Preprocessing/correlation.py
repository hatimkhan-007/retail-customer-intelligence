"""Numeric feature-correlation helpers."""

import pandas as pd


def correlation_matrix(data: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
	"""Compute correlations for numeric columns only."""
	if method not in {"pearson", "kendall", "spearman"}:
		raise ValueError("method must be 'pearson', 'kendall', or 'spearman'")
	return data.corr(method=method, numeric_only=True)
