"""Interquartile-range outlier handling."""

from collections.abc import Sequence

import pandas as pd


def clip_outliers_iqr(
	data: pd.DataFrame,
	columns: Sequence[str],
	whisker_width: float = 1.5,
) -> pd.DataFrame:
	"""Return a copy with selected numeric columns clipped to IQR bounds."""
	if whisker_width <= 0:
		raise ValueError("whisker_width must be positive")
	missing = set(columns).difference(data.columns)
	if missing:
		raise ValueError(f"Unknown outlier columns: {', '.join(sorted(missing))}")
	result = data.copy()
	for column in columns:
		if not pd.api.types.is_numeric_dtype(result[column]):
			raise TypeError(f"Outlier clipping requires numeric column {column!r}")
		q1, q3 = result[column].quantile([0.25, 0.75])
		spread = q3 - q1
		result[column] = result[column].clip(q1 - whisker_width * spread, q3 + whisker_width * spread)
	return result
