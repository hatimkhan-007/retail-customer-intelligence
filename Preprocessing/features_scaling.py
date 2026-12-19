"""Numeric feature scaling helpers."""

from collections.abc import Sequence

import pandas as pd
from sklearn.preprocessing import StandardScaler


def scale_features(
	data: pd.DataFrame,
	columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
	"""Standardize selected numeric columns and return data plus fitted scaler."""
	selected = list(columns) if columns is not None else data.select_dtypes(include="number").columns.tolist()
	if not selected:
		raise ValueError("No numeric columns were selected for scaling")
	missing = set(selected).difference(data.columns)
	if missing:
		raise ValueError(f"Unknown scaling columns: {', '.join(sorted(missing))}")
	non_numeric = [column for column in selected if not pd.api.types.is_numeric_dtype(data[column])]
	if non_numeric:
		raise TypeError(f"Scaling requires numeric columns: {', '.join(non_numeric)}")

	scaler = StandardScaler()
	result = data.copy()
	result.loc[:, selected] = scaler.fit_transform(result[selected])
	return result, scaler
