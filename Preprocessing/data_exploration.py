"""Reusable, side-effect-free summaries for dataset exploration."""

import pandas as pd


def explore_data(data: pd.DataFrame) -> dict[str, object]:
	"""Summarize schema, missingness, duplicates, and descriptive statistics."""
	summary: dict[str, object] = {
		"shape": data.shape,
		"dtypes": data.dtypes.astype(str),
		"missing_values": data.isna().sum().sort_values(ascending=False),
		"duplicate_rows": int(data.duplicated().sum()),
		"describe": data.describe(include="all").transpose(),
	}
	if "Country" in data:
		summary["country_counts"] = data["Country"].value_counts(dropna=False)
	return summary