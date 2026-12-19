"""Duplicate-row removal helper."""

import pandas as pd


def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
	"""Return a copy with duplicate records removed and index reset."""
	return data.drop_duplicates().reset_index(drop=True)