"""Dataset input and output helpers."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DATA = PROJECT_ROOT / "data" / "Online Retail.xlsx"
DEFAULT_CLEANED_DATA = PROJECT_ROOT / "data" / "retail_cleaned.csv"


def load_data(path: str | Path | None = None) -> pd.DataFrame:
	"""Load a CSV or Excel dataset, preferring the raw workbook by default.

	If the workbook is unavailable, the checked-in cleaned CSV is used as a
	convenient fallback. An explicit path never silently falls back.
	"""
	if path is None:
		source = DEFAULT_RAW_DATA if DEFAULT_RAW_DATA.exists() else DEFAULT_CLEANED_DATA
	else:
		source = Path(path).expanduser().resolve()

	if not source.is_file():
		raise FileNotFoundError(f"Dataset not found: {source}")

	suffix = source.suffix.lower()
	if suffix == ".csv":
		return pd.read_csv(source)
	if suffix in {".xls", ".xlsx", ".xlsm"}:
		return pd.read_excel(source)
	raise ValueError(f"Unsupported dataset format {suffix!r}; use CSV or Excel.")


def save_data(data: pd.DataFrame, path: str | Path | None = None) -> Path:
	"""Save a DataFrame as a CSV without an index and return its path."""
	destination = Path(path) if path is not None else DEFAULT_CLEANED_DATA
	destination = destination.expanduser().resolve()
	destination.parent.mkdir(parents=True, exist_ok=True)
	data.to_csv(destination, index=False)
	return destination