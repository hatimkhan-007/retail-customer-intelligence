"""Validation and cleaning for the Online Retail transaction data."""

import pandas as pd

REQUIRED_COLUMNS = {
	"InvoiceNo",
	"StockCode",
	"Description",
	"Quantity",
	"InvoiceDate",
	"UnitPrice",
	"CustomerID",
	"Country",
}


def clean_data(data: pd.DataFrame) -> pd.DataFrame:
	"""Return valid, non-cancelled retail transactions without mutating input."""
	missing_columns = REQUIRED_COLUMNS.difference(data.columns)
	if missing_columns:
		missing = ", ".join(sorted(missing_columns))
		raise ValueError(f"Dataset is missing required columns: {missing}")

	cleaned = data.copy()
	cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype("string").str.strip()
	cleaned["CustomerID"] = pd.to_numeric(cleaned["CustomerID"], errors="coerce")
	cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
	cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
	cleaned["InvoiceDate"] = pd.to_datetime(
		cleaned["InvoiceDate"], errors="coerce", format="mixed", dayfirst=True
	)

	cleaned = cleaned.dropna(
		subset=["InvoiceNo", "CustomerID", "Description", "InvoiceDate", "Quantity", "UnitPrice"]
	)
	cleaned = cleaned.loc[
		~cleaned["InvoiceNo"].str.upper().str.startswith("C", na=False)
		& cleaned["Quantity"].gt(0)
		& cleaned["UnitPrice"].gt(0)
		& cleaned["CustomerID"].mod(1).eq(0)
	].copy()

	cleaned["CustomerID"] = cleaned["CustomerID"].astype("int64").astype("string")
	cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype("string")
	cleaned["Description"] = cleaned["Description"].astype("string").str.strip()
	return cleaned.reset_index(drop=True)


def cleaning_summary(data: pd.DataFrame) -> dict[str, int]:
	"""Return basic quality counts suitable for logging or reporting."""
	summary = {
		"rows": len(data),
		"duplicate_rows": int(data.duplicated().sum()),
		"missing_cells": int(data.isna().sum().sum()),
	}
	if "Quantity" in data:
		summary["invalid_quantities"] = int(data["Quantity"].le(0).sum())
	if "UnitPrice" in data:
		summary["invalid_prices"] = int(data["UnitPrice"].le(0).sum())
	return summary