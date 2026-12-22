"""Validation and cleaning for the Online Retail transaction data."""

import pandas as pd

REQUIRED_COLUMNS = {
	"InvoiceNo",
	"StockCode",
	"Description",
	"Quantity",
	"InvoiceDate",
	"UnitPrice",
	"Country",
}

def clean_data(data: pd.DataFrame) -> pd.DataFrame:
	missing_columns = REQUIRED_COLUMNS.difference(data.columns)
	if missing_columns:
		missing = ", ".join(sorted(missing_columns))
		raise ValueError(f"Dataset is missing required columns: {missing}")
	cleaned = data.copy()
	cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype("string").str.strip()
	cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
	cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
	cleaned["InvoiceDate"] = pd.to_datetime(
		cleaned["InvoiceDate"], errors="coerce", format="mixed", dayfirst=True
	)
	cleaned["Description"] = cleaned["Description"].astype("string").str.strip()
	if "CustomerID" in cleaned.columns:
		cleaned = cleaned.drop(columns=["CustomerID"])
	cleaned = cleaned.dropna(
		subset=[
			"InvoiceNo",
				"Description",
				"Quantity",
				"InvoiceDate",
				"UnitPrice"
			])
	cleaned = cleaned.loc[
			~cleaned["InvoiceNo"].str.upper().str.startswith("C", na=False)
			& cleaned["Quantity"].gt(0)
			& cleaned["UnitPrice"].gt(0)
			& cleaned["InvoiceNo"].ne("")
			& cleaned["Description"].ne("")
		].copy()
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

if __name__ == "__main__":
	df = pd.read_excel("../data/Online Retail.xlsx")
	cleaned_df = clean_data(df)
	duplicates = cleaned_df[cleaned_df.duplicated(keep=False)]
	print("Total duplicate records:", len(duplicates))
	print(duplicates.head(20).to_string())


""" I have to check the duplicate records in the cleaned data. The code reads the Online Retail dataset, cleans it using the clean_data function, and then identifies and prints the total number of duplicate records along with the first 20 duplicate records. This helps in understanding the quality of the cleaned data and ensures that any duplicates are accounted for before further analysis. """
