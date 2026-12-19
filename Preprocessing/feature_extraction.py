"""Customer-level aggregation from transaction records."""

import pandas as pd


def extract_customer_features(data: pd.DataFrame) -> pd.DataFrame:
	"""Aggregate transaction rows into one row per customer."""
	required = {"CustomerID", "InvoiceNo", "Quantity", "UnitPrice", "InvoiceDate"}
	missing = required.difference(data.columns)
	if missing:
		raise ValueError(f"Missing columns required for customer features: {', '.join(sorted(missing))}")

	transactions = data.copy()
	transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"], errors="coerce")
	transactions = transactions.dropna(subset=["CustomerID", "InvoiceDate"]).copy()
	transactions["TotalAmount"] = transactions["Quantity"] * transactions["UnitPrice"]
	invoice_totals = transactions.groupby(["CustomerID", "InvoiceNo"], as_index=False)["TotalAmount"].sum()
	order_values = invoice_totals.groupby("CustomerID")["TotalAmount"].agg(
		average_order_value="mean", total_spend="sum"
	)
	customer_features = transactions.groupby("CustomerID").agg(
		invoice_count=("InvoiceNo", "nunique"),
		quantity_sum=("Quantity", "sum"),
		unit_price_mean=("UnitPrice", "mean"),
		last_purchase=("InvoiceDate", "max"),
	)
	customer_features = customer_features.join(order_values)
	reference_date = transactions["InvoiceDate"].max()
	customer_features["recency_days"] = (
		reference_date - customer_features["last_purchase"]
	).dt.days
	return customer_features.reset_index()
