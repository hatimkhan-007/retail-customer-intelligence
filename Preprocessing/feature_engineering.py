"""Feature creation for transaction-level retail data."""

import pandas as pd


def engineer_features(data: pd.DataFrame, top_country_count: int = 5) -> pd.DataFrame:
    """Create calendar, description-frequency, country, and revenue features."""
    required = {"InvoiceDate", "Description", "Country", "Quantity", "UnitPrice"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {', '.join(sorted(missing))}")
    if top_country_count < 1:
        raise ValueError("top_country_count must be at least 1")

    features = data.copy()
    derived_columns = {
        "DATE",
        "DAY",
        "MONTH",
        "YEAR",
        "DAY_OF_WEEK",
        "HOUR",
        "Description_Frequency",
        "Country_Grouped",
        "TotalAmount",
    }
    stale_country_columns = [
        column for column in features.columns if column.startswith("Country_Grouped_")
    ]
    features = features.drop(columns=[*derived_columns, *stale_country_columns], errors="ignore")
    features["InvoiceDate"] = pd.to_datetime(
        features["InvoiceDate"], errors="coerce", format="mixed", dayfirst=True
    )
    features = features.dropna(subset=["InvoiceDate"]).copy()
    date = features["InvoiceDate"]
    features["DATE"] = date.dt.strftime("%Y-%m-%d")
    features["DAY"] = date.dt.day
    features["MONTH"] = date.dt.month
    features["YEAR"] = date.dt.year
    features["DAY_OF_WEEK"] = date.dt.day_of_week
    features["HOUR"] = date.dt.hour

    features["Description"] = features["Description"].astype("string").str.strip().str.lower()
    description_frequency = features["Description"].value_counts(dropna=False)
    features["Description_Frequency"] = features["Description"].map(description_frequency)

    countries = features["Country"].astype("string").fillna("Unknown")
    top_countries = countries.value_counts().head(top_country_count).index
    features["Country_Grouped"] = countries.where(countries.isin(top_countries), "Others")
    features["TotalAmount"] = features["Quantity"] * features["UnitPrice"]
    return features.reset_index(drop=True)