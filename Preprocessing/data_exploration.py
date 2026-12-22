import pandas as pd


def explore_data(data: pd.DataFrame) -> dict[str, object]:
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

explore_data.__doc__ = """Explores the given DataFrame and returns a summary of its characteristics.
Parameters:
	data (pd.DataFrame): The DataFrame to explore.
Returns:
	dict[str, object]: A dictionary containing the following keys:
		- "shape": The shape of the DataFrame (number of rows and columns).
		- "dtypes": The data types of each column.
		- "missing_values": The count of missing values for each column, sorted in descending order.
		- "duplicate_rows": The number of duplicate rows in the DataFrame.
		- "describe": A summary of statistics for each column, including count, mean, std, min, 25%, 50%, 75%, and max.
		- "country_counts" (optional): The counts of unique values in the 'Country' column, if it exists in the DataFrame.
		"""