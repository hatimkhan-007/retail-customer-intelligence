# Retail Customer Intelligence

Small, reusable preprocessing utilities for the Online Retail transaction
dataset. The preprocessing code is organized as importable functions; running
modules no longer depends on notebook globals such as `df` or `display`.

## Setup

Use Python 3.10 or newer and install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

The source workbook is expected at `data/Online Retail.xlsx`. When it is not
present, the loader falls back to `data/retail_cleaned.csv`. You can specify
any CSV or Excel input explicitly.

## Run preprocessing

From the project root:

```powershell
python -m Preprocessing.pipeline
```

To select paths, pass `--input path/to/source.xlsx --output path/to/result.csv`.
By default, the processed CSV is written to `data/retail_cleaned.csv`.

The pipeline validates required columns, removes missing/invalid and cancelled
transactions, removes duplicate rows, derives date/product/country/revenue
features, one-hot encodes grouped countries, and writes a CSV without an index.
Each step is also available as a function under `Preprocessing/` for use in
notebooks or other Python code. Customer-level aggregation, splitting,
correlation, feature ranking/scaling, outlier clipping, and class weights are
separate optional utilities; they are not automatically applied to the saved
transaction dataset.

## Tests

Run the unit tests from the project root with:

```powershell
python -m unittest discover -s tests -v
```

## Notes

- Date parsing uses day-first semantics appropriate for the source data.
- Fit scalers and choose features on training data only when building a model;
	fitting them before a train/test split can leak information.
- `KMP.py` is an independent string-search example and can be run directly.