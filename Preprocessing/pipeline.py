"""End-to-end command-line preprocessing pipeline."""

import argparse
from pathlib import Path

from Preprocessing.data import load_data, save_data
from Preprocessing.data_cleaning import clean_data
from Preprocessing.encoding import encode_country
from Preprocessing.feature_engineering import engineer_features
from Preprocessing.removing_duplicates import remove_duplicates


def preprocess(input_path: str | Path | None = None, output_path: str | Path | None = None) -> Path:
    """Load, clean, deduplicate, engineer, encode, and save retail data."""
    data = load_data(input_path)
    data = clean_data(data)
    data = remove_duplicates(data)
    data = engineer_features(data)
    data = encode_country(data)
    return save_data(data, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="CSV or Excel source (defaults to project data)")
    parser.add_argument("--output", type=Path, help="Output CSV (defaults to data/retail_cleaned.csv)")
    args = parser.parse_args()
    destination = preprocess(args.input, args.output)
    print(f"Preprocessed dataset saved to {destination}")


if __name__ == "__main__":
    main()
