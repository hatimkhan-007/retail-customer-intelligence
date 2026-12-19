"""Focused tests for the reusable preprocessing pipeline."""

import unittest

import pandas as pd

from KMP import kmp_search
from Preprocessing.correlation import correlation_matrix
from Preprocessing.data_cleaning import clean_data
from Preprocessing.data_splitting import split_data
from Preprocessing.encoding import encode_country
from Preprocessing.feature_extraction import extract_customer_features
from Preprocessing.feature_engineering import engineer_features
from Preprocessing.feature_selection import rank_features
from Preprocessing.features_scaling import scale_features
from Preprocessing.imbalanced_data import class_weights
from Preprocessing.outliers import clip_outliers_iqr
from Preprocessing.removing_duplicates import remove_duplicates


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = pd.DataFrame(
            {
                "InvoiceNo": ["536365", "C536366", "536367", "536365"],
                "StockCode": ["A", "B", "C", "A"],
                "Description": [" Product ", "Cancelled", "Other", " Product "],
                "Quantity": [2, 1, -1, 2],
                "InvoiceDate": [
                    "01/12/2010 08:26",
                    "01/12/2010 08:26",
                    "02/12/2010 09:00",
                    "01/12/2010 08:26",
                ],
                "UnitPrice": [3.0, 3.0, 3.0, 3.0],
                "CustomerID": [17850, 17850, 17851, 17850],
                "Country": ["United Kingdom", "United Kingdom", "France", "United Kingdom"],
            }
        )

    def test_clean_data_filters_invalid_rows_without_mutating_input(self) -> None:
        result = clean_data(self.data)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["CustomerID"].tolist(), ["17850", "17850"])
        self.assertEqual(len(self.data), 4)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["InvoiceDate"]))

    def test_duplicate_removal_and_feature_engineering(self) -> None:
        cleaned = remove_duplicates(clean_data(self.data))
        result = engineer_features(cleaned)
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "TotalAmount"], 6.0)
        self.assertEqual(result.loc[0, "DATE"], "2010-12-01")
        self.assertEqual(result.loc[0, "Description"], "product")

    def test_country_encoding_rejects_missing_column(self) -> None:
        with self.assertRaises(ValueError):
            encode_country(pd.DataFrame({"Country": ["France"]}))

    def test_kmp_returns_overlapping_matches_and_empty_pattern_boundaries(self) -> None:
        self.assertEqual(kmp_search("aaaa", "aa"), [0, 1, 2])
        self.assertEqual(kmp_search("abc", ""), [0, 1, 2, 3])

    def test_numeric_utilities(self) -> None:
        frame = pd.DataFrame({"feature": [1.0, 2.0, 3.0, 100.0], "target": [0, 0, 1, 1]})
        scaled, _ = scale_features(frame, ["feature"])
        self.assertAlmostEqual(float(scaled["feature"].mean()), 0.0)
        self.assertEqual(rank_features(frame, "target").index.tolist(), ["feature"])
        self.assertIn("feature", correlation_matrix(frame).columns)
        clipped = clip_outliers_iqr(frame, ["feature"])
        self.assertLess(float(clipped["feature"].max()), 100.0)
        self.assertAlmostEqual(class_weights(["a", "a", "b"])["b"], 1.5)

    def test_customer_features_and_stratified_split(self) -> None:
        transactions = clean_data(self.data.iloc[[0, 3]].assign(InvoiceNo=["A", "B"]))
        customer_features = extract_customer_features(transactions)
        self.assertEqual(customer_features.loc[0, "invoice_count"], 2)
        self.assertEqual(customer_features.loc[0, "total_spend"], 12.0)

        labeled = pd.DataFrame({"feature": range(20), "label": [0] * 10 + [1] * 10})
        _, _, _, y_test = split_data(labeled, "label", stratify=True)
        self.assertEqual(int(y_test.value_counts().loc[0]), int(y_test.value_counts().loc[1]))


if __name__ == "__main__":
    unittest.main()