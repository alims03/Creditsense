import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocessing import (
    AUDIT_ONLY_CATEGORICAL_COLUMNS,
    BINARY_COLUMNS,
    CREDIT_HISTORY_MAPPING,
    NOMINAL_COLUMNS,
    NUMERIC_COLUMNS,
    CreditPreprocessor,
    make_model_encoder,
)


EXCLUDED = [
    "sex", "marital_status", "residency_status", "application_channel",
    "region", "loan_purpose", "has_guarantor", "checking_account_status",
]


class ModelExclusionTests(unittest.TestCase):
    def setUp(self):
        data = {column: [100.0 + i for i in range(8)] for column in NUMERIC_COLUMNS}
        data.update({column: ["category_a"] * 8 for column in NOMINAL_COLUMNS})
        data.update({column: ["Yes", "No"] * 4 for column in BINARY_COLUMNS})
        data.update({column: ["category_a"] * 8 for column in AUDIT_ONLY_CATEGORICAL_COLUMNS})
        data["credit_history"] = [next(iter(CREDIT_HISTORY_MAPPING))] * 8
        self.X = pd.DataFrame(data)
        self.X.loc[0, EXCLUDED] = None
        self.y = pd.Series([0, 1] * 4)

    def test_excluded_columns_and_missing_indicators_are_audit_only(self):
        for scale_numeric, ratio_features in [(False, False), (True, False), (False, True)]:
            with self.subTest(scale_numeric=scale_numeric, ratio_features=ratio_features):
                preprocessor = CreditPreprocessor(
                    scale_numeric=scale_numeric, ratio_features=ratio_features
                ).fit(self.X)
                features = preprocessor.transform(self.X)
                audit = preprocessor.transform_fairness(self.X)
                for column in EXCLUDED:
                    self.assertNotIn(column, features.columns)
                    self.assertNotIn(f"{column}_missing", features.columns)
                    self.assertIn(column, audit.columns)
                    self.assertIn(f"{column}_missing", audit.columns)
                self.assertIn("age_years", features.columns)
                self.assertIn("housing_status", features.columns)
                make_model_encoder().fit_transform(features)

    def test_predictions_do_not_depend_on_excluded_values(self):
        model = Pipeline([
            ("preprocessing", CreditPreprocessor()),
            ("encode", make_model_encoder()),
            ("classifier", GradientBoostingClassifier(random_state=42)),
        ]).fit(self.X, self.y)
        changed = self.X.copy()
        for column in EXCLUDED:
            changed[column] = "No" if column == "has_guarantor" else "new_category"
        np.testing.assert_allclose(model.predict_proba(self.X), model.predict_proba(changed))


if __name__ == "__main__":
    unittest.main()
