import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
from preprocessing import (  # noqa: E402
    CreditPreprocessor, NOMINAL_COLUMNS, TARGET, make_linear_preprocessor,
    make_tree_preprocessor, prepare_audit_data,
)

spec = importlib.util.spec_from_file_location(
    "model_comparison", ROOT / "src" / "model" / "2.1_base" / "2.1_baseline_model_comparison.py"
)
model_comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_comparison)


class TrackingPreprocessor(CreditPreprocessor):
    fit_indices = []

    def fit(self, X, y=None):
        self.fit_indices.append(frozenset(X.index))
        return super().fit(X, y)


class TrackingSMOTENC(SMOTENC):
    fit_indices = []

    def _fit_resample(self, X, y):
        self.fit_indices.append(frozenset(X.index))
        return super()._fit_resample(X, y)


class CreditPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv(ROOT / "data" / "interim" / "train.csv")

    def test_domain_rules_and_training_statistics(self):
        train = self.data.iloc[:150].copy()
        train.loc[train.index[:3], "years_at_current_address"] = [2.0, 4.0, np.nan]
        train.loc[train.index[:3], "has_savings_account"] = ["Yes", "Yes", "Yes"]
        train.loc[train.index[:3], "savings_balance_gbp"] = [100.0, 300.0, np.nan]
        fit = make_tree_preprocessor().fit(train)
        validation = train.iloc[:4].copy()
        validation.loc[validation.index[0], "savings_balance_gbp"] = np.nan
        validation.loc[validation.index[1], "has_savings_account"] = "No"
        validation.loc[validation.index[1], "savings_balance_gbp"] = 0
        validation.loc[validation.index[1], "existing_debt_gbp"] = 0
        prepared = fit.transform(validation)
        self.assertEqual(prepared.iloc[0]["savings_balance_gbp"], fit.savings_median_)
        self.assertEqual(prepared.iloc[1]["savings_balance_gbp"], 0)
        self.assertEqual(prepared.iloc[1]["existing_debt_gbp"], 0)
        self.assertEqual(prepared.iloc[0]["savings_balance_gbp_missing"], 1)
        self.assertNotIn("application_id", prepared)
        self.assertNotIn(TARGET, prepared)
        self.assertNotIn("sex", prepared)
        audit = prepare_audit_data(validation, fit)
        self.assertIn("sex", audit)
        self.assertNotIn(TARGET, audit)
        self.assertEqual(audit.iloc[2]["years_at_current_address"], fit.fill_values_["years_at_current_address"])

    def test_validation_and_optional_features(self):
        data = self.data.iloc[:100].copy()
        preprocessor = make_linear_preprocessor(affordability_features=True).fit(data)
        prepared = preprocessor.transform(data)
        self.assertIn("monthly_disposable_income_gbp", prepared)
        np.testing.assert_allclose(prepared["annual_income_gbp"].mean(), 0, atol=1e-10)
        self.assertTrue(all(isinstance(prepared[c].dtype, pd.CategoricalDtype) for c in NOMINAL_COLUMNS))
        bad = data.copy()
        bad.loc[bad.index[0], "credit_history"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Unmapped values"):
            preprocessor.transform(bad)
        bad = data.drop(columns=["region"])
        with self.assertRaisesRegex(ValueError, "Unexpected input schema"):
            preprocessor.transform(bad)
        bad = data.copy()
        bad.loc[bad.index[0], ["has_savings_account", "savings_balance_gbp"]] = ["No", np.nan]
        with self.assertRaisesRegex(ValueError, "Missing savings balances"):
            preprocessor.transform(bad)

    def test_five_fold_search_fits_preprocessing_and_sampler_only_on_training_folds(self):
        data = self.data.iloc[:250]
        X = data.drop(columns=TARGET)
        y = data[TARGET]
        search = model_comparison.make_searches(n_jobs=1)["Logistic regression"]
        search.estimator.set_params(preprocessing=TrackingPreprocessor(scale_numeric=True))
        search.param_grid = [{
            "smote": [TrackingSMOTENC(categorical_features="auto", random_state=42)],
            "smote__sampling_strategy": [0.5],
            "classifier__C": [1],
            "classifier__class_weight": [None],
        }]
        search.refit = False
        TrackingPreprocessor.fit_indices = []
        TrackingSMOTENC.fit_indices = []
        search.fit(X, y)
        expected = [frozenset(X.iloc[train].index) for train, _ in search.cv.split(X, y)]
        self.assertEqual(TrackingPreprocessor.fit_indices, expected)
        self.assertEqual(TrackingSMOTENC.fit_indices, expected)
        for metric in model_comparison.SCORING:
            self.assertTrue(np.isfinite(search.cv_results_[f"mean_test_{metric}"][0]))

    def test_logistic_grid_does_not_combine_smote_and_class_weights(self):
        search = model_comparison.make_searches(n_jobs=1)["Logistic regression"]
        from sklearn.model_selection import ParameterGrid
        candidates = list(ParameterGrid(search.param_grid))
        self.assertEqual(len(candidates), 20)
        self.assertEqual(search.refit, "accuracy")
        for params in candidates:
            if params["smote"] != "passthrough":
                self.assertIsNone(params["classifier__class_weight"])
        clone(search.estimator)

    def test_baseline_and_tuned_results_share_csv_and_use_training_folds(self):
        data = self.data.iloc[:250].copy()
        search = model_comparison.make_searches(n_jobs=1)["Logistic regression"]
        search.estimator.set_params(preprocessing=TrackingPreprocessor(scale_numeric=True))
        search.param_grid = [{
            "smote": ["passthrough"], "classifier__C": [0.001, 0.1],
            "classifier__class_weight": [None],
        }]
        TrackingPreprocessor.fit_indices = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            interim = root / "data" / "interim"
            interim.mkdir(parents=True)
            data.to_csv(interim / "train.csv", index=False)
            output = root / "output"
            with (
                patch.object(model_comparison, "REPO_ROOT", root),
                patch.object(model_comparison, "make_searches", return_value={"Logistic regression": search}),
                patch.object(sys, "argv", ["model", "--skip-test", "--n-jobs", "1",
                                           "--output-dir", str(output)]),
            ):
                model_comparison.main()
            results = pd.read_csv(output / "model_comparison.csv")
            self.assertEqual(results.columns.tolist(), [
                "model", "result_type", "accuracy", "precision", "f1",
                "roc_auc", "balanced_accuracy", "best_params",
            ])
            self.assertTrue(results["accuracy"].is_monotonic_decreasing)
            results = results.set_index("result_type")
            self.assertEqual(set(results.index), {"Baseline", "Tuned"})
            self.assertTrue(pd.isna(results.loc["Baseline", "best_params"]))
            self.assertIn("classifier__C", results.loc["Tuned", "best_params"])
            self.assertTrue(np.isfinite(results[["accuracy", "precision", "f1", "roc_auc", "balanced_accuracy"]]).all().all())
            self.assertEqual(search.best_index_, np.argmax(search.cv_results_["mean_test_accuracy"]))
            expected = [
                frozenset(data.iloc[train].index)
                for train, _ in search.cv.split(data.drop(columns=TARGET), data[TARGET])
            ]
            self.assertEqual(TrackingPreprocessor.fit_indices[:5], expected)
            self.assertEqual(TrackingPreprocessor.fit_indices[5:10], expected)
            self.assertFalse((output / "selected_model_test_metrics.csv").exists())

    def test_selected_baseline_or_tuned_model_is_evaluated(self):
        data = self.data.iloc[:250]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            interim = root / "data" / "interim"
            interim.mkdir(parents=True)
            data.to_csv(interim / "train.csv", index=False)
            self.data.iloc[250:300].to_csv(interim / "test.csv", index=False)
            for kind, baseline_score in [("Baseline", 1.0), ("Tuned", 0.0)]:
                with self.subTest(selected=kind):
                    search = model_comparison.make_searches(n_jobs=1)["Logistic regression"]
                    search.param_grid = [{
                        "smote": ["passthrough"], "classifier__C": [0.1],
                        "classifier__class_weight": [None],
                    }]
                    scores = {f"test_{metric}": np.full(5, baseline_score)
                              for metric in model_comparison.SCORING}
                    scores["test_precision"] = np.full(5, 1.0 - baseline_score)
                    output = root / kind
                    with (
                        patch.object(model_comparison, "REPO_ROOT", root),
                        patch.object(model_comparison, "make_searches", return_value={"Logistic regression": search}),
                        patch.object(model_comparison, "cross_validate", return_value=scores),
                        patch.object(sys, "argv", ["model", "--n-jobs", "1",
                                                   "--output-dir", str(output)]),
                    ):
                        model_comparison.main()
                    result = pd.read_csv(output / "selected_model_test_metrics.csv")
                    self.assertEqual(result.loc[0, "result_type"], kind)
                    self.assertTrue(np.isfinite(result.loc[0, "accuracy"]))

    def test_all_model_pipelines_fit_raw_rows(self):
        data = self.data.iloc[:150]
        X = data.drop(columns=TARGET)
        y = data[TARGET]
        for name, search in model_comparison.make_searches(n_jobs=1).items():
            with self.subTest(model=name):
                pipeline = clone(search.estimator)
                if "n_estimators" in pipeline.named_steps["classifier"].get_params():
                    pipeline.set_params(classifier__n_estimators=3)
                pipeline.fit(X, y)
                probabilities = pipeline.predict_proba(X.iloc[:5])
                self.assertEqual(probabilities.shape, (5, 2))
                self.assertTrue(np.isfinite(probabilities).all())
                metrics = model_comparison.evaluate(pipeline, X, y)
                self.assertEqual(
                    sum(metrics[key] for key in
                        ("true_negatives", "false_positives", "false_negatives", "true_positives")),
                    len(X),
                )
                if name != "Logistic regression":
                    search.estimator = pipeline
                    search.param_grid = {}
                    search.fit(X, y)
                    self.assertTrue(np.isfinite(search.best_score_))

    def test_explanation_export_handles_savings_missingness(self):
        data = self.data.iloc[:150]
        X = data.drop(columns=TARGET)
        y = data[TARGET]
        search = model_comparison.make_searches(n_jobs=1)["Logistic regression"]
        search.param_grid = [{
            "smote": ["passthrough"], "classifier__C": [1],
            "classifier__class_weight": [None],
        }]
        search.fit(X, y)
        with tempfile.TemporaryDirectory() as output:
            model_comparison.export_explanations(
                {"Logistic regression": search}, ["Logistic regression"], X, y, Path(output)
            )
            self.assertTrue((Path(output) / "feature_importance" / "logistic_regression_shap.png").exists())


if __name__ == "__main__":
    unittest.main()
