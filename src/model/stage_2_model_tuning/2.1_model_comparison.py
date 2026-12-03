"""Tune complete pipelines on raw training data and evaluate one selected model."""

import argparse
from pathlib import Path
import sys

import warnings
from sklearn.exceptions import ConvergenceWarning
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import warnings

warnings.simplefilter("ignore")

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "src" / "stage_1_preprocessing"))
from preprocessing import (  # noqa: E402
    TARGET, make_linear_preprocessor, make_model_encoder, make_tree_preprocessor,
    validate_target,
)

SCORING = {
    "accuracy": "accuracy",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
    "balanced_accuracy": "balanced_accuracy",
}

def make_searches(n_jobs=-1):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sampler = SMOTENC(categorical_features="auto", random_state=42)
    logistic = Pipeline([
        ("preprocessing", make_linear_preprocessor()),
        ("smote", "passthrough"),
        ("encode", make_model_encoder()),
        ("classifier", LogisticRegression(max_iter=2000)),
    ])
    logistic_grid = [
        {
            "smote": ["passthrough"],
            "classifier__class_weight": [None, "balanced"],
            "classifier__C": [0.001, 0.01, 0.1, 1, 10],
        },
        {
            "smote": [sampler],
            "smote__sampling_strategy": [0.5, 0.75],
            "classifier__class_weight": [None],
            "classifier__C": [0.001, 0.01, 0.1, 1, 10],
        },
    ]

    models = {
        "Logistic regression": (logistic, logistic_grid),
        "Decision tree": (
            DecisionTreeClassifier(random_state=32),
            {"classifier__max_depth": [5, None], "classifier__min_samples_leaf": [1, 4],
             "classifier__class_weight": [None, "balanced"]},
        ),
        "Random forest": (
            RandomForestClassifier(random_state=32, n_jobs=1),
            {"classifier__n_estimators": [100, 200], "classifier__max_depth": [5, None]},
        ),
        "XGBoost": (
            XGBClassifier(random_state=32, n_jobs=1),
            {"classifier__n_estimators": [100, 200], "classifier__max_depth": [3, 5]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=32),
            {"classifier__n_estimators": [100, 200], "classifier__max_depth": [3, 5]},
        ),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=32),
            {"classifier__max_iter": [100, 200], "classifier__max_depth": [3, 5]},
        ),
    }

    searches = {}
    for name, (estimator, grid) in models.items():
        if name != "Logistic regression":
            estimator = Pipeline([
                ("preprocessing", make_tree_preprocessor()),
                ("smote", "passthrough"),
                ("encode", make_model_encoder()),
                ("classifier", estimator),
            ])
        searches[name] = GridSearchCV(
            estimator, grid, scoring=SCORING, refit="accuracy", cv=cv,
            n_jobs=n_jobs, error_score="raise", return_train_score=False,
        )
    return searches


def evaluate(estimator, X, y, threshold=0.35):
    probabilities = estimator.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, predictions),
        "roc_auc": roc_auc_score(y, probabilities),
        "recall": recall_score(y, predictions),
        "precision": precision_score(y, predictions),
        "f1": f1_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "true_negatives": tn, "false_positives": fp,
        "false_negatives": fn, "true_positives": tp,
        "threshold": threshold,
    }


def export_explanations(searches, names, X, y, output_dir):
    """Produce training-data inspection outputs, not held-out performance estimates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    sample = X.sample(n=min(1000, len(X)), random_state=42).drop(columns="application_id", errors="ignore")
    sample_y = y.loc[sample.index]
    plot_dir = output_dir / "feature_importance"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        model = searches[name].best_estimator_
        transformed = pd.DataFrame(
            model[:-1].transform(sample),
            columns=model.named_steps["encode"].get_feature_names_out(),
            index=sample.index,
        ).astype(float)
        importance = permutation_importance(
            model.named_steps["classifier"], transformed.to_numpy(), sample_y,
            scoring="roc_auc", n_repeats=5, random_state=42,
        )
        scores = pd.DataFrame({
            "feature": transformed.columns,
            "mean_auc_decrease": importance.importances_mean,
            "std": importance.importances_std,
        }).sort_values("mean_auc_decrease", ascending=False)
        filename = name.lower().replace(" ", "_")
        scores.to_csv(plot_dir / f"{filename}.csv", index=False)
        top = scores.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(top["feature"], top["mean_auc_decrease"], xerr=top["std"])
        ax.set_xlabel("Training-sample mean decrease in ROC AUC")
        ax.set_title(f"{name}: permutation importance")
        fig.tight_layout()
        fig.savefig(plot_dir / f"{filename}.png", dpi=150)
        plt.close(fig)

    if "Logistic regression" in names:
        model = searches["Logistic regression"].best_estimator_
        transformed = model[:-1].transform(sample)
        feature_names = model.named_steps["encode"].get_feature_names_out()
        transformed = pd.DataFrame(transformed, columns=feature_names, index=sample.index).astype(float)
        background = transformed.sample(n=min(100, len(transformed)), random_state=42)
        values = shap.Explainer(model.named_steps["classifier"], background)(transformed)
        shap.summary_plot(values, transformed, show=False)
        plt.tight_layout()
        plt.savefig(plot_dir / "logistic_regression_shap.png", dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "data" / "processed")
    parser.add_argument("--models", nargs="+", choices=list(make_searches(n_jobs=1)))
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--skip-test", action="store_true", help="Run CV only; do not read the test set")
    parser.add_argument("--explain", action="store_true", help="Export training-sample permutation and SHAP plots")
    parser.add_argument("--ratio-features", action="store_true", help="Include ratio features in preprocessing")
    args = parser.parse_args()

    threshold = float(input("Enter threshold value: "))

    train = pd.read_csv(REPO_ROOT / "data" / "interim" / "train.csv")
    validate_target(train)
    X = train.drop(columns=[TARGET])
    y = train[TARGET]
    searches = make_searches(n_jobs=args.n_jobs)
    for search in searches.values():
        search.estimator.set_params(preprocessing__ratio_features=args.ratio_features)
    names = args.models or list(searches)
    summaries = []
    candidates = []
    for name in names:
        search = searches[name]
        print(f"Evaluating baseline {name}...", flush=True)
        baseline = clone(search.estimator)
        scores = cross_validate(
            baseline, X, y, scoring=SCORING, cv=search.cv,
            n_jobs=args.n_jobs, error_score="raise",
        )
        baseline_result = {"model": name, "result_type": "Baseline", "best_params": None}
        baseline_result.update({metric: scores[f"test_{metric}"].mean() for metric in SCORING})
        summaries.append(baseline_result)

        print(f"Tuning {name}...", flush=True)
        search.fit(X, y)
        result = pd.DataFrame(search.cv_results_)
        result.insert(0, "model", name)
        candidates.append(result)
        best = {"model": name, "result_type": "Tuned", "best_params": str(search.best_params_)}
        best.update({metric: result.loc[search.best_index_, f"mean_test_{metric}"] for metric in SCORING})
        summaries.append(best)

        difference = {"model": name, "result_type": "Difference"}
        difference.update({metric: best[metric] - baseline_result[metric] for metric in SCORING})
        summaries.append(difference)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(candidates, ignore_index=True).to_csv(args.output_dir / "cv_results.csv", index=False)
    summary = pd.DataFrame(summaries)[[
        "model", "result_type", "accuracy", "precision", "f1", "recall", "roc_auc",
        "balanced_accuracy", "best_params",
    ]].sort_values("accuracy", ascending=False)
    summary.to_csv(args.output_dir / "model_comparison.csv", index=False)
    print(summary.to_string(index=False))

    if args.explain:
        export_explanations(searches, names, X, y, args.output_dir)

    if not args.skip_test:
        selected = summary.iloc[0]
        selected_model = selected["model"]
        if selected["result_type"] == "Baseline":
            estimator = clone(searches[selected_model].estimator).fit(X, y)
        else:
            estimator = clone(searches[selected_model].best_estimator_).fit(X, y)
        test = pd.read_csv(REPO_ROOT / "data" / "interim" / "test.csv")
        validate_target(test)
        metrics = evaluate(estimator, test.drop(columns=[TARGET]), test[TARGET], threshold=threshold)
        print(metrics)
        estimator = searches[selected_model].best_estimator_
        test = pd.read_csv(REPO_ROOT / "data" / "interim" / "test.csv")
        validate_target(test)
        metrics = evaluate(estimator, test.drop(columns=[TARGET]), test[TARGET], threshold=threshold)
        pd.DataFrame([{"model": selected_model, "result_type": selected["result_type"], **metrics}]).to_csv(
            args.output_dir / "selected_model_test_metrics.csv", index=False
        )
        formatted_metrics = "\n".join(f"{k}: {v}" for k, v in metrics.items())
        print(f"Final test evaluation for {selected['result_type']} {selected_model}:\n{formatted_metrics}")

if __name__ == "__main__":
    main()
