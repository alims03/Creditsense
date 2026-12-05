"""Fit and evaluate a gradient boosting model with fixed parameters."""

import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from imblearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from preprocessing import (  # noqa: E402
    TARGET,
    make_model_encoder,
    make_tree_preprocessor,
    validate_target,
)

BEST_PARAMS = {
    "classifier__max_depth": 3,
    "classifier__n_estimators": 200,
}


def make_model(ratio_features=False):
    pipeline = Pipeline([
        ("preprocessing", make_tree_preprocessor()),
        ("smote", "passthrough"),
        ("encode", make_model_encoder()),
        ("classifier", GradientBoostingClassifier(random_state=32)),
    ])
    pipeline.set_params(preprocessing__ratio_features=ratio_features)
    pipeline.set_params(**BEST_PARAMS)
    return pipeline


def evaluate(estimator, X, y, threshold):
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
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "threshold": threshold,
    }


def append_csv(dataframe, path):
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path)
        columns = list(existing.columns)
        columns.extend(column for column in dataframe.columns if column not in columns)
        if columns != list(dataframe.columns):
            pd.concat([existing, dataframe], ignore_index=True).reindex(
                columns=columns
            ).to_csv(path, index=False)
            return

    dataframe.to_csv(
        path,
        mode="a",
        header=not path.exists() or path.stat().st_size == 0,
        index=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "processed" / "gradient_boosting",
    )
    parser.add_argument("--threshold", type=float, default=0.33)
    parser.add_argument("--skip-test", action="store_true", help="Do not evaluate on the test set")
    parser.add_argument(
        "--ratio-features",
        action="store_true",
        default=True,
        help="Include ratio features in preprocessing",
    )
    parser.add_argument(
        "--no-ratio-features",
        action="store_false",
        dest="ratio_features",
        help="Disable ratio features in preprocessing",
    )
    args = parser.parse_args()

    train = pd.read_csv(REPO_ROOT / "data" / "interim" / "train.csv")
    validate_target(train)
    X = train.drop(columns=[TARGET])
    y = train[TARGET]

    model = make_model(ratio_features=args.ratio_features)
    model.fit(X, y)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.output_dir / "gradient_boosting_model.joblib")

    reported_metrics = {"best_params": BEST_PARAMS}

    if not args.skip_test:
        test = pd.read_csv(REPO_ROOT / "data" / "interim" / "test.csv")
        validate_target(test)
        metrics = evaluate(
            model,
            test.drop(columns=[TARGET]),
            test[TARGET],
            threshold=args.threshold,
        )
        append_csv(
            pd.DataFrame([{
                "model": "Gradient Boosting",
                "best_params": str(BEST_PARAMS),
                **metrics,
            }]),
            args.output_dir / "gradient_boosting_test_metrics.csv",
        )
        reported_metrics.update(metrics)

    formatted_metrics = "\n".join(f"{k}: {v}" for k, v in reported_metrics.items())
    result_title = (
        "Final test evaluation for Gradient Boosting"
        if not args.skip_test
        else "Fitted Gradient Boosting model"
    )
    print(f"{result_title}:\n{formatted_metrics}")
    print(f"Saved model and results to {args.output_dir}")


if __name__ == "__main__":
    main()
