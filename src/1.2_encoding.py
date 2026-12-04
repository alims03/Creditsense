"""Export inspection-only audit data; modelling starts from raw training rows."""

from pathlib import Path

import pandas as pd

from preprocessing import AUDIT_COLUMNS, make_tree_preprocessor, prepare_audit_data, validate_target

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    train = pd.read_csv(REPO_ROOT / "data" / "interim" / "train.csv")
    test = pd.read_csv(REPO_ROOT / "data" / "interim" / "test.csv")
    preprocessor = make_tree_preprocessor().fit(train)
    audit_dir = REPO_ROOT / "data" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    for name, data in [("train", train), ("test", test)]:
        validate_target(data)
        fairness = prepare_audit_data(data, preprocessor)
        fairness.to_csv(audit_dir / f"preprocessed_fairness_{name}.csv", index=False)
        data[AUDIT_COLUMNS].to_csv(audit_dir / f"protected_attribute_audit_{name}.csv", index=False)
        print(f"{name}: audit predictors {fairness.shape}")


if __name__ == "__main__":
    main()
