from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from preprocessing import (
    make_tree_preprocessor,
    prepare_audit_data,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def cramers_v(x, y):
    table = pd.crosstab(x, y)
    n = table.values.sum()
    r, k = table.shape
    if n == 0 or min(r, k) < 2:
        return np.nan

    chi2 = chi2_contingency(table, correction=False)[0]
    return np.sqrt((chi2 / n) / (min(r, k) - 1))


def write_fairness_screening(data, audit_dir):
    corr_matrix = data.select_dtypes(include="number").corr()
    print(corr_matrix)

    cat_df = data.select_dtypes(exclude="number")
    cat_cols = cat_df.columns
    cramers = pd.DataFrame(
        [
            [cramers_v(cat_df[a], cat_df[b]) for b in cat_cols]
            for a in cat_cols
        ],
        index=cat_cols,
        columns=cat_cols,
    )
    print(cramers)

    excel_path = audit_dir / "correlation_and_cramers_v.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        corr_matrix.to_excel(writer, sheet_name="Fairness_Corr")
        cramers.to_excel(writer, sheet_name="Fairness_CramV")


def main():
    train = pd.read_csv(REPO_ROOT / "data" / "interim" / "train.csv")
    preprocessor = make_tree_preprocessor().fit(train)
    audit_dir = REPO_ROOT / "data" / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    fairness_train = prepare_audit_data(train, preprocessor)
    print(f"train: audit predictors {fairness_train.shape}")
    write_fairness_screening(fairness_train, audit_dir)


if __name__ == "__main__":
    main()
