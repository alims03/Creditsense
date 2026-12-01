import pandas as pd
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
TRAIN_CSV_PATH = REPO_ROOT / "data" / "interim"/"train.csv"
train_df = pd.read_csv(TRAIN_CSV_PATH)

debt_to_income_ratio = train_df["existing_debt_gbp"] / train_df["annual_income_gbp"]
train_df["debt_to_income_ratio"] = debt_to_income_ratio
train_df.drop(columns=["existing_debt_gbp", "annual_income_gbp"], inplace=True)

affordable_ratio = train_df["monthly_expenses_gbp"] / train_df["loan_amount_gbp"]
train_df["affordable_ratio"] = affordable_ratio
train_df.drop(columns=["monthly_expenses_gbp", "loan_amount_gbp"], inplace=True)

train_df.to_csv(REPO_ROOT / "data" / "interim" / "train_feature_engineered.csv", index=False)

TEST_CSV_PATH = REPO_ROOT / "data" / "interim"/"test.csv"
test_df = pd.read_csv(TEST_CSV_PATH)

debt_to_income_ratio = test_df["existing_debt_gbp"] / test_df["annual_income_gbp"]
test_df["debt_to_income_ratio"] = debt_to_income_ratio
test_df.drop(columns=["existing_debt_gbp", "annual_income_gbp"], inplace=True)

affordable_ratio = test_df["monthly_expenses_gbp"] / test_df["annual_income_gbp"] * 12
test_df["affordable_ratio"] = affordable_ratio
test_df.drop(columns=["monthly_expenses_gbp", "annual_income_gbp"], inplace=True)

test_df.to_csv(REPO_ROOT / "data" / "interim" / "test_feature_engineered.csv", index=False)