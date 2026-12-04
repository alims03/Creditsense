import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
raw_data = pd.read_csv(REPO_ROOT / "data" / "raw" / "creditsense_applications.csv")
train, test = train_test_split(
    raw_data,
    test_size=0.20,
    stratify=raw_data["default_within_24m"],
    random_state=42,
)
train.to_csv(REPO_ROOT / "data" / "interim" / "train.csv", index=False)
test.to_csv(REPO_ROOT / "data" / "interim" / "test.csv", index=False)