# Run the data preprocessing and screening pipeline for the Meridian CreditSense project

from pathlib import Path
import subprocess
import sys

# Ensure the repository root is correctly identified and the preprocessing and screening scripts are executed
try:
    repo_root = Path(__file__).resolve().parents[2]
    subprocess.run([sys.executable, repo_root / "src" / "preprocessing" / "1.1_train_test_split.py"], check=True)
    subprocess.run([sys.executable, repo_root / "src" / "preprocessing" / "1.2_encoding.py"], check=True)
    subprocess.run([sys.executable, repo_root / "src" / "preprocessing" / "1.3_fairness_screening.py"], check=True)
except subprocess.CalledProcessError as e:
    print(f"An error occurred while running the pipeline: {e}")
    raise
else:
    print("Pipeline ran successfully.")
