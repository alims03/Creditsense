from pathlib import Path
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
import numpy as np
from preprocessing import prepare_audit_data

def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    r, k = table.shape
    return np.sqrt((chi2 / n) / (min(r, k) - 1))

# Resolve the data path from the repository, regardless of the working directory.
repo_root = Path(__file__).resolve().parents[1]
df = prepare_audit_data(pd.read_csv(repo_root / "data" / "interim" / "train.csv"))

# Correlation is defined for numeric columns; exclude categorical fields.
corr_matrix = df.select_dtypes(include="number").corr()
print(corr_matrix)

# Visualize the correlation matrix as a heatmap
# sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")  // Debugging visualisation function for numeric features
# plt.show()

# Export raw correlation data to a CSV file
#corr_matrix.to_csv(repo_root / "data" / "audit" / "correlation_matrix.csv")

# Calculate categorical-to-categorical associations without the target.
cat_df = df.select_dtypes(exclude="number")
cat_cols = cat_df.columns
cramers = pd.DataFrame(
    [[cramers_v(cat_df[a], cat_df[b]) for b in cat_cols] for a in cat_cols],
    index=cat_cols, columns=cat_cols,
)
print(cramers)

# sns.heatmap(cramers, annot=True, cmap="coolwarm", vmin=0, vmax=1)  # Debugging visualisation function for categorical features
# plt.show()

#cramers.to_csv(repo_root / "data" / "audit" / "cramers_v_matrix.csv") 

# Export correlation and Cramér's V data to Excel
excel_path = repo_root / "data" / "audit" / "correlation_and_cramers_v.xlsx"
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    corr_matrix.to_excel(writer, sheet_name="Fairness_Corr")
    cramers.to_excel(writer, sheet_name="Fairness_CramV")