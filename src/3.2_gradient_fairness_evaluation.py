from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from imblearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from preprocessing import (
    EXCLUDED_FROM_MODEL,
    TARGET,
    make_model_encoder,
    make_tree_preprocessor,
    validate_target,
)

def association(feature, group):
    pairs = pd.DataFrame({"feature": feature, "group": group}).dropna()

    if (
        pairs.empty
        or pairs["feature"].nunique() < 2
        or pairs["group"].nunique() < 2
    ):
        return np.nan, "undefined"

    if pd.api.types.is_numeric_dtype(feature.dtype):
        x = pairs["feature"]
        group_means = pairs.groupby("group", observed=True)["feature"].transform("mean")
        total = ((x - x.mean()) ** 2).sum()
        eta = np.sqrt(((group_means - x.mean()) ** 2).sum() / total)
        return eta, "eta"

    table = pd.crosstab(pairs["feature"], pairs["group"])
    chi2 = chi2_contingency(table, correction=False).statistic
    v = np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))
    return v, "cramers_v"


repo_root = Path(__file__).resolve().parents[1]
train = pd.read_csv(repo_root / "data" / "interim" / "train.csv")
validate_target(train)

X = train.drop(columns=[TARGET])
y = train[TARGET]
X_fit, X_val, y_fit, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

model = Pipeline([
    ("preprocessing", make_tree_preprocessor()),
    ("smote", "passthrough"),
    ("encode", make_model_encoder()),
    ("classifier", GradientBoostingClassifier(random_state=32)),
])
model.set_params(
    preprocessing__ratio_features=True,
    classifier__max_depth=3,
    classifier__n_estimators=200,
)
model.fit(X_fit, y_fit)

preprocessor = model.named_steps["preprocessing"]
fit_features = preprocessor.transform(X_fit)
protected = preprocessor.transform_fairness(X_fit)

records = []
for feature in fit_features.columns:
    for group in EXCLUDED_FROM_MODEL:
        value, method = association(fit_features[feature], protected[group])
        records.append({
            "feature": feature,
            "protected_feature": group,
            "association": value,
            "method": method,
        })

associations = pd.DataFrame(records)

# Permute whole preprocessed features before one-hot encoding.
val_features = preprocessor.transform(X_val)
postprocessor = Pipeline([
    ("encode", model.named_steps["encode"]),
    ("classifier", model.named_steps["classifier"]),
])
result = permutation_importance(
    postprocessor, val_features, y_val,
    scoring="roc_auc", n_repeats=20, random_state=42,
)
importance = pd.DataFrame({
    "feature": val_features.columns,
    "auc_drop_mean": result.importances_mean,
    "auc_drop_std": result.importances_std,
})

report = associations.merge(
    importance, on="feature", validate="many_to_one"
).sort_values(["association", "auc_drop_mean"], ascending=False)

audit_dir = repo_root / "data" / "audit"
audit_dir.mkdir(parents=True, exist_ok=True)
report.to_csv(audit_dir / "proxy_importance.csv", index=False)
print(report.to_string(index=False))