"""Reusable, fold-local preparation for credit modelling and audit."""

import warnings

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

TARGET = "default_within_24m"
ID_COLUMN = "application_id"
NUMERIC_COLUMNS = [
    "age_years", "num_dependents", "months_in_current_job", "annual_income_gbp",
    "monthly_expenses_gbp", "years_at_current_address", "existing_debt_gbp",
    "num_existing_credit_lines", "num_late_payments_24m", "savings_balance_gbp",
    "loan_amount_gbp", "loan_term_months",
]
NOMINAL_COLUMNS = [
    "region", "employment_status", "loan_purpose", "housing_status",
    "checking_account_status"
]
BINARY_COLUMNS = ["has_savings_account", "has_guarantor", "previous_application_declined"]
ORDINAL_COLUMNS = ["credit_history"]
AUDIT_COLUMNS = ["sex", "marital_status", "residency_status", "age_years", "housing_status", TARGET]
EXCLUDED_FROM_MODEL = [
    "sex", "marital_status", "residency_status", "application_channel",
    "region", "loan_purpose", "has_guarantor", "checking_account_status", "num_dependents"
]
MODEL_NOMINAL_COLUMNS = [column for column in NOMINAL_COLUMNS if column not in EXCLUDED_FROM_MODEL]
AUDIT_ONLY_CATEGORICAL_COLUMNS = ["sex", "marital_status", "residency_status", "application_channel"]
PREDICTOR_COLUMNS = NUMERIC_COLUMNS + NOMINAL_COLUMNS + BINARY_COLUMNS + ORDINAL_COLUMNS + AUDIT_ONLY_CATEGORICAL_COLUMNS
CREDIT_HISTORY_MAPPING = {
    "Critical account": 1,
    "Past delays": 2,
    "No credits taken": 3,
    "Existing credits paid": 4,
    "All paid on time": 5,
}
BINARY_MAPPING = {"Yes": 1, "No": 0}


def validate_target(data):
    if TARGET not in data or data[TARGET].isna().any() or not data[TARGET].isin([0, 1]).all():
        raise ValueError(f"{TARGET} must contain only 0 or 1 and cannot be missing")


class CreditPreprocessor(TransformerMixin, BaseEstimator):
    """Impute and map raw predictors using statistics fitted on training rows."""

    def __init__(self, affordability_features=False, scale_numeric=False,
                 ratio_features=False):
        self.affordability_features = affordability_features
        self.scale_numeric = scale_numeric
        self.ratio_features = ratio_features

    def _validate(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Credit preprocessing requires a pandas DataFrame")
        if X.columns.duplicated().any():
            raise ValueError("Duplicate input columns are not allowed")
        missing = sorted(set(PREDICTOR_COLUMNS) - set(X.columns))
        extra = sorted(set(X.columns) - set(PREDICTOR_COLUMNS) - {ID_COLUMN, TARGET})
        if missing or extra:
            raise ValueError(f"Unexpected input schema: missing={missing}, extra={extra}")
        for column in NUMERIC_COLUMNS:
            if not pd.api.types.is_numeric_dtype(X[column]):
                raise ValueError(f"{column} must be numeric")
        for column, mapping in [
            ("credit_history", CREDIT_HISTORY_MAPPING),
            *[(column, BINARY_MAPPING) for column in BINARY_COLUMNS],
        ]:
            invalid = X.loc[X[column].notna() & ~X[column].isin(mapping), column].unique()
            if len(invalid):
                raise ValueError(f"Unmapped values in {column}: {invalid.tolist()}")
        for column in NOMINAL_COLUMNS + AUDIT_ONLY_CATEGORICAL_COLUMNS:
            if not X[column].dropna().map(lambda value: isinstance(value, str)).all():
                raise ValueError(f"{column} must contain categorical strings")
        missing_savings = X["savings_balance_gbp"].isna()
        if not X.loc[missing_savings, "has_savings_account"].eq("Yes").all():
            raise ValueError("Missing savings balances require has_savings_account == 'Yes'")

    def fit(self, X, y=None):
        self._validate(X)
        df = X[PREDICTOR_COLUMNS]
        self.missing_columns_ = df.columns[df.isna().any()].tolist()
        self.fill_values_ = {}
        for column in PREDICTOR_COLUMNS:
            if column in NUMERIC_COLUMNS:
                value = df[column].median()
            else:
                modes = df[column].mode()
                value = modes.iloc[0] if not modes.empty else None
            if pd.isna(value):
                raise ValueError(f"Cannot impute {column}: no observed training values")
            self.fill_values_[column] = value
        self.savings_median_ = df.loc[
            df["has_savings_account"].eq("Yes"), "savings_balance_gbp"
        ].median()
        self.categories_ = {column: set(df[column].dropna()) for column in MODEL_NOMINAL_COLUMNS}
        prepared = self._prepare(X)
        model = self._model_columns(prepared)
        self.scaled_columns_ = [
            column for column in NUMERIC_COLUMNS if column not in EXCLUDED_FROM_MODEL
        ]
        if self.affordability_features:
            self.scaled_columns_.append("monthly_disposable_income_gbp")
        if self.ratio_features:
            self.scaled_columns_ = [
                col for col in self.scaled_columns_
                if col not in {
                    "existing_debt_gbp", "annual_income_gbp",
                    "monthly_expenses_gbp", "loan_amount_gbp",
                }
            ]
            self.scaled_columns_ += ["debt_to_income_ratio", "repayment_burden_ratio", "negative_disposable_income"]
        if self.scale_numeric:
            self.scaler_ = StandardScaler().fit(model[self.scaled_columns_])
        return self

    def _prepare(self, X):
        self._validate(X)
        df = X[PREDICTOR_COLUMNS].copy()
        new_missing = [column for column in df if df[column].isna().any() and column not in self.missing_columns_]
        if new_missing:
            warnings.warn(
                f"Missing values in columns without training missingness indicators: {new_missing}",
                UserWarning, stacklevel=2,
            )
        for column in self.missing_columns_:
            df[f"{column}_missing"] = df[column].isna().astype("uint8")
        missing_savings = df["savings_balance_gbp"].isna()
        if missing_savings.any():
            if pd.isna(self.savings_median_):
                raise ValueError("Cannot impute savings balances: account-holder training median is missing")
            df.loc[missing_savings, "savings_balance_gbp"] = self.savings_median_
        for column, value in self.fill_values_.items():
            df[column] = df[column].fillna(value)
        for column, mapping in [
            ("credit_history", CREDIT_HISTORY_MAPPING),
            *[(column, BINARY_MAPPING) for column in BINARY_COLUMNS],
        ]:
            df[column] = df[column].map(mapping).astype("uint8")
        return df

    def _model_columns(self, df):
        excluded = EXCLUDED_FROM_MODEL + [f"{column}_missing" for column in EXCLUDED_FROM_MODEL]
        model = df.drop(columns=excluded, errors="ignore").copy()
        if self.affordability_features:
            model["monthly_disposable_income_gbp"] = (
                model["annual_income_gbp"] / 12 - model["monthly_expenses_gbp"]
            )
        if self.ratio_features:
            if (model["annual_income_gbp"] <= 0).any() or (model["loan_amount_gbp"] <= 0).any():
                raise ValueError("Income and loan amount must be positive for ratio features")

            model["monthly_disposable_income_gbp"] = (
                model["annual_income_gbp"] / 12 - model["monthly_expenses_gbp"]
            )
            model["negative_disposable_income"] = (
                model["monthly_disposable_income_gbp"] <= 0
            ).astype(int)
            
            model["monthly_disposable_income_gbp"] = model["monthly_disposable_income_gbp"].clip(lower=1)
            
            model["debt_to_income_ratio"] = (
                model["existing_debt_gbp"] / model["annual_income_gbp"]
            )
            model["repayment_burden_ratio"] = (
                model["loan_amount_gbp"] / model["loan_term_months"]
            ) / model["monthly_disposable_income_gbp"]
            model = model.drop(columns=[
                "monthly_disposable_income_gbp"]
            )
        return model

    def transform_fairness(self, X):
        check_is_fitted(self, "fill_values_")
        return self._prepare(X)

    def transform(self, X):
        check_is_fitted(self, "fill_values_")
        df = self._model_columns(self._prepare(X))
        for column, categories in self.categories_.items():
            if not df[column].isin(categories).all():
                warnings.warn(f"Unseen categories in {column} are encoded as all zeros", UserWarning, stacklevel=2)
        if self.scale_numeric:
            df[self.scaled_columns_] = self.scaler_.transform(df[self.scaled_columns_])
        categorical = [
            column for column in NOMINAL_COLUMNS + BINARY_COLUMNS + ORDINAL_COLUMNS
            if column not in EXCLUDED_FROM_MODEL
        ]
        categorical += [column for column in df if column.endswith("_missing")]
        for column in categorical:
            df[column] = df[column].astype("category")
        return df


def make_linear_preprocessor(affordability_features=False):
    """Prepare scaled numeric and categorical predictors for linear modelling."""
    return CreditPreprocessor(affordability_features=affordability_features, scale_numeric=True)


def make_tree_preprocessor(affordability_features=False):
    """Prepare unscaled numeric and categorical predictors for tree modelling."""
    return CreditPreprocessor(affordability_features=affordability_features, scale_numeric=False)


def make_model_encoder():
    """One-hot encode nominal features after any categorical-aware sampling."""
    return ColumnTransformer(
        [("nominal", OneHotEncoder(handle_unknown="ignore"), MODEL_NOMINAL_COLUMNS)],
        remainder="passthrough",
        sparse_threshold=0,
    )

def prepare_audit_data(data, preprocessor=None):
    """Prepare unencoded audit predictors using training-fitted domain rules."""
    if TARGET in data:
        validate_target(data)
    if preprocessor is None:
        preprocessor = make_tree_preprocessor().fit(data)
    return preprocessor.transform_fairness(data)