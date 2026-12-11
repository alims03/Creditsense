# Model Card: Meridian CreditSense
## Model overview
Meridian CreditSense is a prototype Machine Learning model that
estimates whether a loan applicant will default within 24 months.
The final model is Gradient Boosting model with `max_depth=3`,
`n_estimators=200`, and a decision threshold of `0.33`.
## Intended use
The model is intended to:
- demonstrate default-risk prediction using synthetic UK loan application data;
- support in the credit assessment process;
- produce a prediction, technical explanation and plain-English applicant notice;
- support investigation of performance, error and fairness risks.
- assess machine learning performance against the existing system
## Data
The supplied dataset contains 6,000 synthetic UK loan applications. The target,
`default_within_24m`, records whether an applicant defaulted within 24 months.
Approximately 26% of records belong to the positive class.
`application_id` is an identifier and is not used as a predictive feature.
## Preprocessing and features
Numerical missing values are imputed using medians from the training set. Categorical
imputation uses the training set mode as a fallback. Missingness indicators are
created for fields with missing values in the training data.
Categorical features are encoded within the fitted preprocessing pipeline.
Preprocessing is fitted on training data and then applied to validation,
test and application records.
Model preprocessing excludes `sex`, `marital_status`, `residency_status`,
`application_channel`, `region`, `loan_purpose`, `has_guarantor`, `num_dependents`, and
`checking_account_status`, including their missingness indicators. These fields
remain in the fairness screening output and are available for auditing. 
## Training and model selection
The data is divided using a stratified train/test split (80/20) with a recorded random
seed (32). Hyperparameter candidates are evaluated using five-fold stratified
cross-validation. Resampling and preprocessing are performed within training
folds to reduce leakage.
The final Gradient Boosting configuration uses:
- `max_depth=3`
- `n_estimators=200`
- decision threshold `0.33`
## Evaluation
- Accuracy: 0.7933
- ROC-AUC: 0.835
- Recall: 0.648
- Precision: 0.587
- F1: 0.616
- Balanced accuracy: 0.746
- True negatives: 753
- False positives: 140
- False negatives: 108
- True positives: 199

## Explainability
The application provides:
- a technical explanation of factors contributing to an individual prediction;
- a plain-English notice intended for the applicant.
- Explanations with permutation importance and SHAP plots indicate model influence rather than proof of causation.
## Fairness considerations
Protected and proxy-related attributes are assessed separately from ordinary
model performance.
Excluding protected attributes does not by itself establish fairness because
retained features may act as proxies.
## Limitations and risks
- The positive class is imbalanced.
- A false positive may cause an applicant who would repay to be declined.
- A false negative may expose the applicant and lender to unaffordable or
  high-risk lending.
- The selected threshold reflects a trade-off rather than a correct boundary
## Human oversight
Predictions should support, not replace, accountable human decision-making.
Invalid inputs, uncertain cases and monitoring failures should be referred for
manual review. Applicants should have access to an understandable explanation
and a process for challenging a decision.
## Reproducibility
- python version: 3.14.7;
- requirements.txt in repository base
- random state = 32;
- final cross validation and test metrics in /data/processed/gradient_boosting/
