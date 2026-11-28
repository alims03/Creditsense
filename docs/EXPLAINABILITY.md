# *Explainability*

###### */src/preprocessing/*

## **Stage 1.0 - Preprocessing Pipeline (run_pipeline.py)**

* Runs the split, preprocessing and fairness screening scripts sequentially using the same Python interpreter.

#### **Stage 1.1 - Train/test split (1.1_train_test_split.py)**

* Reads the raw applications and writes `train.csv` and `test.csv` to `data/interim/`, using an 80/20 split stratified by the target with random state 42.

#### **Stage 1.2 - Audit preparation (1.2_encoding.py)**

* Exports inspection-only audit data using the reusable domain rules in `preprocessing.py`. It does not create inputs for model cross-validation.
* Training-fitted median and mode imputation, account-holder savings imputation, missingness indicators, binary mappings and credit-history ordering are reused in each model fold. The optional affordability feature is monthly income minus monthly expenses.
* Model preprocessing excludes the identifier and the existing audit-only fields, scales numeric inputs for logistic regression, and leaves tree numeric inputs unscaled. Nominal fields are one-hot encoded after optional SMOTENC; binary, ordinal and missingness indicators are treated as categorical by SMOTENC.

#### **Stage 1.3 - Fairness Screening (1.3_fairness_screening.py)**

* Uses `prepare_audit_data()` on raw training data and calculates Cramér's V for categorical features and correlation for numeric features.
* Creates an excel workbook with the resulting feature correlations
* These matrices do not currently evaluate numeric–categorical associations. They are exploratory screens, not a complete fairness assessment.

#### **Model comparison and SHAP (2.1_base/2.1_baseline_model_comparison.py)**

* Baseline pipelines and grid searches use the same stratified five-fold CV. Their metrics appear together in `model_comparison.csv`; baseline rows have no tuned parameters. Accuracy selects the final baseline or tuned model, but may conceal missed defaults. The held-out test set is read only after selection; `--skip-test` omits this final assessment. Tuned CV scores are selection estimates, not an unbiased nested-CV assessment.
* Optional `--explain` output uses training rows for permutation importance and logistic SHAP. SHAP explains default-class log-odds in the encoded feature space; correlated features can share attribution. Training-sample importance is exploratory, not an unbiased held-out estimate.
* Association screening is exploratory and separate from post-model fairness evaluation. Neither correlation nor SHAP establishes model fairness. Sampling can produce implausible combinations of related features, so inspect synthetic-data effects and calibration before deployment.
