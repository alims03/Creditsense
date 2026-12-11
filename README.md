<p align="center">
  <img src="resources/logo.png" alt="Project Logo" width="600">
</p>

# Meridian CreditSense Repository

## A prototype for an explainable algorithm to predict and assist in the credit approval process
<img align="left" width="40" height="40" src="resources/colab_icon.png" alt="Resume application project app icon">

## [Colab Applicant Approval Form](https://colab.research.google.com/drive/12ETrh50P7ltxssYjNezeIlnfkMCBNOB7?usp=sharing)

Model preprocessing excludes `sex`, `marital_status`, `residency_status`,
`application_channel`, `region`, `loan_purpose`, `has_guarantor`, `num_dependents`, and
`checking_account_status`, including their missingness indicators. These fields
remain in the fairness screening output and are available for auditing.

Run `python src/1.0_pipeline.py` to begin the initial preprocessing and fairness screening

## Model comparison results

Run `python src/2.1_model_comparison.py` after producing the
interim train/test split. Each grid search fits preprocessing within five
stratified training folds and selects by accuracy.
Logistic regression compares unadjusted, balanced class weights, and SMOTENC
at 0.5 and 0.75 minority-to-majority ratios; SMOTENC runs before one-hot
encoding and only on training folds.

`data/processed/cv_results.csv` records each candidate's cross-validation
metrics, and `model_comparison.csv` contains baseline (no tuning) and best
tuned rows per model, with accuracy, precision, F1, ROC AUC, balanced accuracy
and best parameters. Baseline rows have no best parameters; recall remains
available in the candidate CV results and final test metrics. The highest-accuracy row is evaluated once on the held-out test
set in `selected_model_test_metrics.csv`. Use `--skip-test` during development;
the existing test set has already been used by earlier comparisons, so a fresh
holdout is needed for an independent final assessment.
Accuracy alone can conceal missed defaults in an imbalanced dataset, so
review recall and false negatives as well.

Use `--models "Logistic regression"` to restrict the search, `--output-dir`
to choose a different output location, and `--explain` to export permutation
importance and logistic SHAP plots based on a training sample. These inspection
plots are not held-out performance or fairness estimates.

## Final Gradient Boosting model

Run `python src/3.1_gradient_boosting_model.py` to fit Gradient Boosting once
with the best parameters determined for the available dataset:`max_depth=3` and `n_estimators=200`, without a
parameter search. It evaluates the model on the test set at a threshold of
`0.33`. Use `--threshold`, or `--skip-test` to adjust
the run; '--ratio-features' is enabled by default. The model, summary, and (unless skipped) test metrics are written to
`data/processed/gradient_boosting/` by default; use `--output-dir` to choose
another location. Consecutive run outcomes are appended for threshold analysis.
Run `python src/3.2_gradient_fairness_evaluation.py` to produce the final fairness evaluation.
