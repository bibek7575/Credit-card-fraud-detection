# Methodology and experimental protocol

## Dataset contract
The expected Kaggle file has 284,807 observations and columns `Time`, `V1` through `V28`, `Amount`, and binary target `Class`. The canonical dataset is severely imbalanced (492 positive fraud examples). The loader validates the required schema and binary target before training.

## Split and leakage controls
A stratified train/validation/test split is created before any resampling. Each candidate pipeline contains preprocessing, optional SMOTE, and the estimator. Because SMOTE is inside an imbalanced-learn pipeline, it is applied only when fitting on training data. Validation and test observations are never resampled. The final test set is held aside until threshold selection is complete.

This random stratified split is a reproducible benchmark, not a temporal deployment simulation. Since the source dataset covers a short time period, temporal generalization remains a major limitation.

## Candidate models
The training entry point compares Logistic Regression, Random Forest, and XGBoost with two imbalance strategies: class weighting and SMOTE. The current baseline configuration uses a fixed set of estimator hyperparameters; it is not an exhaustive tuning study.

## Threshold selection and metrics
The operating threshold is selected by maximizing validation F1. The chosen threshold is then frozen and evaluated on the untouched test partition. Reports include average precision (AP), ROC-AUC, precision, recall, F1, and a confusion matrix. AP is not the same quantity as trapezoidal area under the precision-recall curve; this project labels AP explicitly.

## Responsible interpretation
A score is not a payment decision. Real financial systems require representative current data, rigorous temporal and external validation, monitoring, governance, security, privacy review, and human-approved operational policy.
