# Model card

## Intended use
Educational demonstration of imbalanced binary classification and model-serving practices.

## Out-of-scope use
Do not use this model to authorize, decline, block, or otherwise make real financial decisions. Do not represent benchmark performance as production performance.

## Data
The project expects the public anonymized European credit-card transaction dataset from Kaggle. Features include time, PCA-transformed variables V1–V28, and transaction amount. The target is Class.

## Evaluation
The training script reports holdout metrics only after selecting a threshold on validation data. No performance numbers are pre-filled; run the pipeline on the downloaded dataset to generate results.

## Known limitations
- Historical dataset represents a short collection period.
- PCA features are anonymized and have limited business interpretability.
- Random stratified split does not establish future-period performance.
- SMOTE creates synthetic minority examples and may not reflect real fraud patterns.
- No live drift monitoring, calibration study, privacy assessment, or production controls are provided.

## Human oversight
API responses contain a probability and a review recommendation only. They must not be used as automated payment authorization.
