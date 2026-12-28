# Credit Card Fraud Detection

An end-to-end machine-learning project for identifying potentially fraudulent credit-card transactions in a highly imbalanced dataset. It includes data validation, leakage-conscious model comparison, validation-based threshold selection, saved evaluation results, and a FastAPI prediction endpoint.

> **Educational portfolio project only.** The API returns a risk score and review recommendation. It must not be used to authorize, decline, or otherwise make real payment decisions.

## Project highlights

- Dataset validation for the European Credit Card Fraud dataset.
- Comparison of Logistic Regression, Random Forest, and XGBoost, using class weighting and/or SMOTE.
- Imbalance handling within the training workflow rather than resampling the held-out test data.
- Operating thresholds selected using validation data.
- Evaluation using Average Precision (AP), ROC-AUC, precision, recall, F1, and confusion matrices.
- FastAPI endpoints for health checks and transaction risk scoring.

## Dataset

Download the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place the CSV at:

`data/raw/creditcard.csv`

The dataset contains 284,807 transactions, 492 of which are labeled fraudulent. Features include `Time`, `V1`–`V28`, and `Amount`; the target is `Class`.

**The dataset is not included in this repository.** Do not commit the CSV.

## Test-set results

The following results are from the saved run in [`artifacts/metrics/evaluation.json`](artifacts/metrics/evaluation.json). Thresholds were selected on validation data and then applied to the test set.

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (class weights) | 0.6824 | 0.9632 | 0.8028 | 0.7703 | 0.7862 |
| Logistic Regression (SMOTE) | 0.6879 | 0.9639 | 0.8028 | 0.7703 | 0.7862 |
| Random Forest (class weights) | 0.8112 | 0.9481 | 0.8133 | 0.8243 | 0.8188 |
| Random Forest (SMOTE) | 0.8352 | **0.9779** | 0.8429 | 0.7973 | 0.8194 |
| **XGBoost (class weights)** | **0.8371** | 0.9693 | 0.8824 | 0.8108 | **0.8451** |
| XGBoost (SMOTE) | 0.8172 | 0.9770 | **0.9032** | 0.7568 | 0.8235 |

XGBoost with class weights achieved the highest Average Precision and F1 in this run. XGBoost with SMOTE achieved the highest precision, while Random Forest with SMOTE achieved the highest ROC-AUC. Model choice depends on the relative cost of missed fraud and false alarms; no single metric tells the whole story.

For XGBoost with class weights, the test confusion matrix is `[[42640, 8], [14, 60]]` (true negatives, false positives, false negatives, true positives).

## Setup (Windows)

From the project root in Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m scripts.validate_data --data data/raw/creditcard.csv
python -m fraud_detection.train --data data/raw/creditcard.csv
```

## Run the API

The API is configured to load the XGBoost model with class weights:

```cmd
python -m uvicorn app.main:app --reload
```

Open the interactive API documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

- `GET /health` checks service and model availability.
- `POST /predict` returns a fraud probability and whether manual review is recommended.

The API requires the locally generated model artifact at `artifacts/models/xgboost__class_weight.joblib`. Model artifacts are intentionally not committed; run training locally before starting the API.

## Tests

Run the automated test suite with:

```cmd
python -m pytest -q
```

## Limitations

The dataset is anonymized and represents a short historical period. Its benchmark results do not establish performance on current transactions or production banking traffic. The API is a local demonstration, not a production payment system. Predictions should be treated as experimental risk signals, not definitive fraud determinations.

## License

No license has been added. Unless a license is added, standard copyright applies.
