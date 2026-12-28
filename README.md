# Credit Card Fraud Detection

An end-to-end, reproducible machine-learning project for identifying potentially fraudulent card transactions in a highly imbalanced dataset. The project emphasizes leakage-safe evaluation, threshold selection, explainability, and a lightweight prediction API.

> Educational portfolio project only. It is not a banking system and must not be used to authorize or decline real transactions.

## Dataset
Use the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). It contains `Time`, `V1`–`V28`, `Amount`, and target `Class`. Do not commit the dataset; download it separately and place it at `data/raw/creditcard.csv`.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/validate_data.py --data data/raw/creditcard.csv
python scripts/train.py --data data/raw/creditcard.csv
uvicorn app.main:app --reload
```

API docs: `http://127.0.0.1:8000/docs`.

## Evaluation principles
- Split before resampling; SMOTE is applied only inside training folds.
- Select the operating threshold on validation data, never on the final test set.
- Report precision, recall, F1, average precision (AP), ROC-AUC, and confusion matrix. Clearly distinguish AP from trapezoidal PR-AUC.
- Keep the test set as a final holdout.

## Limitations
The source dataset is anonymized, highly imbalanced, and represents a short historical period. Results do not establish performance on modern transactions or production banking traffic. Do not claim metrics until the pipeline has actually run.

## License
No license has been added yet. Unless a license is added, standard copyright applies.
