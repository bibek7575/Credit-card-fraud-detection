"""Prediction API. Returns risk estimates; it does not authorize/decline payments."""
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from fraud_detection.data import FEATURES

app = FastAPI(title="Credit Card Fraud Risk API", version="0.1.0",
    description="Educational risk-scoring demo; not for real payment decisions.")
MODEL_PATH = Path("artifacts/models/logistic_regression__class_weight.joblib")

class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    Time: float
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float
    V8: float; V9: float; V10: float; V11: float; V12: float; V13: float; V14: float
    V15: float; V16: float; V17: float; V18: float; V19: float; V20: float; V21: float
    V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Amount: float = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "model_available": MODEL_PATH.exists()}

@app.post("/predict")
def predict(transaction: Transaction):
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found. Train the model first.")
    bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame([transaction.model_dump()], columns=FEATURES)
    probability = float(bundle["pipeline"].predict_proba(row)[0, 1])
    threshold = float(bundle["threshold"])
    return {"fraud_probability": probability, "review_recommended": probability >= threshold,
            "threshold": threshold, "notice": "Educational score only; not a payment authorization."}
