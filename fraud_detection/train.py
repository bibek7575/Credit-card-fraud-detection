"""Train candidate models, choose thresholds on validation, and evaluate test once."""
from pathlib import Path
import json
import joblib
from .data import load_dataset, FEATURES
from .preprocessing import split_data, make_pipeline
from .evaluation import choose_threshold, evaluate_predictions

def train(data_path="data/raw/creditcard.csv", output_dir="artifacts", random_state=42):
    frame = load_dataset(data_path)
    Xtr, Xval, Xtest, ytr, yval, ytest = split_data(frame, random_state=random_state)
    out = Path(output_dir); (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    results = {}
    for model_name in ("logistic_regression", "random_forest", "xgboost"):
        for strategy in ("class_weight", "smote"):
            name = f"{model_name}__{strategy}"
            pipeline = make_pipeline(model_name, strategy, random_state)
            pipeline.fit(Xtr, ytr)
            val_prob = pipeline.predict_proba(Xval)[:, 1]
            threshold = choose_threshold(yval, val_prob, "f1")
            test_prob = pipeline.predict_proba(Xtest)[:, 1]
            metrics = evaluate_predictions(ytest, test_prob, threshold)
            results[name] = {"validation_threshold": threshold, "test": metrics}
            joblib.dump({"pipeline": pipeline, "threshold": threshold, "features": FEATURES,
                         "model_name": name}, out / "models" / f"{name}.joblib")
            print(f"{name}: AP={metrics['average_precision']:.5f}, F1={metrics['f1']:.5f}")
    (out / "metrics" / "evaluation.json").write_text(json.dumps(results, indent=2))
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/creditcard.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    train(args.data, args.output)
