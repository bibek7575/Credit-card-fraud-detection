"""Leakage-aware split and model pipeline builders."""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from .data import FEATURES, TARGET

def split_data(frame, random_state=42, test_size=0.15, validation_size=0.15):
    X, y = frame[FEATURES], frame[TARGET]
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    val_fraction = validation_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_fraction,
        stratify=y_trainval, random_state=random_state
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def make_pipeline(model_name="logistic_regression", strategy="class_weight", random_state=42):
    numeric = FEATURES
    prep = ColumnTransformer([
        ("numeric", SkPipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric)
    ])
    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=2000, class_weight="balanced" if strategy == "class_weight" else None)
    elif model_name == "random_forest":
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
            class_weight="balanced_subsample" if strategy == "class_weight" else None,
            random_state=random_state)
    elif model_name == "xgboost":
        from xgboost import XGBClassifier
        model = XGBClassifier(n_estimators=350, max_depth=5, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, eval_metric="logloss",
            n_jobs=-1, random_state=random_state)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    steps = [("preprocessor", prep)]
    if strategy == "smote":
        steps.append(("smote", SMOTE(random_state=random_state)))
    elif strategy != "class_weight":
        raise ValueError("strategy must be 'class_weight' or 'smote'")
    steps.append(("model", model))
    return Pipeline(steps)
