"""train_model.py
Simple helper to train a pipeline on `data/survey lung cancer.csv` and save artifacts to `models/`:
- models/model.pkl (joblib) - pipeline including preprocessing and classifier
- models/train_X.pkl - training features (DataFrame) used for explanations

Run:
    python train_model.py

This script makes reasonable assumptions if the dataset uses the last column as target.
"""
import os
import joblib
import json
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report


DATA_PATH = os.path.join("data", "survey lung cancer.csv")
OUT_DIR = "models"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    print("Loading data from:", DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    if df.shape[0] == 0:
        raise SystemExit("Dataset empty")

    # assume last column is the target if no obvious name
    target_col = df.columns[-1]
    print("Inferred target column:", target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # identify numeric / categorical features
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=[object, "category"]).columns.tolist()

    print("Numeric features:", numeric_features)
    print("Categorical features:", categorical_features)

    # preprocessing pipelines
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # OneHotEncoder parameter name changed across sklearn versions (sparse -> sparse_output)
    def make_onehot():
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)
        except TypeError:
            # newer sklearn uses sparse_output
            return OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_onehot()),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42)

    pipeline = Pipeline(steps=[("preproc", preprocessor), ("clf", clf)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))>1 else None)

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating on test set...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))

    model_path = os.path.join(OUT_DIR, "model.pkl")
    joblib.dump(pipeline, model_path)
    print("Saved model pipeline to:", model_path)

    # Save training features (raw X_train) for explainers/background
    train_x_path = os.path.join(OUT_DIR, "train_X.pkl")
    joblib.dump(X_train.reset_index(drop=True), train_x_path)
    print("Saved training features to:", train_x_path)

    # Save feature list and metadata
    meta = {
        "feature_names": X.columns.tolist(),
        "target_column": str(target_col),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("Saved metadata to models/meta.json")


if __name__ == "__main__":
    main()
