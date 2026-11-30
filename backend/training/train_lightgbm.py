"""
training/train_lightgbm.py
---------------------------
Trains the LightGBM binary classifier for rug-pull detection.

Input  : dataset/training_features.csv  (built by build_training_data.py)
Output : backend/models/lightgbm_model.pkl
         backend/models/feature_schema.json

Evaluation metrics printed to stdout:
  - Accuracy
  - Precision
  - Recall
  - F1
  - PR-AUC  (primary metric — important for imbalanced datasets)

DO NOT invent accuracy numbers. All metrics are computed on a held-out test set.

Usage:
    python -m training.train_lightgbm
    python -m training.train_lightgbm --features ../../dataset/training_features.csv
"""

import argparse
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

# Ensure UTF-8 output on Windows (handles special chars in print statements)
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Allow running as script from backend/
_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from features.feature_extractor import FEATURE_COLUMNS

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

DEFAULT_FEATURES_CSV = _BACKEND_DIR.parent / "dataset" / "training_features.csv"
DEFAULT_MODEL_PATH   = _BACKEND_DIR / "models" / "lightgbm_model.pkl"
DEFAULT_SCHEMA_PATH  = _BACKEND_DIR / "models" / "feature_schema.json"


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(features_csv: str | Path, model_out: str | Path, schema_out: str | Path) -> dict:
    """
    Train a LightGBM binary classifier and save model + schema.

    Parameters
    ----------
    features_csv : path to CSV with FEATURE_COLUMNS + label
    model_out    : path to save pickled LightGBM model
    schema_out   : path to save feature schema JSON

    Returns
    -------
    dict of evaluation metrics
    """
    features_csv = Path(features_csv)
    model_out    = Path(model_out)
    schema_out   = Path(schema_out)

    print("=" * 60)
    print("  LightGBM Rug-Pull Detector — Training")
    print("=" * 60)

    # ---- Load data ----
    if not features_csv.exists():
        raise FileNotFoundError(
            f"Training features CSV not found: {features_csv}\n"
            "Run training/build_training_data.py first."
        )

    df = pd.read_csv(features_csv)
    print(f"\nLoaded {len(df)} rows from {features_csv}")

    # Check data mode (informational)
    if "data_mode" in df.columns:
        modes = df["data_mode"].value_counts().to_dict()
        print(f"Data modes in training set: {modes}")
        if "MOCK" in modes:
            print("\n  [!] WARNING: Training data contains MOCK samples.")
            print("    Results from this model should be labeled as DEMO ONLY.")
            print("    Collect real Etherscan data for production quality.\n")

    # ---- Validate columns ----
    missing_cols = [c for c in FEATURE_COLUMNS + ["label"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in training data: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy()
    y = df["label"].astype(int)

    # ---- Validate labels ----
    label_counts = y.value_counts()
    print(f"\nLabel distribution:\n{label_counts.to_string()}")

    if y.nunique() < 2:
        raise ValueError(
            "Training data must contain BOTH label=0 (legitimate) and label=1 (rug pull). "
            f"Found only: {y.unique()}"
        )

    # ---- Handle missing values ----
    # Replace -1 sentinel with NaN so LightGBM handles them natively
    X = X.replace(-1.0, np.nan)

    # ---- Train/test split (stratified) ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    print(f"\nTrain size: {len(X_train)}  |  Test size: {len(X_test)}")

    # ---- Class weight (handle imbalance) ----
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"scale_pos_weight (imbalance correction): {scale_pos_weight:.3f}")

    # ---- LightGBM model ----
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=5,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbose=-1,
    )

    print("\nTraining LightGBM...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[],          # no early stopping callback to keep it simple
    )
    print("Training complete.")

    # ---- Evaluate ----
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    accuracy  = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall    = float(recall_score(y_test, y_pred, zero_division=0))
    f1        = float(f1_score(y_test, y_pred, zero_division=0))
    pr_auc    = float(average_precision_score(y_test, y_proba))

    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS (Test Set)")
    print("=" * 60)
    print(f"  Accuracy   : {accuracy:.4f}")
    print(f"  Precision  : {precision:.4f}")
    print(f"  Recall     : {recall:.4f}")
    print(f"  F1 Score   : {f1:.4f}")
    print(f"  PR-AUC     : {pr_auc:.4f}  ← primary metric")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legitimate", "Rug Pull"]))

    # Feature importance
    importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_))
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    print("Feature importances (gain):")
    for fname, imp in sorted_imp:
        bar = "█" * int(imp / (max(v for _, v in sorted_imp) + 1e-9) * 20)
        print(f"  {fname:<35} {bar} {imp:.1f}")

    # ---- Save model ----
    model_out.parent.mkdir(parents=True, exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved: {model_out}")

    # ---- Save feature schema ----
    schema = {
        "feature_columns":   FEATURE_COLUMNS,
        "n_features":        len(FEATURE_COLUMNS),
        "missing_sentinel":  -1.0,
        "nan_replacement":   None,    # -1 → NaN before prediction
        "trained_on_rows":   int(len(X_train)),
        "label_0":           "legitimate token",
        "label_1":           "rug pull",
        "metrics": {
            "accuracy":  round(accuracy, 4),
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "f1":        round(f1, 4),
            "pr_auc":    round(pr_auc, 4),
        },
    }
    with open(schema_out, "w") as f:
        json.dump(schema, f, indent=2)
    print(f"Schema saved: {schema_out}")

    return schema["metrics"]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LightGBM rug-pull detector")
    parser.add_argument("--features", default=str(DEFAULT_FEATURES_CSV),
                        help="Path to training_features.csv")
    parser.add_argument("--model",    default=str(DEFAULT_MODEL_PATH),
                        help="Output path for trained model .pkl")
    parser.add_argument("--schema",   default=str(DEFAULT_SCHEMA_PATH),
                        help="Output path for feature schema .json")
    args = parser.parse_args()

    metrics = train(args.features, args.model, args.schema)
    print(f"\nFinal metrics: {metrics}")
