"""
training/train_lightgbm.py
---------------------------
Trains the LightGBM binary classifier for rug-pull detection.

Upgrades:
  - Stratified K-Fold CV out-of-fold evaluation
  - Precision-Recall F1 threshold optimization (stored in feature_schema.json)
  - Regularized LightGBM hyperparameters for tabular generalization
  - Optional chronological holdout split (--chronological) when timestamps exist

Input  : dataset/training_features.csv  (built by build_training_data.py)
Output : backend/models/lightgbm_model.pkl
         backend/models/feature_schema.json
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import warnings
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from features.feature_extractor import FEATURE_COLUMNS, MISSING_SENTINEL

warnings.filterwarnings("ignore")

DEFAULT_FEATURES_CSV = _BACKEND_DIR.parent / "dataset" / "training_features.csv"
DEFAULT_MODEL_PATH = _BACKEND_DIR / "models" / "lightgbm_model.pkl"
DEFAULT_SCHEMA_PATH = _BACKEND_DIR / "models" / "feature_schema.json"


def _build_model(n_train: int, scale_pos_weight: float) -> LGBMClassifier:
    min_child = max(5, min(20, n_train // 25))
    return LGBMClassifier(
        n_estimators=500,
        learning_rate=0.04,
        max_depth=6,
        num_leaves=31,
        min_child_samples=min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        verbose=-1,
    )


def _find_optimal_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.5
    f1s = (2.0 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresholds[best_idx], 0.05, 0.95))


def _compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float) -> dict:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
    }


def _split_train_test(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    chronological: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, str]:
    time_col = (
        "anchor_timestamp"
        if "anchor_timestamp" in df.columns
        else ("deployment_timestamp" if "deployment_timestamp" in df.columns else None)
    )
    if chronological and time_col is not None:
        ts = pd.to_numeric(df[time_col], errors="coerce")
        if ts.notna().all():
            order = ts.argsort(kind="stable").to_numpy()
            split_idx = int(len(order) * 0.80)
            tr_idx, te_idx = order[:split_idx], order[split_idx:]
            if y.iloc[tr_idx].nunique() == 2 and y.iloc[te_idx].nunique() == 2:
                return (
                    X.iloc[tr_idx].reset_index(drop=True),
                    X.iloc[te_idx].reset_index(drop=True),
                    y.iloc[tr_idx].reset_index(drop=True),
                    y.iloc[te_idx].reset_index(drop=True),
                    f"chronological ({time_col})",
                )
        print("[WARN] Chronological split fell back to stratified split (class coverage).")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        "stratified",
    )


def train(
    features_csv: str | Path,
    model_out: str | Path,
    schema_out: str | Path,
    chronological: bool = False,
) -> dict:
    features_csv = Path(features_csv)
    model_out = Path(model_out)
    schema_out = Path(schema_out)

    print("=" * 60)
    print("  LightGBM Rug-Pull Detector — Training")
    print("=" * 60)

    if not features_csv.exists():
        raise FileNotFoundError(
            f"Training features CSV not found: {features_csv}\n"
            "Run training/build_training_data.py first."
        )

    df = pd.read_csv(features_csv)
    print(f"\nLoaded {len(df)} rows from {features_csv}")

    if "data_mode" in df.columns:
        modes = df["data_mode"].value_counts().to_dict()
        print(f"Data modes in training set: {modes}")
        if "MOCK" in modes:
            print("\n  [!] WARNING: Training data contains MOCK samples.")
            print("    Results from this model are DEMO ONLY.\n")

    missing_cols = [c for c in FEATURE_COLUMNS + ["label"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in training data: {missing_cols}")

    X = df[FEATURE_COLUMNS].copy().replace(MISSING_SENTINEL, np.nan)
    y = df["label"].astype(int)

    print(f"\nLabel distribution:\n{y.value_counts().sort_index().to_string()}")
    if y.nunique() < 2:
        raise ValueError(
            "Training data must contain BOTH label=0 and label=1. "
            f"Found only: {y.unique()}"
        )

    X_train, X_test, y_train, y_test, split_mode = _split_train_test(
        df, X, y, chronological=chronological
    )
    print(f"\nSplit mode: {split_mode}")
    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"scale_pos_weight: {scale_pos_weight:.3f}")

    # ---- Stratified K-Fold CV on training partition ----
    min_class_count = min(n_pos, n_neg)
    n_folds = min(5, min_class_count)
    oof_proba = np.zeros(len(X_train), dtype=float)
    best_iters: list[int] = []

    if n_folds >= 2:
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        for tr_idx, val_idx in skf.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
            fold_model = _build_model(len(X_tr), scale_pos_weight)
            fold_model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                callbacks=[early_stopping(stopping_rounds=40, verbose=False)],
            )
            oof_proba[val_idx] = fold_model.predict_proba(X_val)[:, 1]
            if getattr(fold_model, "best_iteration_", None):
                best_iters.append(int(fold_model.best_iteration_))

        optimal_threshold = _find_optimal_f1_threshold(y_train.to_numpy(), oof_proba)
        cv_metrics = _compute_metrics(y_train.to_numpy(), oof_proba, optimal_threshold)
    else:
        optimal_threshold = 0.5
        cv_metrics = {}

    final_estimators = (
        max(50, int(round(float(np.median(best_iters)))))
        if best_iters
        else 300
    )

    # ---- Final model fit on full training partition ----
    model = _build_model(len(X_train), scale_pos_weight)
    model.set_params(n_estimators=final_estimators)
    print(f"\nTraining final LightGBM (n_estimators={final_estimators})...")
    model.fit(X_train, y_train)
    print("Training complete.")

    # ---- Held-out test evaluation ----
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = _compute_metrics(y_test.to_numpy(), y_proba, optimal_threshold)
    default_metrics = _compute_metrics(y_test.to_numpy(), y_proba, 0.5)
    y_pred_opt = (y_proba >= optimal_threshold).astype(int)

    print("\n" + "=" * 60)
    print(f"  EVALUATION RESULTS (Test Set @ threshold={optimal_threshold:.3f})")
    print("=" * 60)
    print(f"  Accuracy   : {metrics['accuracy']:.4f}  (at 0.50: {default_metrics['accuracy']:.4f})")
    print(f"  Precision  : {metrics['precision']:.4f}")
    print(f"  Recall     : {metrics['recall']:.4f}")
    print(f"  F1 Score   : {metrics['f1']:.4f}  (at 0.50: {default_metrics['f1']:.4f})")
    print(f"  PR-AUC     : {metrics['pr_auc']:.4f}  <- primary metric")
    if cv_metrics:
        print(f"  {n_folds}-Fold CV  : F1={cv_metrics['f1']:.4f} | PR-AUC={cv_metrics['pr_auc']:.4f}")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_opt, target_names=["Legitimate", "Rug Pull"]))

    importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_))
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    print("Feature importances (split count):")
    max_imp = max((v for _, v in sorted_imp), default=1) + 1e-9
    for fname, imp in sorted_imp:
        bar = "#" * int(imp / max_imp * 20)
        print(f"  {fname:<35} {bar:<20} {imp:.1f}")

    model_out.parent.mkdir(parents=True, exist_ok=True)
    with open(model_out, "wb") as f:
        pickle.dump(model, f)
    print(f"\nModel saved: {model_out}")

    schema = {
        "feature_columns": FEATURE_COLUMNS,
        "n_features": len(FEATURE_COLUMNS),
        "missing_sentinel": MISSING_SENTINEL,
        "nan_replacement": None,
        "trained_on_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "split_mode": split_mode,
        "optimal_threshold": round(optimal_threshold, 4),
        "label_0": "legitimate token",
        "label_1": "rug pull",
        "cv_metrics": cv_metrics or None,
        "metrics": metrics,
    }
    with open(schema_out, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    print(f"Schema saved: {schema_out}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LightGBM rug-pull detector")
    parser.add_argument("--features", default=str(DEFAULT_FEATURES_CSV))
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA_PATH))
    parser.add_argument("--chronological", action="store_true")
    args = parser.parse_args()

    final_metrics = train(
        args.features,
        args.model,
        args.schema,
        chronological=args.chronological,
    )
    print(f"\nFinal metrics: {final_metrics}")
