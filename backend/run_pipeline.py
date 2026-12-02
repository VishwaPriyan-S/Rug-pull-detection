"""
run_pipeline.py
---------------
One-shot script that runs the full Stage 1 pipeline:

  1. Optionally collect verified legitimate tokens into data/legitimate_tokens.csv
  2. Build training dataset (Etherscan real blockchain data, or --allow-mock)
  3. Train LightGBM with Stratified K-Fold CV + F1 threshold tuning
  4. Optionally test prediction on a sample address

Usage (from backend/):
    python run_pipeline.py --collect-legit --max-rugpull 500 --max-legit 500
    python run_pipeline.py --allow-mock --max-rugpull 60 --max-legit 20
"""

import argparse
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from config import CHAIN_FILTER, EARLY_HOURS, THRESHOLD_LOW, THRESHOLD_MEDIUM, print_config
from data import etherscan as eth_api


def run(
    max_rugpull: int = 500,
    max_legit: int = 500,
    test_address: str | None = None,
    collect_legit: bool = False,
    allow_mock: bool = False,
    resume: bool = True,
    chronological: bool = False,
):
    print_config()
    print(f"\nData mode: {eth_api.data_mode()}\n")

    legit_csv = _BACKEND_DIR.parent / "data" / "legitimate_tokens.csv"
    rugpull_csv = _BACKEND_DIR.parent / "data" / "rugpull_full_dataset_new.csv"

    if collect_legit:
        from training.collect_legit_tokens import collect_legitimate_tokens
        collect_legitimate_tokens(
            rugpull_csv=rugpull_csv,
            out_csv=legit_csv,
            max_tokens=max(2500, max_legit if max_legit > 0 else 2500),
        )

    # ---- Step 1: Build training data ----
    from training.build_training_data import build_training_data

    features_csv = _BACKEND_DIR.parent / "dataset" / "training_features.csv"
    build_training_data(
        csv_path=str(rugpull_csv),
        out_path=str(features_csv),
        legit_csv_path=str(legit_csv),
        max_rugpull=max_rugpull,
        max_legit=max_legit,
        early_hours=EARLY_HOURS,
        chain_filter=CHAIN_FILTER,
        resume=resume,
        allow_mock=allow_mock,
    )

    # ---- Step 2: Train LightGBM ----
    from training.train_lightgbm import train

    train(
        features_csv=features_csv,
        model_out=_BACKEND_DIR / "models" / "lightgbm_model.pkl",
        schema_out=_BACKEND_DIR / "models" / "feature_schema.json",
        chronological=chronological,
    )

    # ---- Step 3: Sample prediction ----
    if test_address:
        print(f"\n{'='*60}")
        print(f"  Sample Prediction: {test_address}")
        print("=" * 60)
        from prediction.predictor import RugPullPredictor
        predictor = RugPullPredictor(
            early_hours=EARLY_HOURS,
            threshold_low=THRESHOLD_LOW,
            threshold_medium=THRESHOLD_MEDIUM,
        )
        predictor.load_model()
        result = predictor.predict(test_address)

        print(f"\n  Token:        {result['token_address']}")
        print(f"  Probability:  {result['rug_pull_probability']:.4f} ({result['rug_pull_probability']*100:.1f}%)")
        print(f"  Risk Level:   {result['risk_level']}")
        print(f"  Data Mode:    {result['data_mode']}")
        print("\n  Features used:")
        for k, v in result["features"].items():
            print(f"    {k:<35} {v}")
        if result.get("note"):
            print(f"\n  NOTE: {result['note']}")

    print("\n[OK] Pipeline complete.")
    print("  To start the API: uvicorn main:app --reload")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rugpull", type=int, default=500, help="0 = all")
    parser.add_argument("--max-legit", type=int, default=500, help="0 = all")
    parser.add_argument("--test-address", type=str, default=None)
    parser.add_argument("--collect-legit", action="store_true")
    parser.add_argument("--allow-mock", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--chronological", action="store_true")
    args = parser.parse_args()
    run(
        max_rugpull=args.max_rugpull,
        max_legit=args.max_legit,
        test_address=args.test_address,
        collect_legit=args.collect_legit,
        allow_mock=args.allow_mock,
        resume=not args.no_resume,
        chronological=args.chronological,
    )
