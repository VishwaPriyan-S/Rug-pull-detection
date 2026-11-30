"""
run_pipeline.py
---------------
One-shot script that runs the full Stage 1 pipeline:

  1. Build training dataset (Etherscan or mock data)
  2. Train LightGBM
  3. Print metrics
  4. Optionally test predict on a sample address

Usage (from backend/):
    python run_pipeline.py                        # mock mode
    python run_pipeline.py --test-address 0x...  # include sample prediction
    python run_pipeline.py --max-rugpull 50       # limit API calls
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
    max_rugpull: int = 60,
    max_legit: int   = 20,
    test_address: str | None = None,
):
    print_config()
    print(f"\nData mode: {eth_api.data_mode()}\n")

    # ---- Step 1: Build training data ----
    from training.build_training_data import build_training_data

    features_csv = _BACKEND_DIR.parent / "dataset" / "training_features.csv"
    build_training_data(
        csv_path    = str(_BACKEND_DIR.parent / "data" / "rugpull_full_dataset_new.csv"),
        out_path    = str(features_csv),
        max_rugpull = max_rugpull,
        max_legit   = max_legit,
        early_hours = EARLY_HOURS,
        chain_filter = CHAIN_FILTER,
    )

    # ---- Step 2: Train LightGBM ----
    from training.train_lightgbm import train

    metrics = train(
        features_csv = features_csv,
        model_out    = _BACKEND_DIR / "models" / "lightgbm_model.pkl",
        schema_out   = _BACKEND_DIR / "models" / "feature_schema.json",
    )

    # ---- Step 3: Sample prediction ----
    if test_address:
        print(f"\n{'='*60}")
        print(f"  Sample Prediction: {test_address}")
        print("=" * 60)
        from prediction.predictor import RugPullPredictor
        predictor = RugPullPredictor(threshold_low=THRESHOLD_LOW, threshold_medium=THRESHOLD_MEDIUM)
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
    parser.add_argument("--max-rugpull",  type=int, default=60)
    parser.add_argument("--max-legit",    type=int, default=20)
    parser.add_argument("--test-address", type=str, default=None,
                        help="Token address to test prediction after training")
    args = parser.parse_args()
    run(args.max_rugpull, args.max_legit, args.test_address)
