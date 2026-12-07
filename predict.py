"""Batch prediction CLI script for Early Filter Backwash Requirement Prediction.

Usage:
    python predict.py --input input.csv --output predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.feature_engineering import ORIGINAL_FEATURES
from src.generate_data import ID_COLUMN
from src.preprocessing import validate_input_dataframe

DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "best_model.pkl"


def run_batch_prediction(
    input_path: str | Path,
    output_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.DataFrame:
    """Read input CSV, validate features, run frozen pipeline, and save predictions."""
    in_file = Path(input_path)
    out_file = Path(output_path)
    mdl_file = Path(model_path)

    if not in_file.exists():
        raise FileNotFoundError(f"Input file not found: {in_file}")
    if not mdl_file.exists():
        raise FileNotFoundError(f"Frozen model file not found: {mdl_file}")

    raw_df = pd.read_csv(in_file)
    validated_df = validate_input_dataframe(raw_df, require_target=False, require_record_id=False)

    if ID_COLUMN in validated_df.columns and not validated_df[ID_COLUMN].isna().any():
        record_ids = validated_df[ID_COLUMN].astype(str)
    else:
        record_ids = pd.Series([f"REC_{i:04d}" for i in range(1, len(validated_df) + 1)])

    pipeline = joblib.load(mdl_file)
    preds = pipeline.predict(validated_df[ORIGINAL_FEATURES]).astype(int)

    output_df = pd.DataFrame(
        {
            "record_id": record_ids,
            "prediction": preds,
        }
    )

    out_file.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(out_file, index=False)
    return output_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch prediction for Early Filter Backwash Requirement."
    )
    parser.add_argument("--input", required=True, help="Path to input CSV file.")
    parser.add_argument("--output", required=True, help="Path to output predictions CSV file.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to frozen model pipeline (.pkl).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result_df = run_batch_prediction(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
    )
    print(f"Saved {len(result_df)} predictions to {args.output}")
