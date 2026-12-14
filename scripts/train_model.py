"""Command line entry point for training the Random Forest and SVM models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ml.dataset import DatasetError
from app.ml.training import train_models


def main() -> int:
    parser = argparse.ArgumentParser(description="Train phishing detection models from labeled CSV data.")
    parser.add_argument("--dataset", default="data/raw", help="Labeled CSV file or directory containing CSV files (default: data/raw).")
    parser.add_argument("--models-dir", default="models", help="Directory where trained model artifacts and report are saved.")
    parser.add_argument("--target", dest="target_column", help="Target label column; inferred from common names if omitted.")
    parser.add_argument("--positive-label", help="Explicit value identifying the phishing class when labels are ambiguous.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of groups reserved for holdout evaluation (default: 0.2).")
    args = parser.parse_args()
    try:
        report = train_models(
            dataset=args.dataset,
            models_dir=args.models_dir,
            target_column=args.target_column,
            positive_label=args.positive_label,
            test_size=args.test_size,
        )
    except (DatasetError, ValueError, OSError) as exc:
        print(f"Training could not run: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
