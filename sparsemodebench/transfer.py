"""Test a model that was trained on another dataset. Nothing is fitted on the new data."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .common import MODES, load_split
from .scores import save_scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["random_forest", "lstm", "speedtransformer"], required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="output folder of the trained model")
    parser.add_argument("--data", type=Path, required=True, help="prepared.csv to test on")
    parser.add_argument("--split-dir", type=Path, required=True, help="split of the test data")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.method == "random_forest":
        from .models.classical import FEATURES, feature_table

        data = pd.read_csv(args.data, usecols=["traj_id", "speed", "label"], dtype={"traj_id": str})
        test = feature_table(data, load_split(args.split_dir)["test"])
        codes = joblib.load(args.model_dir / "model.joblib").predict(test[FEATURES])
        table = test[["traj_id", "chunk", "window", "true_label"]].assign(predicted_label=np.array(MODES)[codes])
    else:
        from .models.deep import load_model, predict
        from .models.windows import build_windows

        scaler = joblib.load(args.model_dir / "scaler.joblib")
        encoder = joblib.load(args.model_dir / "label_encoder.joblib")
        data, _, _ = build_windows(args.data, args.split_dir, ("test",), scaler, encoder)
        table = predict(load_model(args.method, args.model_dir, encoder), args.method, data["test"], encoder)
    save_scores(table, args.out_dir)


if __name__ == "__main__":
    main()
