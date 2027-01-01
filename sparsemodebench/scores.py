"""Scores by window and by trip.

By window: every window counts once.
By trip:   the windows of a trip vote and the most common label wins (ties: first label in the alphabet).
           Every trip counts once, no matter how long it is.
The paper uses scores by trip for the fixed-interval experiment, where the number of windows changes with
the interval, and scores by window for all other experiments.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support

from .common import MODES, write_json


def vote(windows: pd.DataFrame) -> pd.DataFrame:
    counts = windows.groupby(["traj_id", "true_label", "predicted_label"]).size().rename("n").reset_index()
    counts = counts.sort_values(["traj_id", "n", "predicted_label"], ascending=[True, False, True])
    return counts.drop_duplicates("traj_id")


def score(table: pd.DataFrame) -> dict:
    true, predicted = table["true_label"], table["predicted_label"]
    precision, recall, f1, support = precision_recall_fscore_support(true, predicted, labels=MODES, zero_division=0)
    return {
        "count": len(table),
        "accuracy": float(accuracy_score(true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(true, predicted)),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * support).sum() / support.sum()),
        "f1_by_mode": dict(zip(MODES, map(float, f1))),
    }


def save_scores(windows: pd.DataFrame, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    windows.to_csv(out_dir / "predictions.csv", index=False)
    result = {"window": score(windows), "trip": score(vote(windows))}
    write_json(out_dir / "metrics.json", result)
    print(f"Macro-F1 by window {result['window']['macro_f1']:.4f}, by trip {result['trip']['macro_f1']:.4f}")
    return result
