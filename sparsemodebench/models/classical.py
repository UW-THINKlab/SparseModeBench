"""MajorityClass, SpeedRule and RandomForest. All use speed only."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ..common import MODES, SEED, load_split, window_ranges, write_json
from ..scores import save_scores

METHODS = ("majority", "speed_rule", "random_forest")
FEATURES = ["point_count", "speed_mean", "speed_median", "speed_std", "speed_min", "speed_max", "speed_p25", "speed_p75",
            "speed_p90", "speed_p95", "stop_ratio_kph_1", "speed_diff_mean", "speed_diff_std", "speed_diff_p90_abs"]


def window_features(speed: np.ndarray) -> dict[str, float]:
    change = np.diff(speed) if len(speed) > 1 else np.zeros(1)
    p25, median, p75, p90, p95 = np.percentile(speed, [25, 50, 75, 90, 95])
    values = [len(speed), speed.mean(), median, speed.std(), speed.min(), speed.max(), p25, p75, p90, p95,
              np.mean(speed < 1.0), change.mean(), change.std(), np.percentile(np.abs(change), 90)]
    return dict(zip(FEATURES, map(float, values)))


def feature_table(data: pd.DataFrame, trips: set[str]) -> pd.DataFrame:
    rows = []
    for trip, group in data[data["traj_id"].isin(trips)].groupby("traj_id", sort=False):
        speed, label = group["speed"].to_numpy(float), group["label"].iloc[0]
        for number, (start, end) in enumerate(window_ranges(len(speed))):
            rows.append({"traj_id": trip, "chunk": 0, "window": number, "true_label": label, **window_features(speed[start:end])})
    return pd.DataFrame(rows)


def fit_speed_rule(train: pd.DataFrame) -> dict[str, float]:
    """Set the limits from percentiles of the training windows."""
    def percentile(mode: str, column: str, q: float) -> float:
        return float(np.percentile(train.loc[train["true_label"] == mode, column], q))

    walk = percentile("walk", "speed_p95", 80)
    bike = max(percentile("bike", "speed_p95", 75), walk + 1.0)
    road = max(min(percentile("car", "speed_p95", 25), percentile("bus", "speed_p95", 25)), bike + 1.0)
    return {
        "walk_max": walk,
        "bike_max": bike,
        "train_min": max(percentile("train", "speed_p95", 35), road + 5.0),
        "bus_stop_share": max(0.05, percentile("bus", "stop_ratio_kph_1", 50) - 0.05),
    }


def predict_speed_rule(windows: pd.DataFrame, rule: dict[str, float]) -> np.ndarray:
    fast = windows["speed_p95"]
    return np.select(
        [fast <= rule["walk_max"], fast <= rule["bike_max"], fast >= rule["train_min"],
         windows["stop_ratio_kph_1"] >= rule["bus_stop_share"]],
        ["walk", "bike", "train", "bus"], default="car")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4, help="CPU cores for RandomForest")
    args = parser.parse_args()

    data = pd.read_csv(args.data, usecols=["traj_id", "speed", "label"], dtype={"traj_id": str})
    split = load_split(args.split_dir)
    train, test = feature_table(data, split["train"]), feature_table(data, split["test"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.method == "majority":
        predicted = np.full(len(test), train["true_label"].value_counts().idxmax())
    elif args.method == "speed_rule":
        rule = fit_speed_rule(train)
        write_json(args.out_dir / "rule.json", rule)
        predicted = predict_speed_rule(test, rule)
    else:
        model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                       random_state=SEED, n_jobs=args.jobs)
        code = {mode: i for i, mode in enumerate(MODES)}
        model.fit(train[FEATURES], train["true_label"].map(code))
        joblib.dump(model, args.out_dir / "model.joblib")
        predicted = np.array(MODES)[model.predict(test[FEATURES])]
    save_scores(test[["traj_id", "chunk", "window", "true_label"]].assign(predicted_label=predicted), args.out_dir)


if __name__ == "__main__":
    main()
