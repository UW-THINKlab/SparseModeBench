"""Make the fixed-interval datasets (5 to 300 s) and the matching full dataset.

All datasets contain the same trips, so scores can be compared with the full data.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import COLUMNS, load_split, read_coordinates, write_ids
from .sampling import fixed_interval, speeds_from_points

INTERVALS = [5, 20, 30, 60, 120, 300]  # seconds


def load_points(path: Path, trips: set[str]) -> pd.DataFrame:
    raw = pd.read_csv(path, usecols=["Coordinate", "Trip_id", "Time"], dtype={"Trip_id": str})
    raw = raw[raw["Trip_id"].isin(trips)].copy()
    raw["lon"], raw["lat"] = read_coordinates(raw["Coordinate"])
    raw = raw[(raw["Time"] >= 0)].dropna()
    raw = raw.sort_values(["Trip_id", "Time"], kind="stable")
    return raw.drop_duplicates(["Trip_id", "Time", "lon", "lat"], keep="first")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="CSV written by geolife_raw")
    parser.add_argument("--dense", type=Path, required=True, help="dense GeoLife prepared.csv")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--intervals", nargs="+", type=int, default=INTERVALS)
    args = parser.parse_args()

    dense = pd.read_csv(args.dense, dtype={"traj_id": str})
    labels = dense.groupby("traj_id")["label"].first()
    kept = {interval: [] for interval in args.intervals}
    for trip, group in load_points(args.raw, set(labels.index)).groupby("Trip_id"):
        time, lon, lat = (group[c].to_numpy(float) for c in ("Time", "lon", "lat"))
        for interval in args.intervals:
            index = fixed_interval(time, interval)
            rows = speeds_from_points(trip, labels[trip], time[index], lon[index], lat[index])
            if rows is not None:
                kept[interval].append(rows)
    datasets = {f"fixed_{k}s": pd.concat(v, ignore_index=True) for k, v in kept.items()}
    datasets["full_common"] = dense

    common = set.intersection(*(set(d["traj_id"]) for d in datasets.values()))
    for name, data in datasets.items():
        folder = args.out_dir / name
        folder.mkdir(parents=True, exist_ok=True)
        data = data[data["traj_id"].isin(common)]
        data[COLUMNS].to_csv(folder / "prepared.csv", index=False)
        print(f"{name}: {len(data)} records, {data['traj_id'].nunique()} trips")
    for part, ids in load_split(args.split_dir).items():
        write_ids(args.out_dir / "split" / f"{part}_ids.txt", ids & common)


if __name__ == "__main__":
    main()
