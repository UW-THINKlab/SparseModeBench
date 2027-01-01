"""Write the model input (prepared.csv) for dense GeoLife or rMove.

Both datasets: valid numbers, time difference above zero, at least three speeds per trip.
rMove also has one speed limit, 350 km/h, which is the same for every mode.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import COLUMNS, MODES, drop_short_trips, load_split

RMOVE_MAX_SPEED = 350.0  # km/h


def keep_valid(df: pd.DataFrame) -> pd.DataFrame:
    df = df[COLUMNS].dropna().copy()
    numbers = ["time_diff", "distance", "speed"]
    df[numbers] = df[numbers].astype(float)
    df = df[np.isfinite(df[numbers]).all(axis=1)]
    return df[(df["time_diff"] > 0) & (df["distance"] >= 0)]


def prepare_geolife(source: pd.DataFrame, trips: set[str]) -> pd.DataFrame:
    df = keep_valid(source)
    missing = trips - set(df["traj_id"])
    if missing:
        raise ValueError(f"{len(missing)} trips in the split are not in the source file")
    return drop_short_trips(df[df["traj_id"].isin(trips) & df["label"].isin(MODES)])


def prepare_rmove(source: pd.DataFrame, max_speed: float = RMOVE_MAX_SPEED) -> pd.DataFrame:
    df = source.copy()
    df["traj_id"] = "rmove_" + df["traj_id"].astype(str)
    df["label"] = df["label"].replace({"rail": "train"})
    df = df[df["label"].isin(MODES)].copy()  # boat trips are not used
    df["time_diff"] = df["time_diff"].astype(float) * 3600.0  # hours to seconds
    df["distance"] = df["distance"].astype(float) * 1000.0    # kilometers to meters
    df = keep_valid(df)
    return drop_short_trips(df[df["speed"] <= max_speed])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["geolife", "rmove"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, help="GeoLife only: use the trips listed here")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    source = pd.read_csv(args.source, usecols=COLUMNS, dtype={"traj_id": str})
    if args.dataset == "geolife":
        if args.split_dir is None:
            parser.error("geolife needs --split-dir")
        df = prepare_geolife(source, set().union(*load_split(args.split_dir).values()))
    else:
        df = prepare_rmove(source)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(args.out_dir / "prepared.csv", index=False)
    print(f"{len(df)} records, {df['traj_id'].nunique()} trips written to {args.out_dir}")


if __name__ == "__main__":
    main()
