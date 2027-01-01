"""Compute the speed between neighboring GeoLife points.

No speed limit is used. A record is kept if its time difference is above zero, so zero speeds stay.
Adapted from https://github.com/othmaneechc/SpeedTransformer.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import MODES, drop_short_trips, haversine_m, read_coordinates


def compute_speeds(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[["Coordinate", "Trip_id", "Time", "Mode"]].copy()
    df["label"] = df["Mode"].replace({"taxi": "car", "subway": "train"})
    df = df[df["label"].isin(MODES)]
    df = df.sort_values(["Trip_id", "Time"], kind="stable").drop_duplicates(["Trip_id", "Time"], keep="first")
    df["lon"], df["lat"] = read_coordinates(df["Coordinate"])
    before = df.groupby("Trip_id")[["lon", "lat", "Time"]].shift(1)
    df["distance"] = haversine_m(before["lon"].to_numpy(), before["lat"].to_numpy(), df["lon"].to_numpy(), df["lat"].to_numpy())
    df["time_diff"] = df["Time"] - before["Time"]
    df = df[df["time_diff"] > 0].copy()  # also drops the first point of each trip
    df["speed"] = df["distance"] / df["time_diff"] * 3.6
    df = df[np.isfinite(df["speed"])].rename(columns={"Trip_id": "traj_id"})
    return drop_short_trips(df)[["time_diff", "speed", "distance", "traj_id", "label"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="CSV written by geolife_raw")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = pd.read_csv(args.raw, usecols=["Coordinate", "Trip_id", "Time", "Mode"], dtype={"Trip_id": str})
    speeds = compute_speeds(raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    speeds.to_csv(args.out, index=False)
    print(f"{len(speeds)} records, {speeds['traj_id'].nunique()} trips written to {args.out}")


if __name__ == "__main__":
    main()
