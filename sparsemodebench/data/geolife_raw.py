"""Join GeoLife points with the users' mode labels and write one CSV.

A labeled period is one trip. If two periods overlap, a point belongs to the one listed first.
Adapted from https://github.com/othmaneechc/SpeedTransformer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def read_labels(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, sep=r"\s+")  # columns: Start Time End Time.1 Transportation
    return pd.DataFrame({
        "start": pd.to_datetime(table["Start"] + " " + table["Time"]),
        "end": pd.to_datetime(table["End"] + " " + table["Time.1"]),
        "mode": table["Transportation"],
    })


def read_points(folder: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*.plt")):
        if path.name.startswith("._"):
            continue
        for line in path.read_text().splitlines()[6:]:
            parts = line.strip().split(",")
            if len(parts) == 7:
                rows.append((float(parts[1]), float(parts[0]), f"{parts[5]} {parts[6]}"))
    points = pd.DataFrame(rows, columns=["lon", "lat", "time"])
    points["time"] = pd.to_datetime(points["time"], errors="coerce")
    return points.dropna().sort_values("time", kind="stable", ignore_index=True)


def process_user(folder: Path) -> pd.DataFrame | None:
    if not (folder / "labels.txt").is_file():
        return None
    labels, points = read_labels(folder / "labels.txt"), read_points(folder / "Trajectory")
    time = points["time"].to_numpy()
    first = np.searchsorted(time, labels["start"].to_numpy(), side="left")
    last = np.searchsorted(time, labels["end"].to_numpy(), side="right")
    period = np.full(len(points), -1)
    for i in reversed(range(len(labels))):  # reversed: the first listed period wins
        period[first[i]:last[i]] = i
    points = points[period >= 0].copy()
    if points.empty:
        return None
    points["period"] = period[period >= 0]
    start = points.groupby("period")["time"].transform("first")
    number = points.groupby("period").ngroup()
    return pd.DataFrame({
        "Coordinate": [f"({x}, {y})" for x, y in zip(points["lon"], points["lat"])],
        "Mode": labels["mode"].to_numpy()[points["period"]],
        "Trip_id": [f"Geolife_{folder.name}_{n:03d}" for n in number],
        "Time": (points["time"] - start).dt.total_seconds().astype(int),  # seconds from the first point
        "User": folder.name,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-folder", type=Path, required=True, help='"Geolife Trajectories 1.3/Data"')
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    users = sorted(p for p in args.data_folder.iterdir() if p.is_dir())
    with ProcessPoolExecutor(args.workers) as pool:
        tables = [t for t in pool.map(process_user, users) if t is not None]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(args.out, index=False)
    print(f"{len(tables)} users with labels written to {args.out}")


if __name__ == "__main__":
    main()
