#!/usr/bin/env python3
"""Write a small made-up dataset in the input format, to try the code without the real data.

The scores on this data have no meaning.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SPEED = {"walk": 5, "bike": 15, "bus": 25, "car": 45, "train": 80}  # km/h


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="folder for input/ and splits/")
    parser.add_argument("--trips", type=int, default=100)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    modes = [list(SPEED)[i % 5] for i in range(args.trips)]

    geolife, rmove, metrics, counts = [], [], [], []
    for i, mode in enumerate(modes):
        time = np.cumsum(rng.integers(1, 6, 900)) - 1  # seconds
        step = np.diff(time, prepend=time[0]) * SPEED[mode] / 3.6 * rng.uniform(0.5, 1.5, 900)  # meters
        lon = 116.3 + np.cumsum(step) / 85_000
        geolife.append(pd.DataFrame({"Coordinate": [f"({x}, 39.9)" for x in lon], "Mode": mode, "Trip_id": f"Geolife_{i % 9:03d}_{i:03d}",
                                     "Time": time, "User": f"{i % 9:03d}"}))
        gap = rng.uniform(20, 200, 15)
        speed = SPEED[mode] * rng.uniform(0.5, 1.5, 15)
        rmove.append(pd.DataFrame({"traj_id": f"{i:04d}", "time_diff": gap / 3600, "distance": speed * gap / 3600, "speed": speed,
                                   "label": "rail" if mode == "train" else mode}))
        for k in range(3):  # Spectus-like trips
            minutes, trip = rng.uniform(30, 60), f"s{i:03d}_{k}"
            bins = np.sort(rng.choice(int(minutes * 12), 25, replace=False))
            number = rng.integers(1, 3, 25)
            km = SPEED[mode] * minutes / 60 * rng.uniform(0.8, 1.2)
            metrics.append((trip, number.sum(), minutes, km, km / minutes * 60, number.sum() / minutes, 1 - 25 / (minutes * 12)))
            counts.append(pd.DataFrame({"trip_id": trip, "bin_size_sec": 5, "bin_start_elapsed_sec": bins * 5,
                                        "bin_end_elapsed_sec": bins * 5 + 5, "record_count": number}))
    for name in ("geolife", "rmove", "spectus"):
        (args.out / "input" / name).mkdir(parents=True, exist_ok=True)
    pd.concat(geolife).to_csv(args.out / "input/geolife/geolife_raw.csv", index=False)
    pd.concat(rmove).to_csv(args.out / "input/rmove/rmove.csv", index=False)
    pd.DataFrame(metrics, columns=["trip_id", "number_of_records", "total_trip_time_minutes", "total_distance_km", "average_speed_kmh",
                                   "density_records_per_minute", "sparsity_5s"]).to_csv(args.out / "input/spectus/trip_metrics.csv", index=False)
    pd.concat(counts).to_csv(args.out / "input/spectus/record_counts.csv", index=False)

    folder = args.out / "splits/geolife"
    folder.mkdir(parents=True, exist_ok=True)
    trips = [t["Trip_id"].iloc[0] for t in geolife]
    for part, keep in (("train", range(0, 14)), ("val", range(14, 17)), ("test", range(17, 20))):
        (folder / f"{part}_ids.txt").write_text("\n".join(t for i, t in enumerate(trips) if (i // 5) % 20 in keep) + "\n")
    print(f"{args.trips} made-up trips written to {args.out}")


if __name__ == "__main__":
    main()
