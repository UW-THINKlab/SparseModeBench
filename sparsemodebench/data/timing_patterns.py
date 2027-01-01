"""Make the Spectus-like, Uniform and Clustered datasets for one repeat.

Within a repeat, all seven datasets have the same trips and the same number of records per trip.
Only the times of the kept records differ.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import COLUMNS, SEED
from .match_spectus import load_masks, load_points
from .sampling import PATTERNS, arrange, nearest_unused, speeds_from_points

LENGTHS = (60, 120, 300)  # seconds; records are moved only inside intervals of this length


def spectus_times(mask: np.ndarray, spectus_duration: float, start: float, duration: float) -> np.ndarray:
    """Scale the Spectus record times to the duration of the GeoLife trip."""
    times = []
    for left, right, count in mask:
        low, high = (start + x / spectus_duration * duration for x in (left, right))
        n = int(count)
        inside = [(low + high) / 2] if n == 1 else np.linspace(low, high, n + 2)[1:-1]
        times.extend(t for t in inside if start <= t <= start + duration)
    return np.array(sorted(times))


def target_times(times: np.ndarray, start: float, duration: float, length: int, pattern: str, seed: int) -> np.ndarray:
    parts = []
    for i in range(max(1, int(np.ceil(duration / length)))):
        low, high = start + i * length, min(start + (i + 1) * length, start + duration)
        if high <= low:
            continue
        observed = (times[(times >= low) & (times < high)] - low) / (high - low)
        rng = np.random.default_rng(SEED + zlib.crc32(f"|{length}|{i}".encode(), seed))
        parts.append(low + arrange(len(observed), high - low, pattern, observed, rng))
    return np.sort(np.concatenate(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="CSV written by geolife_raw")
    parser.add_argument("--dense", type=Path, required=True, help="dense GeoLife prepared.csv")
    parser.add_argument("--matches", type=Path, required=True, help="input/spectus/matches.csv.zip or the CSV written by match_spectus")
    parser.add_argument("--spectus-masks", type=Path, required=True)
    parser.add_argument("--repeat", type=int, required=True, help="1 to 30")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    matches = pd.read_csv(args.matches, dtype={"traj_id": str, "spectus_trip_id": str}, float_precision="round_trip")
    matches = matches[matches["repeat"] == args.repeat]
    masks = load_masks(args.spectus_masks, set(matches["spectus_trip_id"]))
    points = load_points(args.raw, args.dense)

    results: dict[str, list[pd.DataFrame]] = {}
    for trip, donor, seconds, seed in zip(*(matches[c] for c in ("traj_id", "spectus_trip_id", "spectus_seconds", "seed"))):
        p = points[trip]
        _, first = np.unique(p["time"], return_index=True)  # keep the first point at each time
        time, lon, lat = p["time"][first], p["lon"][first], p["lat"][first]
        start, duration = time[0], time[-1] - time[0]
        times = spectus_times(masks[donor], seconds, start, duration)
        for length in LENGTHS:
            chosen = {k: nearest_unused(time, target_times(times, start, duration, length, k, seed)) for k in PATTERNS}
            count = min(map(len, chosen.values()))
            for pattern, index in chosen.items():
                if pattern == "spectus_like" and length != LENGTHS[0]:
                    continue  # the same for every length
                name = pattern if pattern == "spectus_like" else f"{pattern}_{length}s"
                index = index[:count]
                rows = speeds_from_points(trip, p["label"], time[index], lon[index], lat[index])
                if rows is not None:
                    results.setdefault(name, []).append(rows)
    for name, tables in results.items():
        folder = args.out_dir / f"rep{args.repeat:03d}" / name
        folder.mkdir(parents=True, exist_ok=True)
        data = pd.concat(tables, ignore_index=True)
        data[COLUMNS].to_csv(folder / "prepared.csv", index=False)
        print(f"{name}: {len(data)} records, {data['traj_id'].nunique()} trips")


if __name__ == "__main__":
    main()
