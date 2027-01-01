"""Choose Spectus trips whose recording pattern is copied to each GeoLife trip.

Each GeoLife trip is matched to the 100 Spectus trips with the closest duration, distance and
average speed. Closer trips are more likely to be drawn. A draw is accepted if at least three
speeds are left after sampling. A GeoLife trip is used if it gets 30 accepted draws, one per repeat.
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from ..common import SEED, haversine_m, read_coordinates
from .sampling import speeds_from_points

BIN = 5  # seconds; Spectus records are counted in 5-second bins
NEIGHBORS, REPEATS, MAX_DRAWS = 100, 30, 500
FEATURES = ["total_trip_time_minutes", "total_distance_km", "average_speed_kmh"]


def load_points(raw_path: Path, dense_path: Path) -> dict[str, dict]:
    labels = pd.read_csv(dense_path, usecols=["traj_id", "label"], dtype=str).groupby("traj_id")["label"].first()
    raw = pd.read_csv(raw_path, usecols=["Coordinate", "Trip_id", "Time"], dtype={"Trip_id": str})
    raw = raw[raw["Trip_id"].isin(labels.index)].copy()
    raw["lon"], raw["lat"] = read_coordinates(raw["Coordinate"])
    raw = raw.dropna().sort_values(["Trip_id", "Time"])
    return {trip: {"label": labels[trip], **{k: g[c].to_numpy(float) for k, c in (("time", "Time"), ("lon", "lon"), ("lat", "lat"))}}
            for trip, g in raw.groupby("Trip_id")}


def trip_features(points: dict[str, dict]) -> pd.DataFrame:
    rows = {}
    for trip, p in points.items():
        duration = p["time"][-1] - p["time"][0]
        distance = haversine_m(p["lon"][:-1], p["lat"][:-1], p["lon"][1:], p["lat"][1:]).sum() / 1000.0
        if duration > 0 and distance > 0:
            rows[trip] = (duration / 60.0, distance, distance / (duration / 3600.0))
    return pd.DataFrame.from_dict(rows, orient="index", columns=FEATURES)


def load_spectus(path: Path) -> pd.DataFrame:
    extra = ["density_records_per_minute", "number_of_records", f"sparsity_{BIN}s"]
    df = pd.read_csv(path, usecols=["trip_id", *FEATURES, *extra], dtype={"trip_id": str})
    positive = df[[*FEATURES, "density_records_per_minute"]]
    ok = (np.isfinite(positive) & (positive > 0)).all(axis=1) & (df["number_of_records"] >= 2) & np.isfinite(df[f"sparsity_{BIN}s"])
    return df[ok].reset_index(drop=True)


def load_masks(path: Path, trips: set[str]) -> dict[str, np.ndarray]:
    """Bin start, bin end and number of records for each Spectus trip."""
    columns = ["bin_start_elapsed_sec", "bin_end_elapsed_sec", "record_count"]
    parts = []
    for chunk in pd.read_csv(path, usecols=["trip_id", "bin_size_sec", *columns], dtype={"trip_id": str}, chunksize=10**6):
        parts.append(chunk[(chunk["bin_size_sec"].round() == BIN) & chunk["trip_id"].isin(trips) & (chunk["record_count"] > 0)])
    return {trip: g[columns].to_numpy(float) for trip, g in pd.concat(parts).groupby("trip_id")}


def neighbors(geolife: pd.DataFrame, spectus: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Closest Spectus trips (Mahalanobis distance on log values) and their draw probabilities."""
    x = np.log(spectus[FEATURES].to_numpy(float))
    center = x.mean(axis=0)
    whiten = np.linalg.cholesky(np.linalg.inv(np.cov(x, rowvar=False) + np.eye(len(FEATURES)) * 1e-6))
    model = NearestNeighbors(n_neighbors=min(NEIGHBORS, len(x))).fit((x - center) @ whiten)
    distance, index = model.kneighbors((np.log(geolife[FEATURES].to_numpy(float)) - center) @ whiten)
    weight = np.exp(-(distance**2))
    return index, weight / weight.sum(axis=1, keepdims=True)


def enough_speeds(p: dict, mask: np.ndarray, spectus_duration: float, trip: str, rng: np.random.Generator) -> bool:
    """Draw points in each recorded bin and check that three speeds are left."""
    start, duration = p["time"][0], p["time"][-1] - p["time"][0]
    keep = []
    for left, right, count in mask:
        low = start + max(0.0, left / spectus_duration) * duration
        high = start + min(1.0, right / spectus_duration) * duration
        available = np.flatnonzero((p["time"] >= low) & (p["time"] < high))
        if len(available):
            keep.extend(rng.choice(available, size=min(int(count), len(available)), replace=False))
    index = np.array(sorted(set(keep)), dtype=int)
    return speeds_from_points(trip, p["label"], p["time"][index], p["lon"][index], p["lat"][index]) is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="CSV written by geolife_raw")
    parser.add_argument("--dense", type=Path, required=True, help="dense GeoLife prepared.csv")
    parser.add_argument("--spectus-metrics", type=Path, required=True)
    parser.add_argument("--spectus-masks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="CSV with one matched Spectus trip per GeoLife trip and repeat")
    parser.add_argument("--first-trips", type=int, help="use only the first N trips (quick check)")
    args = parser.parse_args()

    points = load_points(args.raw, args.dense)
    geolife, spectus = trip_features(points), load_spectus(args.spectus_metrics)
    index, weight = neighbors(geolife, spectus)
    masks = load_masks(args.spectus_masks, set(spectus["trip_id"].to_numpy()[np.unique(index)]))
    has_mask = spectus["trip_id"].isin(masks)
    missing = set(np.flatnonzero(~has_mask)) & set(np.unique(index))
    if missing:  # match again without the Spectus trips that have no 5-second counts
        spectus = spectus.drop(index=sorted(missing)).reset_index(drop=True)
        index, weight = neighbors(geolife, spectus)
        masks = load_masks(args.spectus_masks, set(spectus["trip_id"].to_numpy()[np.unique(index)]))

    ids, durations = spectus["trip_id"].to_numpy(), spectus["total_trip_time_minutes"].to_numpy(float) * 60.0
    rng = np.random.default_rng(SEED + BIN)
    rows = []
    for number, trip in enumerate(geolife.index[: args.first_trips]):
        accepted = []
        for _ in range(MAX_DRAWS):
            choice = index[number][int(rng.choice(np.arange(index.shape[1]), p=weight[number]))]
            if ids[choice] in masks and enough_speeds(points[trip], masks[ids[choice]], durations[choice], trip, rng):
                accepted.append(choice)
                if len(accepted) == REPEATS:
                    rows += [(trip, repeat, ids[c], durations[c], zlib.crc32(f"{trip}|{ids[c]}".encode())) for repeat, c in enumerate(accepted, 1)]
                    break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["traj_id", "repeat", "spectus_trip_id", "spectus_seconds", "seed"]).to_csv(args.out, index=False)
    print(f"{len(rows) // REPEATS} of {len(geolife)} trips matched, {REPEATS} repeats each")


if __name__ == "__main__":
    main()
