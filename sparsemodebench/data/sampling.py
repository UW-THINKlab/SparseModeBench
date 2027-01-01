"""Choose which GPS points to keep. Speeds are computed again from the kept points."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import COLUMNS, MIN_SPEEDS, haversine_m

PATTERNS = ("spectus_like", "uniform", "clustered")


def fixed_interval(time: np.ndarray, interval: int) -> np.ndarray:
    """Keep one point per interval: the one closest to the middle of the interval."""
    bins = np.floor(time / interval).astype(np.int64)
    distance = np.abs(time - (bins + 0.5) * interval)
    order = np.lexsort((np.arange(len(time)), distance, bins))
    _, first = np.unique(bins[order], return_index=True)
    return np.sort(order[first])


def arrange(count: int, length: float, pattern: str, observed: np.ndarray, rng: np.random.Generator,
            cluster_width: float = 10.0) -> np.ndarray:
    """Place `count` target times in an interval of `length` seconds.

    spectus_like: the observed positions (0 to 1), scaled to the interval
    uniform:      evenly spaced
    clustered:    all within `cluster_width` seconds around one random center
    """
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern: {pattern}")
    if count == 0:
        return np.array([])
    end = np.nextafter(length, 0.0)
    if pattern == "spectus_like":
        return np.sort(np.asarray(observed, dtype=float) * end)
    if pattern == "uniform":
        return np.arange(1, count + 1) * length / (count + 1)
    half = min(cluster_width, length) / 2.0
    center = rng.uniform(half, length - half) if 2 * half < length else length / 2.0
    times = np.array([center]) if count == 1 else np.linspace(center - half, center + half, count)
    return np.sort(np.clip(times, 0.0, end))


def nearest_unused(time: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """For each target time, take the closest point that is not taken yet."""
    used, chosen = np.zeros(len(time), dtype=bool), []
    for target in np.sort(targets):
        position = int(np.searchsorted(time, target))
        for step in range(len(time)):
            options = [i for i in (position - step - 1, position + step) if 0 <= i < len(time) and not used[i]]
            if options:
                best = min(options, key=lambda i: (abs(time[i] - target), i))
                used[best] = True
                chosen.append(best)
                break
    return np.array(sorted(chosen), dtype=int)


def speeds_from_points(trip: str, label: str, time: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> pd.DataFrame | None:
    """Speeds between neighboring kept points, or None if fewer than three are valid."""
    if len(time) <= MIN_SPEEDS:
        return None
    time_diff = np.diff(time)
    distance = haversine_m(lon[:-1], lat[:-1], lon[1:], lat[1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = (distance / 1000.0) / (time_diff / 3600.0)
    ok = np.isfinite(speed) & (time_diff > 0)
    if ok.sum() < MIN_SPEEDS:
        return None
    return pd.DataFrame({"traj_id": trip, "time_diff": time_diff[ok], "distance": distance[ok],
                         "speed": speed[ok], "label": label})[COLUMNS]
