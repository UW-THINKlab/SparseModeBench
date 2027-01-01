"""Settings and small helpers shared by all experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MODES = ["bike", "bus", "car", "train", "walk"]
COLUMNS = ["traj_id", "time_diff", "distance", "speed", "label"]  # seconds, meters, km/h
SEED = 316
WINDOW = 200  # records per window
STRIDE = 50   # records between the starts of two windows
MIN_SPEEDS = 3  # a trip needs at least this many speeds


def read_ids(path: str | Path) -> set[str]:
    return {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}


def write_ids(path: str | Path, ids: set[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(sorted(ids)) + "\n")


def load_split(split_dir: str | Path) -> dict[str, set[str]]:
    return {part: read_ids(Path(split_dir) / f"{part}_ids.txt") for part in ("train", "val", "test")}


def write_json(path: str | Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def haversine_m(lon1, lat1, lon2, lat2) -> np.ndarray:
    """Great-circle distance in meters."""
    lon1, lat1, lon2, lat2 = (np.radians(x) for x in (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000.0 * 2 * np.arcsin(np.sqrt(a))


def read_coordinates(column: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Split "(longitude, latitude)" text into two number columns."""
    parts = column.astype(str).str.strip("()").str.split(",", expand=True)
    return pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")


def drop_short_trips(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.groupby("traj_id")["traj_id"].transform("size") >= MIN_SPEEDS].copy()


def window_ranges(n: int, window: int = WINDOW, stride: int = STRIDE):
    """Start and end of each window. The last window may be shorter than `window`."""
    for start in range(0, n, stride):
        yield start, min(start + window, n)
        if start + window >= n:
            break
