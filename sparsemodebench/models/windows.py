"""Windows for the LSTM and SpeedTransformer. Both models use exactly the same windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import Dataset

from ..common import WINDOW, load_split, window_ranges

CHUNK = 10**6  # rows read at a time; the few trips that cross a chunk border are cut there


class Windows(Dataset):
    """One item: speeds padded to WINDOW records, number of real records, label."""

    def __init__(self) -> None:
        self.speeds, self.lengths, self.labels, self.names = [], [], [], []

    def add(self, trip: str, chunk: int, speed: np.ndarray, label: int) -> None:
        for number, (start, end) in enumerate(window_ranges(len(speed))):
            padded = np.zeros((WINDOW, 1), dtype=np.float32)
            padded[: end - start, 0] = speed[start:end]
            self.speeds.append(padded)
            self.lengths.append(end - start)
            self.labels.append(label)
            self.names.append((trip, chunk, number))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return torch.from_numpy(self.speeds[i]), self.lengths[i], self.labels[i]


def read_chunks(path: str | Path):
    return pd.read_csv(path, usecols=["traj_id", "speed", "label"], dtype={"traj_id": str}, chunksize=CHUNK)


def fit_preprocessing(path: str | Path, train_ids: set[str]) -> tuple[StandardScaler, LabelEncoder]:
    """The scaler sees training trips only."""
    scaler, labels = StandardScaler(), set()
    for chunk in read_chunks(path):
        labels.update(chunk["label"].unique())
        train = chunk[chunk["traj_id"].isin(train_ids)]
        if len(train):
            scaler.partial_fit(train[["speed"]])
    return scaler, LabelEncoder().fit(sorted(labels))


def build_windows(path: str | Path, split_dir: str | Path, parts: tuple[str, ...], scaler=None, encoder=None):
    """Return {part: Windows}, the scaler and the label encoder."""
    split = load_split(split_dir)
    if scaler is None:
        scaler, encoder = fit_preprocessing(path, split["train"])
    data = {part: Windows() for part in parts}
    for number, chunk in enumerate(read_chunks(path)):
        for part in parts:
            rows = chunk[chunk["traj_id"].isin(split[part])].copy()
            if rows.empty:
                continue
            rows["speed"] = scaler.transform(rows[["speed"]])[:, 0]
            for trip, group in rows.groupby("traj_id"):  # keeps the record order inside a trip
                label = int(encoder.transform([group["label"].iloc[0]])[0])
                data[part].add(trip, number, group["speed"].to_numpy(), label)
    return data, scaler, encoder
