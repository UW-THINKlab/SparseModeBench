"""Split trips at random into 70% training, 15% validation and 15% test.

The split is by trip, not by user: one user can have trips in more than one part.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ..common import SEED, write_ids


def split_trips(trips, seed: int = SEED) -> dict[str, set[str]]:
    train, rest = train_test_split(sorted(trips), test_size=0.30, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, random_state=seed)
    return {"train": set(train), "val": set(val), "test": set(test)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="prepared.csv")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    trips = pd.read_csv(args.data, usecols=["traj_id"], dtype=str)["traj_id"].unique()
    for part, ids in split_trips(trips, args.seed).items():
        write_ids(args.out_dir / f"{part}_ids.txt", ids)
        print(part, len(ids))


if __name__ == "__main__":
    main()
