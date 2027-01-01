#!/usr/bin/env python3
"""Collect all metrics.json files under a folder. Repeats (rep001, rep002, ...) are averaged."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="CSV file to write")
    args = parser.parse_args()
    rows = []
    for path in sorted(args.results.rglob("metrics.json")):
        *folders, method, _ = path.relative_to(args.results).parts
        dataset = "/".join(f for f in folders if not (f.startswith("rep") and f[3:].isdigit()))
        for unit, values in json.loads(path.read_text()).items():
            rows.append({"dataset": dataset, "method": method, "scored_by": unit, "macro_f1": values["macro_f1"], "accuracy": values["accuracy"]})
    table = pd.DataFrame(rows).groupby(["dataset", "method", "scored_by"]).agg(
        runs=("macro_f1", "size"), macro_f1=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"), accuracy=("accuracy", "mean"))
    table.to_csv(args.out)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
