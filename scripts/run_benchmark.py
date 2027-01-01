#!/usr/bin/env python3
"""Train, validate and test the five methods on one dataset."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL = ["majority", "speed_rule", "random_forest"]
DEEP = ["lstm", "speedtransformer"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="prepared.csv")
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=CLASSICAL + DEEP, default=CLASSICAL + DEEP)
    args = parser.parse_args()
    for method in args.methods:
        out_dir = args.out_dir.resolve() / method
        if (out_dir / "metrics.json").exists():
            print(f"skip {method}: {out_dir} already has results")
            continue
        module = "classical" if method in CLASSICAL else "deep"
        print(f"== {method}", flush=True)
        subprocess.run([sys.executable, "-m", f"sparsemodebench.models.{module}", "--method", method, "--data", args.data.resolve(),
                        "--split-dir", args.split_dir.resolve(), "--out-dir", out_dir], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
