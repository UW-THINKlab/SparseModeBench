#!/usr/bin/env bash
# Usage: bash scripts/run_all.sh [dense|fixed|timing|transfer|rmove] ...   (default: all)
# WORK: folder with input/ and splits/ (default: this repository)
# REPEATS: number of repeats for timing and transfer (default: 30)
set -euo pipefail
CODE="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$CODE${PYTHONPATH:+:$PYTHONPATH}"
REPEATS="${REPEATS:-30}"
cd "${WORK:-$CODE}"
SPLIT=splits/geolife
RAW=input/geolife/geolife_raw.csv
find_csv() { if [ -f "$1" ]; then echo "$1"; else echo "$1.zip"; fi; }   # a file can be zipped or not
MASKS=$(find_csv input/spectus/record_counts.csv)
MATCHES=$(find_csv input/spectus/matches.csv)
STEPS=("$@"); [ $# -eq 0 ] && STEPS=(dense fixed timing transfer rmove)
SPARSE="spectus_like uniform_60s clustered_60s uniform_120s clustered_120s uniform_300s clustered_300s"

for step in "${STEPS[@]}"; do case "$step" in
dense)
  [ -f data/geolife_speed.csv ] || python -m sparsemodebench.data.geolife_speed --raw "$RAW" --out data/geolife_speed.csv
  python -m sparsemodebench.data.prepare geolife --source data/geolife_speed.csv --split-dir "$SPLIT" --out-dir data/geolife_dense
  python "$CODE/scripts/run_benchmark.py" --data data/geolife_dense/prepared.csv --split-dir "$SPLIT" --out-dir outputs/geolife_dense ;;
fixed)
  python -m sparsemodebench.data.fixed_intervals --raw "$RAW" --dense data/geolife_dense/prepared.csv --split-dir "$SPLIT" --out-dir data/fixed
  for name in full_common fixed_5s fixed_20s fixed_30s fixed_60s fixed_120s fixed_300s; do
    python "$CODE/scripts/run_benchmark.py" --data "data/fixed/$name/prepared.csv" --split-dir data/fixed/split --out-dir "outputs/fixed/$name"
  done ;;
timing)
  if [ ! -f "$MATCHES" ]; then  # match the trips again; this needs input/spectus/trip_metrics.csv
    MATCHES=data/spectus_matches.csv
    [ -f "$MATCHES" ] || python -m sparsemodebench.data.match_spectus --raw "$RAW" --dense data/geolife_dense/prepared.csv \
      --spectus-metrics input/spectus/trip_metrics.csv --spectus-masks "$MASKS" --out "$MATCHES"
  fi
  for r in $(seq 1 "$REPEATS"); do
    rep=$(printf "rep%03d" "$r")
    [ -d "data/timing/$rep" ] || python -m sparsemodebench.data.timing_patterns --raw "$RAW" --dense data/geolife_dense/prepared.csv \
      --matches "$MATCHES" --spectus-masks "$MASKS" --repeat "$r" --out-dir data/timing
    for name in $SPARSE; do
      python "$CODE/scripts/run_benchmark.py" --data "data/timing/$rep/$name/prepared.csv" --split-dir "$SPLIT" --out-dir "outputs/timing/$name/$rep"
    done
  done ;;
transfer)  # needs dense and timing
  for method in random_forest lstm speedtransformer; do for r in $(seq 1 "$REPEATS"); do for name in $SPARSE; do
    rep=$(printf "rep%03d" "$r"); out="outputs/transfer/$name/$rep/$method"
    [ -f "$out/metrics.json" ] || python -m sparsemodebench.transfer --method "$method" --model-dir "outputs/geolife_dense/$method" \
      --data "data/timing/$rep/$name/prepared.csv" --split-dir "$SPLIT" --out-dir "$out"
  done; done; done ;;
rmove)  # needs dense for the transfer test
  python -m sparsemodebench.data.prepare rmove --source "$(find_csv input/rmove/rmove.csv)" --out-dir data/rmove
  python -m sparsemodebench.data.make_split --data data/rmove/prepared.csv --out-dir data/rmove/split
  python "$CODE/scripts/run_benchmark.py" --data data/rmove/prepared.csv --split-dir data/rmove/split --out-dir outputs/rmove
  for method in random_forest lstm speedtransformer; do
    [ -f "outputs/transfer/rmove/$method/metrics.json" ] || python -m sparsemodebench.transfer --method "$method" \
      --model-dir "outputs/geolife_dense/$method" --data data/rmove/prepared.csv --split-dir data/rmove/split --out-dir "outputs/transfer/rmove/$method"
  done ;;
*) echo "unknown step: $step"; exit 1 ;;
esac; done
