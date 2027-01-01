# SparseModeBench

Code and data for the paper "SparseModeBench: Benchmarking Transportation Mode Detection under Sparse and
Irregular Passive Location-Based-Service (LBS) Observations".

![SparseModeBench framework](assets/framework.png)

## Install

```bash
pip install -r requirements.txt    # Python 3.11
```

## Data

**GeoLife.** Download [GeoLife 1.3](https://www.microsoft.com/en-us/download/details.aspx?id=52367), unzip it and run:

```bash
python -m sparsemodebench.data.geolife_raw --data-folder "Geolife Trajectories 1.3/Data" --out input/geolife/geolife_raw.csv
```

**rMove and Spectus.** These files are in `input/`. They have no coordinates, and the trip IDs are anonymized.
There is no need to unzip them.

| File | Content |
|---|---|
| `rmove/rmove.csv.zip` | Time, distance, speed and mode label of rMove trips |
| `spectus/record_counts.csv.zip` | Number of records in each 5-second bin of Spectus trips |
| `spectus/matches.csv.zip` | Which Spectus trip is used for each GeoLife trip in each repeat |

## Run

```bash
bash scripts/run_all.sh                                       # all experiments
python scripts/summarize.py outputs --out outputs/summary.csv # collect the scores
```

To run only some experiments, add their names, for example `bash scripts/run_all.sh dense fixed`.
`fixed`, `timing` and `transfer` use the output of the steps above them, and `rmove` uses the output of `dense`.

| Name | Experiment | Trips | Repeats |
|---|---|---|---|
| `dense` | Dense GeoLife | 9,347 | 1 |
| `fixed` | Fixed-interval downsampling, 5 to 300 seconds | 4,627 | 1 |
| `timing` | Spectus-like, Uniform and Clustered | about 8,500 | 30 |
| `transfer` | Train on dense GeoLife, test on the `timing` data | about 8,500 | 30 |
| `rmove` | Train and test on rMove, and transfer from dense GeoLife to rMove | 34,012 | 1 |

Each run saves its predictions and scores. Scores are given by window and by trip. The paper uses scores by trip
for `fixed` and scores by window for the other experiments. Scores can differ slightly from the paper because of
the GPU, the PyTorch version and GeoLife points with the same time.

To try the code without the real data, use a small artificial dataset:

```bash
python scripts/make_toy_data.py --out toy
WORK=toy REPEATS=1 bash scripts/run_all.sh
```

## Credits

- [SpeedTransformer](https://github.com/othmaneechc/SpeedTransformer) (MIT License): `geolife_raw.py`,
  `geolife_speed.py`, `windows.py`, `lstm.py`, `speedtransformer.py` and `deep.py` are adapted from this code or
  follow its method.
- [mode-analysis](https://github.com/UW-THINKlab/mode-analysis): processing of the rMove and Spectus data.
