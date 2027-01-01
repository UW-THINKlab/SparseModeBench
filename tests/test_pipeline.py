"""Small tests on made-up data."""
import numpy as np
import pandas as pd
import pytest
import torch

from sparsemodebench.common import MODES, window_ranges, write_ids
from sparsemodebench.data.geolife_speed import compute_speeds
from sparsemodebench.data.prepare import prepare_rmove
from sparsemodebench.data.sampling import PATTERNS, arrange, fixed_interval, nearest_unused
from sparsemodebench.models import deep
from sparsemodebench.models.classical import feature_table
from sparsemodebench.models.windows import build_windows
from sparsemodebench.scores import vote


def raw_points(modes):
    rng = np.random.default_rng(1)
    rows = []
    for trip, mode in enumerate(modes):
        steps = np.r_[0.0, 0.0, rng.uniform(0, 0.02, 20), 1.0]  # standing still, moving, one very large jump
        rows += [(f"({x}, 39.9)", f"trip_{trip}", 5 * i, mode) for i, x in enumerate(116 + np.cumsum(steps))]
    return pd.DataFrame(rows, columns=["Coordinate", "Trip_id", "Time", "Mode"])


def test_geolife_records_do_not_depend_on_the_mode():
    a, b = compute_speeds(raw_points(MODES)), compute_speeds(raw_points(MODES[::-1]))
    pd.testing.assert_frame_equal(a.drop(columns="label"), b.drop(columns="label"))
    assert (a["speed"] == 0).any() and a["speed"].max() > 350


def test_rmove_has_one_limit_for_all_modes():
    speeds = [0.0, 10.0, 350.0, 350.1, 1e6, 20.0]
    make = lambda mode: pd.DataFrame({"traj_id": "a", "time_diff": 0.01, "distance": 1.0, "speed": speeds, "label": mode})
    for mode in ("walk", "car", "rail"):
        assert prepare_rmove(make(mode))["speed"].tolist() == [0.0, 10.0, 350.0, 20.0]
    assert prepare_rmove(make("boat")).empty


def test_window_ranges():
    assert list(window_ranges(3)) == [(0, 3)]
    assert list(window_ranges(200)) == [(0, 200)]
    assert list(window_ranges(260)) == [(0, 200), (50, 250), (100, 260)]


def test_fixed_interval_keeps_the_middle_point():
    assert fixed_interval(np.array([1.0, 4.9, 6.0, 9.5, 12.0]), 5).tolist() == [0, 2, 4]


def test_patterns_keep_the_number_of_records():
    for pattern in PATTERNS:
        times = arrange(3, 60.0, pattern, np.array([0.05, 0.1, 0.2]), np.random.default_rng(0))
        assert len(times) == 3 and times.min() >= 0 and times.max() < 60
    assert np.ptp(arrange(5, 300.0, "clustered", np.zeros(5), np.random.default_rng(0))) <= 10.001
    assert nearest_unused(np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.1, 1.2])).tolist() == [0, 1, 2]


def test_vote_counts_each_trip_once():
    table = pd.DataFrame({"traj_id": list("aaab"), "true_label": ["bus"] * 3 + ["car"], "predicted_label": ["bus", "bus", "car", "car"]})
    assert vote(table).set_index("traj_id")["predicted_label"].to_dict() == {"a": "bus", "b": "car"}


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    rows, parts = [], {"train": set(), "val": set(), "test": set()}
    for i in range(30):
        mode, trip = MODES[i % 5], f"t{i:02d}"
        parts["train" if i < 20 else "val" if i < 25 else "test"].add(trip)
        for value in rng.normal(10 * (i % 5) + 5, 1, 10 + 20 * i):
            rows.append((trip, 1.0, 1.0, abs(value), mode))
    path = tmp_path / "prepared.csv"
    pd.DataFrame(rows, columns=["traj_id", "time_diff", "distance", "speed", "label"]).to_csv(path, index=False)
    for part, ids in parts.items():
        write_ids(tmp_path / f"{part}_ids.txt", ids)
    return path, tmp_path, parts


def test_all_methods_use_the_same_windows(dataset):
    path, split, parts = dataset
    data, scaler, _ = build_windows(path, split, ("test",))
    table = feature_table(pd.read_csv(path), parts["test"])
    assert len(table) == len(data["test"])
    assert table["point_count"].astype(int).tolist() == data["test"].lengths
    train = pd.read_csv(path).query("traj_id in @parts['train']")["speed"]
    assert scaler.mean_[0] == pytest.approx(train.mean())  # the scaler sees training trips only


def test_epoch_with_lowest_validation_loss_is_saved(tmp_path, monkeypatch):
    model, losses, step = torch.nn.Linear(1, 1, bias=False), iter([0.9, 0.4, 0.6, 0.7, 0.1]), iter(range(1, 9))

    def fake_epoch(model, loader, loss_function, optimizer=None, clip=0.0):
        if optimizer is not None:
            model.weight.data.fill_(next(step))
            return 0.0, 0.0
        return next(losses), 0.0

    monkeypatch.setattr(deep, "run_epoch", fake_epoch)
    monkeypatch.setattr(deep, "make_loader", lambda *a, **k: None)
    monkeypatch.setattr(deep, "PATIENCE", 2)
    deep.train(model, "lstm", {"train": None, "val": None}, tmp_path, 0)
    assert torch.load(tmp_path / "best_model.pth", weights_only=True)["weight"].item() == 2
