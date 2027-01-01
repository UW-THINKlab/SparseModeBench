"""Train, validate and test the LSTM or SpeedTransformer.

Both models use the same windows, the same stopping rule and the same choice of the tested epoch:
at most 50 epochs, stop after 7 epochs without a lower validation loss, and test the epoch with
the lowest validation loss.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for repeatable GPU results

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..common import SEED, WINDOW
from ..scores import save_scores
from .lstm import LSTMClassifier
from .speedtransformer import SpeedTransformer
from .windows import Windows, build_windows

MAX_EPOCHS, PATIENCE = 50, 7
SETTINGS = {
    "lstm": {"model": LSTMClassifier, "optimizer": torch.optim.Adam, "lr": 5e-4, "batch": 128, "test_batch": 128, "clip": 5.0},
    "speedtransformer": {"model": SpeedTransformer, "optimizer": torch.optim.AdamW, "lr": 2e-4, "batch": 512, "test_batch": 1024, "clip": 1.0},
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def make_loader(data: Windows, batch: int, seed: int | None = None, workers: int = 4) -> DataLoader:
    """A seed means training data: the windows are shuffled."""
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(data, batch_size=batch, shuffle=seed is not None, generator=generator, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def forward(model: nn.Module, speed: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    padding = torch.arange(WINDOW)[None, :] >= lengths[:, None]
    return model(speed.to(DEVICE), lengths, padding.to(DEVICE))


def run_epoch(model: nn.Module, loader: DataLoader, loss_function: nn.Module, optimizer=None, clip: float = 0.0):
    """Return the mean loss and accuracy. Weights change only if an optimizer is given."""
    model.train(optimizer is not None)
    total = correct = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for speed, lengths, labels in loader:
            labels = labels.to(DEVICE)
            output = forward(model, speed, lengths)
            loss = loss_function(output, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            total += loss.item() * len(labels)
            correct += (output.argmax(1) == labels).sum().item()
            count += len(labels)
    return total / count, correct / count


def train(model: nn.Module, method: str, data: dict[str, Windows], out_dir: Path, seed: int, max_epochs: int = MAX_EPOCHS) -> None:
    s = SETTINGS[method]
    optimizer = s["optimizer"](model.parameters(), lr=s["lr"], weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    train_loader, val_loader = make_loader(data["train"], s["batch"], seed), make_loader(data["val"], s["batch"])
    best, waited, history = float("inf"), 0, []
    for epoch in range(1, max_epochs + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, loss_function, optimizer, s["clip"])
        val_loss, val_accuracy = run_epoch(model, val_loader, loss_function)
        history.append((epoch, train_loss, train_accuracy, val_loss, val_accuracy))
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val loss {val_loss:.4f}, val accuracy {val_accuracy:.4f}", flush=True)
        if val_loss < best:
            best, waited = val_loss, 0
            torch.save(model.state_dict(), out_dir / "best_model.pth")
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    columns = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"]
    pd.DataFrame(history, columns=columns).to_csv(out_dir / "history.csv", index=False)


@torch.no_grad()
def predict(model: nn.Module, method: str, data: Windows, encoder) -> pd.DataFrame:
    model.eval()
    codes = [forward(model, speed, lengths).argmax(1).cpu() for speed, lengths, _ in make_loader(data, SETTINGS[method]["test_batch"], workers=0)]
    table = pd.DataFrame(data.names, columns=["traj_id", "chunk", "window"])
    table["true_label"] = encoder.inverse_transform(data.labels)
    table["predicted_label"] = encoder.inverse_transform(torch.cat(codes).numpy())
    return table


def new_model(method: str, classes: int) -> nn.Module:
    model = SETTINGS[method]["model"](classes).to(DEVICE)
    if method == "speedtransformer":
        model.init_weights()  # after moving to the GPU, as in the reported runs
    return model


def load_model(method: str, model_dir: Path, encoder) -> nn.Module:
    model = SETTINGS[method]["model"](len(encoder.classes_)).to(DEVICE)
    model.load_state_dict(torch.load(model_dir / "best_model.pth", map_location=DEVICE, weights_only=True))
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=SETTINGS, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="use 1 or 2 for a quick check")
    args = parser.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data, scaler, encoder = build_windows(args.data, args.split_dir, ("train", "val", "test"))
    joblib.dump(scaler, args.out_dir / "scaler.joblib")
    joblib.dump(encoder, args.out_dir / "label_encoder.joblib")
    model = new_model(args.method, len(encoder.classes_))
    train(model, args.method, data, args.out_dir, args.seed, args.max_epochs)
    model = load_model(args.method, args.out_dir, encoder)
    save_scores(predict(model, args.method, data["test"], encoder), args.out_dir)


if __name__ == "__main__":
    main()
