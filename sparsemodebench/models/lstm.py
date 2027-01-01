"""Two-direction LSTM with attention. Adapted from https://github.com/othmaneechc/SpeedTransformer."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class Attention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention_layer = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.Tanh(), nn.Linear(hidden_size, 1))

    def forward(self, outputs: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        scores = self.attention_layer(outputs).squeeze(-1).masked_fill(padding, -1e9)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return torch.sum(outputs * weights, dim=1)


class LSTMClassifier(nn.Module):
    def __init__(self, classes: int, hidden_size: int = 256, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_size, layers, batch_first=True, dropout=dropout, bidirectional=True)
        self.attention = Attention(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, classes)

    def forward(self, speed: torch.Tensor, lengths: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(speed, lengths.cpu(), batch_first=True, enforce_sorted=False)
        outputs, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=speed.size(1))
        return self.fc(self.dropout(self.attention(outputs, padding)))
