"""SpeedTransformer. Adapted from https://github.com/othmaneechc/SpeedTransformer."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_length: int, base: float = 10000.0):
        super().__init__()
        inverse = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.einsum("i,j->ij", torch.arange(max_length, dtype=torch.float32), inverse)
        self.register_buffer("cos", torch.cos(angles).repeat_interleave(2, dim=-1), persistent=False)
        self.register_buffer("sin", torch.sin(angles).repeat_interleave(2, dim=-1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(-2)
        turned = torch.stack((-x[..., 1::2], x[..., ::2]), dim=-1).reshape_as(x)
        return x * self.cos[:length] + turned * self.sin[:length]


class FeedForward(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        inner = int((2.0 / 3.0) * 4.0 * d_model)
        self.up = nn.Linear(d_model, 2 * inner)
        self.down = nn.Linear(inner, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.up(x).chunk(2, -1)
        return self.down(self.drop(F.silu(gate) * value))


class GroupedAttention(nn.Module):
    def __init__(self, d_model: int, query_heads: int, kv_heads: int, dropout: float, rope: RotaryEmbedding):
        super().__init__()
        self.query_heads, self.kv_heads, self.head_dim = query_heads, kv_heads, d_model // query_heads
        self.q_proj = nn.Linear(d_model, query_heads * self.head_dim)
        self.k_proj = nn.Linear(d_model, kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, kv_heads * self.head_dim)
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.rope = rope

    def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q = self.q_proj(x).view(batch, length, self.query_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        repeat = self.query_heads // self.kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.head_dim**-0.5
        scores = scores.masked_fill(padding[:, None, None, :], float("-inf"))
        mixed = torch.matmul(self.attn_drop(torch.softmax(scores, dim=-1)), v)
        return self.proj_drop(self.out(mixed.transpose(1, 2).contiguous().view(batch, length, width)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, query_heads: int, kv_heads: int, dropout: float, rope: RotaryEmbedding):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = GroupedAttention(d_model, query_heads, kv_heads, dropout, rope)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), padding))
        return x + self.drop2(self.ffn(self.norm2(x)))


class Encoder(nn.Module):
    def __init__(self, layers: int, d_model: int, query_heads: int, kv_heads: int, dropout: float, max_length: int):
        super().__init__()
        rope = RotaryEmbedding(d_model // query_heads, max_length)
        self.layers = nn.ModuleList([EncoderLayer(d_model, query_heads, kv_heads, dropout, rope) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, padding)
        return self.final_norm(x)


class SpeedTransformer(nn.Module):
    def __init__(self, classes: int, d_model: int = 128, query_heads: int = 8, kv_heads: int = 4, layers: int = 4,
                 dropout: float = 0.1, max_length: int = 200):
        super().__init__()
        self.embedding = nn.Linear(1, d_model)
        self.encoder = Encoder(layers, d_model, query_heads, kv_heads, dropout, max_length)
        self.attention_weights_layer = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, classes)

    def init_weights(self) -> None:
        for name, parameter in self.named_parameters():
            if parameter.dim() > 1 and "weight" in name:
                nn.init.xavier_uniform_(parameter)
            elif "bias" in name:
                nn.init.zeros_(parameter)

    def forward(self, speed: torch.Tensor, lengths: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        x = self.encoder(self.embedding(speed), padding)
        scores = self.attention_weights_layer(x).squeeze(-1).masked_fill(padding, float("-inf"))
        pooled = torch.bmm(torch.softmax(scores, dim=-1).unsqueeze(1), x).squeeze(1)
        return self.classifier(self.dropout(pooled))
