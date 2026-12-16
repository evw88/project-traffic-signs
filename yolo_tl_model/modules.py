"""Transformer and LSTM modules for YOLO feature enhancement."""
from __future__ import annotations

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """Multi-head self-attention block over spatial feature tokens (C,H,W)."""

    def __init__(self, channels: int, nhead: int = 4, num_layers: int = 1, dim_ff: int = 256, dropout: float = 0.1):
        super().__init__()
        nhead = min(nhead, channels) if channels > 0 else nhead
        layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,C,H,W)
        b, c, h, w = x.shape
        tok = x.flatten(2).transpose(1, 2)  # (B, HW, C)
        tok = self.encoder(tok)
        tok = self.norm(tok)
        return tok.transpose(1, 2).reshape(b, c, h, w)


class TemporalLSTM(nn.Module):
    """Temporal LSTM over a sequence of feature vectors (B,T,D) -> last hidden state."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden_dim = hidden_dim

    def forward(self, seq: torch.Tensor, hidden=None):
        # seq: (B,T,D)
        out, h = self.lstm(seq, hidden)
        return out[:, -1, :], h
