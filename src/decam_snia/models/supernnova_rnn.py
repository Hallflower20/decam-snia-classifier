"""SuperNNova recreation: Baseline BiGRU and variational MC-Dropout BiGRU (Möller & de Boissière 2020).

Inputs are nightly-pivoted step matrices ``x [B, L, D]`` with ``lengths [B]`` (see
:mod:`decam_snia.features.supernnova_features`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def length_mask(lengths: torch.Tensor, L: int) -> torch.Tensor:
    return torch.arange(L, device=lengths.device)[None, :] < lengths[:, None]


def masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp_min(1.0)


def predictive_summary(probs: torch.Tensor) -> dict:
    """``probs [T, B, C]`` → mean, std (of class-1 / Ia prob), entropy H(p̄), BALD MI."""
    eps = 1e-12
    mean = probs.mean(0)
    ent = -(mean * (mean + eps).log()).sum(-1)
    exp_ent = -(probs * (probs + eps).log()).sum(-1).mean(0)
    ia = probs[..., -1] if probs.shape[-1] == 2 else probs[..., 1:].sum(-1)
    return {"samples": probs, "mean": mean, "std": ia.std(0, unbiased=False), "entropy": ent,
            "mi": (ent - exp_ent).clamp_min(0.0)}


def _rnn_cls(rnn_type: str):
    return {"gru": nn.GRU, "lstm": nn.LSTM}[rnn_type]


class SuperNNovaBaselineRNN(nn.Module):
    """2-layer bidirectional GRU/LSTM → masked mean pooling → linear head (point estimate)."""

    def __init__(self, input_dim: int = 13, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 2,
                 dropout: float = 0.05, rnn_type: str = "gru"):
        super().__init__()
        self.rnn = _rnn_cls(rnn_type)(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                                      bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Linear(2 * hidden_dim, num_classes)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        packed = pack_padded_sequence(x, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        h, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
        return masked_mean(h, length_mask(lengths, L))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, lengths))

    @torch.no_grad()
    def predict_mc(self, x, lengths, n_samples: int = 1) -> dict:
        self.eval()
        p = F.softmax(self(x, lengths).float(), -1)[None]
        return predictive_summary(p)


class LockedDropout(nn.Module):
    """Variational (time-locked) dropout: one Bernoulli mask ``[B, 1, D]`` shared across all L steps.

    Active when ``self.training`` **or** when ``mc=True`` (MC-Dropout inference).
    """

    def __init__(self, p: float = 0.15):
        super().__init__()
        self.p = p
        self.mc = False
        self.last_mask: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (self.training or self.mc) or self.p <= 0:
            return x
        m = x.new_empty(x.shape[0], 1, x.shape[2]).bernoulli_(1 - self.p) / (1 - self.p)
        self.last_mask = m
        return x * m


class SuperNNovaMCDropoutRNN(nn.Module):
    """BiGRU with :class:`LockedDropout` on the input, between layers and before the head.

    ``predict_mc(x, lengths, n_samples=50)`` keeps dropout active at inference and returns the
    predictive mean, ``σ_p``, entropy and BALD mutual information.
    """

    def __init__(self, input_dim: int = 13, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 2,
                 p: float = 0.15, rnn_type: str = "gru"):
        super().__init__()
        cls = _rnn_cls(rnn_type)
        self.drop_in = LockedDropout(p)
        self.layers = nn.ModuleList()
        self.drops = nn.ModuleList()
        d = input_dim
        for _ in range(num_layers):
            self.layers.append(cls(d, hidden_dim, batch_first=True, bidirectional=True))
            self.drops.append(LockedDropout(p))
            d = 2 * hidden_dim
        self.head = nn.Linear(2 * hidden_dim, num_classes)

    def set_mc(self, flag: bool) -> None:
        for m in self.modules():
            if isinstance(m, LockedDropout):
                m.mc = flag

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        h = self.drop_in(x)
        lens = lengths.clamp_min(1).cpu()
        for rnn, drop in zip(self.layers, self.drops):
            packed = pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False)
            out, _ = rnn(packed)
            h, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
            h = drop(h)
        return masked_mean(h, length_mask(lengths, L))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, lengths))

    @torch.no_grad()
    def predict_mc(self, x: torch.Tensor, lengths: torch.Tensor, n_samples: int = 50) -> dict:
        self.eval()
        self.set_mc(True)
        try:
            probs = torch.stack([F.softmax(self(x, lengths).float(), -1) for _ in range(n_samples)])
        finally:
            self.set_mc(False)
        return predictive_summary(probs)


class AttnSuperNNovaRNN(nn.Module):
    """Round 1 BiGRU: 2-layer bidirectional GRU → [additive attention pool ‖ masked mean ‖ last step]
    → MLP head. Static per-object context (global ``log10 s_lc``, optional photometric host vector)
    is broadcast to every step by the caller, so the recurrent state can condition on it.
    """

    def __init__(self, input_dim: int = 15, hidden_dim: int = 64, num_layers: int = 2, num_classes: int = 4,
                 dropout: float = 0.2, rnn_type: str = "gru"):
        super().__init__()
        self.num_classes = num_classes
        self.rnn = _rnn_cls(rnn_type)(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                                      bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        d = 2 * hidden_dim
        self.att_W = nn.Linear(d, 64)
        self.att_v = nn.Linear(64, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, num_classes))

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        packed = pack_padded_sequence(x, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        h, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
        mask = length_mask(lengths, L)
        a = self.att_v(torch.tanh(self.att_W(h))).squeeze(-1).float().masked_fill(~mask, float("-inf"))
        alpha = torch.nan_to_num(torch.softmax(a, -1), nan=0.0).unsqueeze(-1).to(h.dtype)
        h_att = (alpha * h).sum(1)
        h_mean = masked_mean(h, mask)
        idx = (lengths.clamp_min(1) - 1).view(-1, 1, 1).expand(-1, 1, h.shape[-1])
        h_last = h.gather(1, idx).squeeze(1)
        return self.drop(torch.cat([h_att, h_mean, h_last], -1))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, lengths))
