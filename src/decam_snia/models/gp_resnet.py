"""GP-ResNet1D (Round 2): multi-scale 1-D residual CNN over the cached GP grid.

Input ``x [B, 10, 61]``: 4 GP posterior means + 4 GP posterior σ (units of ``s_peak``) on
``Δt ∈ [-30, +90]`` d (2-d steps) around the GP peak, plus the constant ``log10(s_peak) - 2`` and
``oow_rms_fn`` channels (see :func:`decam_snia.features.physics_features.gp_grid`).

Architecture: 1×1 stem → 3 residual blocks (parallel ``k=3`` and ``k=7`` convolutions, GroupNorm,
GELU, 1×1 merge) → global average + max pooling → (optional) **late-fusion** context MLP
(2 layers, 32-d, dropout 0.3, applied *after* temporal pooling – context is never broadcast over
time steps) → linear 4-class head (``0 SNIa, 1 CC_II, 2 CC_Ibc, 3 PecIa``).

Round 3: optional Stage-2 auxiliary physics head (``aux_dim``; ``Linear(2·hid, aux_dim)`` on the
pooled light-curve embedding, trained only on simulations) and :class:`GPPatchTransformer`, a
patch-Transformer over a deterministic 21-channel expansion of the same GP grid
(:func:`make_21ch_gp_grid`). Both models' ``forward(x, ctx, return_aux=False)`` share one signature.

Round 4: ``GPResNet1D(use_21ch=True)`` (``arch="resnet21"``) and :class:`GPBiGRUAttn` (``arch="bigru"``);
every architecture exposes ``embed(x)`` and a context-free ``forward_lc(x)`` used by
:class:`~decam_snia.training.curriculum.ZeroInitResidualHost`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleBlock(nn.Module):
    def __init__(self, hid: int = 64, dropout: float = 0.1):
        super().__init__()
        self.c3 = nn.Conv1d(hid, hid, 3, padding=1)
        self.c7 = nn.Conv1d(hid, hid, 7, padding=3)
        self.n1 = nn.GroupNorm(8, 2 * hid)
        self.merge = nn.Conv1d(2 * hid, hid, 1)
        self.n2 = nn.GroupNorm(8, hid)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.act(self.n1(torch.cat([self.c3(x), self.c7(x)], 1)))
        h = self.n2(self.merge(self.drop(h)))
        return self.act(x + h)


class GPResNet1D(nn.Module):
    """GP-grid ResNet. Default (Round 2/3): 10-channel stem, ``[mean, max]`` pooling (``2·hid``).

    Round 4 (``use_21ch=True``): :func:`make_21ch_gp_grid` expansion → multi-scale residual trunk →
    ``[mean, max, AttnPool]`` (``3·hid``) → ``Linear(3·hid, proj) + GELU`` (as :class:`GPPatchTransformer`);
    the aux head and the classifier then sit on the ``proj``-d embedding.
    """

    def __init__(self, in_ch: int = 10, hid: int = 64, n_blocks: int = 3, num_classes: int = 4, ctx_dim: int = 0,
                 ctx_hidden: int = 32, ctx_dropout: float = 0.3, head_dropout: float = 0.2, dropout: float = 0.1,
                 aux_dim: int = 0, use_21ch: bool = False, proj: int = 128):
        super().__init__()
        self.aux_dim, self.use_21ch = aux_dim, use_21ch
        if use_21ch:
            assert in_ch == 10, "use_21ch expands the 10-channel GP grid internally"
            self.attn_pool = AttnPool(hid)
            self.proj = nn.Sequential(nn.Linear(3 * hid, proj), nn.GELU())
            emb = proj
        else:
            emb = 2 * hid
        self.emb_dim = emb
        if aux_dim:
            self.aux_head = nn.Linear(emb, aux_dim)
        self.stem = nn.Sequential(nn.Conv1d(N_CH_21 if use_21ch else in_ch, hid, 1), nn.GELU())
        self.blocks = nn.Sequential(*[MultiScaleBlock(hid, dropout) for _ in range(n_blocks)])
        self.ctx_dim = ctx_dim
        if ctx_dim:
            self.ctx = nn.Sequential(nn.Linear(ctx_dim, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout),
                                     nn.Linear(ctx_hidden, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout))
        self.head_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(emb + (ctx_hidden if ctx_dim else 0), num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_21ch:
            h = self.blocks(self.stem(make_21ch_gp_grid(x)))
            return self.proj(torch.cat([h.mean(-1), h.amax(-1), self.attn_pool(h.transpose(1, 2))], 1))
        h = self.blocks(self.stem(x))
        return torch.cat([h.mean(-1), h.amax(-1)], 1)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None, return_aux: bool = False):
        e = self.embed(x)
        z = torch.cat([e, self.ctx(ctx)], 1) if self.ctx_dim else e
        logits = self.head(self.head_drop(z))
        if return_aux:
            return logits, (self.aux_head(e) if self.aux_dim else None)
        return logits

    def forward_lc(self, x: torch.Tensor) -> torch.Tensor:
        """Pure light-curve logits (requires ``ctx_dim == 0``)."""
        assert not self.ctx_dim, "forward_lc needs a context-free model"
        return self.head(self.head_drop(self.embed(x)))


# --------------------------------------------------------------------------------------------
# Round 3: GP patch Transformer
# --------------------------------------------------------------------------------------------
N_CH_21 = 21


def make_21ch_gp_grid(x: torch.Tensor) -> torch.Tensor:
    """Deterministic expansion of the 10-channel GP grid ``[B, 10, L]`` → ``[B, 21, L]``.

    ``4 μ`` + ``4 σ`` + ``3`` smoothed asinh colours (``μ_g-μ_r, μ_r-μ_i, μ_i-μ_z``, 3-tap mean) +
    ``4`` temporal derivatives ``dμ/dt`` (central differences per 2-d step, ×5) + ``4`` certainties
    ``1 / (1 + 2σ)`` + the ``2`` global channels. Pure tensor ops, no learned / fitted statistics.
    """
    mu, sd, glob = x[:, 0:4], x[:, 4:8], x[:, 8:10]
    col = torch.stack([mu[:, 0] - mu[:, 1], mu[:, 1] - mu[:, 2], mu[:, 2] - mu[:, 3]], 1)
    col = F.avg_pool1d(col, 3, stride=1, padding=1, count_include_pad=False)
    col = torch.asinh(3.0 * col) / 2.0
    d = torch.zeros_like(mu)
    d[..., 1:-1] = 0.5 * (mu[..., 2:] - mu[..., :-2])
    d[..., 0] = mu[..., 1] - mu[..., 0]
    d[..., -1] = mu[..., -1] - mu[..., -2]
    cert = 1.0 / (1.0 + 2.0 * sd.clamp_min(0.0))
    return torch.cat([mu, sd, col, 5.0 * d, cert, glob], 1)


class AttnPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q = nn.Linear(d, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:   # h [B, T, d]
        a = torch.softmax(self.q(h).squeeze(-1), -1)
        return torch.einsum("bt,btd->bd", a, h)


class GPPatchTransformer(nn.Module):
    """Patch Transformer over the 21-channel GP grid.

    ``[B, 10, 61]`` → :func:`make_21ch_gp_grid` → strided conv stem (``21 → d_model``, ``k=3, s=2``:
    61 → 31 four-day patches) + learnable positional embedding → ``n_layers`` Pre-LN
    ``TransformerEncoder`` → ``[mean, max, attention]`` pooling → ``Linear(3d, proj)`` → (optional)
    late-fusion context MLP → 4-class head; optional Stage-2 ``aux_head`` on the projected embedding.
    """

    def __init__(self, in_ch: int = 10, d_model: int = 64, n_layers: int = 3, nhead: int = 4, dim_ff: int = 128,
                 dropout: float = 0.15, seq_len: int = 61, proj: int = 128, num_classes: int = 4, ctx_dim: int = 0,
                 ctx_hidden: int = 32, ctx_dropout: float = 0.3, head_dropout: float = 0.2, aux_dim: int = 0):
        super().__init__()
        assert in_ch == 10, "GPPatchTransformer expands the 10-channel GP grid internally"
        self.stem = nn.Sequential(nn.Conv1d(N_CH_21, d_model, 3, stride=2, padding=1), nn.GELU())
        n_tok = (seq_len + 2 - 3) // 2 + 1
        self.n_tok = n_tok
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.attn_pool = AttnPool(d_model)
        self.proj = nn.Sequential(nn.Linear(3 * d_model, proj), nn.GELU())
        self.ctx_dim, self.aux_dim = ctx_dim, aux_dim
        if ctx_dim:
            self.ctx = nn.Sequential(nn.Linear(ctx_dim, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout),
                                     nn.Linear(ctx_hidden, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout))
        if aux_dim:
            self.aux_head = nn.Linear(proj, aux_dim)
        self.head_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(proj + (ctx_hidden if ctx_dim else 0), num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(make_21ch_gp_grid(x)).transpose(1, 2)       # [B, T, d]
        h = self.norm(self.encoder(h + self.pos[:, : h.shape[1]]))
        return self.proj(torch.cat([h.mean(1), h.amax(1), self.attn_pool(h)], 1))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None, return_aux: bool = False):
        e = self.embed(x)
        z = torch.cat([e, self.ctx(ctx)], 1) if self.ctx_dim else e
        logits = self.head(self.head_drop(z))
        if return_aux:
            return logits, (self.aux_head(e) if self.aux_dim else None)
        return logits

    def forward_lc(self, x: torch.Tensor) -> torch.Tensor:
        """Pure light-curve logits (requires ``ctx_dim == 0``)."""
        assert not self.ctx_dim, "forward_lc needs a context-free model"
        return self.head(self.head_drop(self.embed(x)))


# --------------------------------------------------------------------------------------------
# Round 4: bidirectional GRU with attention pooling over the 21-channel GP grid
# --------------------------------------------------------------------------------------------
class GPBiGRUAttn(nn.Module):
    """``[B, 10, 61]`` → :func:`make_21ch_gp_grid` → ``Conv1d(21→64, k=3) + GELU + GroupNorm(8, 64)`` →
    2-layer bidirectional ``GRU(64, 64)`` → ``LayerNorm(128)`` → ``[mean, max, AttnPool]`` (384-d) →
    ``Linear(384, proj) + GELU`` → (optional) late-fusion context MLP → 4-class head; optional Stage-2
    ``aux_head`` on the projected embedding."""

    def __init__(self, in_ch: int = 10, conv_ch: int = 64, gru_hidden: int = 64, n_layers: int = 2,
                 dropout: float = 0.15, proj: int = 128, num_classes: int = 4, ctx_dim: int = 0, ctx_hidden: int = 32,
                 ctx_dropout: float = 0.3, head_dropout: float = 0.2, aux_dim: int = 0):
        super().__init__()
        assert in_ch == 10, "GPBiGRUAttn expands the 10-channel GP grid internally"
        self.conv = nn.Sequential(nn.Conv1d(N_CH_21, conv_ch, 3, padding=1), nn.GELU(), nn.GroupNorm(8, conv_ch))
        self.gru = nn.GRU(conv_ch, gru_hidden, num_layers=n_layers, batch_first=True, bidirectional=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        d = 2 * gru_hidden
        self.norm = nn.LayerNorm(d)
        self.attn_pool = AttnPool(d)
        self.proj = nn.Sequential(nn.Linear(3 * d, proj), nn.GELU())
        self.ctx_dim, self.aux_dim, self.emb_dim = ctx_dim, aux_dim, proj
        if ctx_dim:
            self.ctx = nn.Sequential(nn.Linear(ctx_dim, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout),
                                     nn.Linear(ctx_hidden, ctx_hidden), nn.GELU(), nn.Dropout(ctx_dropout))
        if aux_dim:
            self.aux_head = nn.Linear(proj, aux_dim)
        self.head_drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(proj + (ctx_hidden if ctx_dim else 0), num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(make_21ch_gp_grid(x)).transpose(1, 2)       # [B, T, 64]
        h, _ = self.gru(h.contiguous())
        h = self.norm(h)
        return self.proj(torch.cat([h.mean(1), h.amax(1), self.attn_pool(h)], 1))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None, return_aux: bool = False):
        e = self.embed(x)
        z = torch.cat([e, self.ctx(ctx)], 1) if self.ctx_dim else e
        logits = self.head(self.head_drop(z))
        if return_aux:
            return logits, (self.aux_head(e) if self.aux_dim else None)
        return logits

    def forward_lc(self, x: torch.Tensor) -> torch.Tensor:
        """Pure light-curve logits (requires ``ctx_dim == 0``)."""
        assert not self.ctx_dim, "forward_lc needs a context-free model"
        return self.head(self.head_drop(self.embed(x)))


def _resnet21(**kw):
    return GPResNet1D(use_21ch=True, **kw)


GP_ARCHS = {"resnet": GPResNet1D, "patch": GPPatchTransformer, "resnet21": _resnet21, "bigru": GPBiGRUAttn}


def make_gp_model(arch: str = "resnet", **kw) -> nn.Module:
    return GP_ARCHS[arch](**kw)
