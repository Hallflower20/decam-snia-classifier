"""Masked Light-Curve Transformer (ARCHITECTURE §4.2).

Batch contract (built by :mod:`decam_snia.training.pretrain_transformer`):

* ``dt [B, L]`` days relative to the unmasked-only anchor, ``band [B, L]`` (0..3, pad = 4)
* ``u [B, L, 5]`` continuous token features, ``valid [B, L]`` (True = real epoch)
* ``masked [B, L]`` (True = SSL-masked; flux features replaced by a learned ``[MASK]`` vector while
  ``(Δt, band)`` stay visible as query coordinates)
* ``gobs [B, 12]`` standardized global observables (from unmasked epochs only)

Latent vector for XGBoost (§4.2.5)::

    z(X) = LayerNorm(W_lat [h_CLS || AttnPool(H) || MeanPool(H)] + b_lat) ∈ R^64
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_BAND = 4


class ContinuousTimeFourier(nn.Module):
    """K log-spaced sinusoids (periods 0.5–500 d) → Linear → GELU → Linear (R^d_model)."""

    def __init__(self, d_model: int = 128, n_freq: int = 16, p_min: float = 0.5, p_max: float = 500.0):
        super().__init__()
        k = torch.arange(n_freq, dtype=torch.float32)
        omega = (2 * math.pi / p_min) * (p_min / p_max) ** (k / (n_freq - 1))
        self.register_buffer("omega", omega)
        self.proj = nn.Sequential(nn.Linear(2 * n_freq, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def basis(self, dt: torch.Tensor) -> torch.Tensor:
        ph = dt.unsqueeze(-1).float() * self.omega
        return torch.stack([ph.sin(), ph.cos()], -1).flatten(-2)  # [.., 2K] interleaved sin/cos

    def forward(self, dt: torch.Tensor) -> torch.Tensor:
        return self.proj(self.basis(dt))


class AttnPool(nn.Module):
    def __init__(self, d_model: int = 128, d_attn: int = 64):
        super().__init__()
        self.W = nn.Linear(d_model, d_attn)
        self.v = nn.Linear(d_attn, 1, bias=False)

    def forward(self, H: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.v(torch.tanh(self.W(H))).squeeze(-1).float()
        a = a.masked_fill(~valid, float("-inf"))
        alpha = torch.softmax(a, -1)
        alpha = torch.nan_to_num(alpha, nan=0.0)
        return (alpha.unsqueeze(-1).to(H.dtype) * H).sum(1), alpha


class MaskedLightCurveTransformer(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4, n_layers: int = 4, dim_ff: int = 512,
                 dropout: float = 0.1, n_freq: int = 16, p_min: float = 0.5, p_max: float = 500.0,
                 n_feat: int = 5, n_gobs: int = 12, d_latent: int = 64, num_classes: int = 2,
                 use_global_scale: bool = True, head_dropout: float = 0.2, band_pool: bool = False,
                 band_fallback: bool = False, **_):
        super().__init__()
        self.d_model, self.d_latent, self.num_classes = d_model, d_latent, num_classes
        self.use_global_scale = use_global_scale
        self.feat_mlp = nn.Sequential(nn.Linear(n_feat, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.mask_vec = nn.Parameter(torch.randn(d_model) * 0.02)
        self.time_enc = ContinuousTimeFourier(d_model, n_freq, p_min, p_max)
        self.band_emb = nn.Embedding(5, d_model, padding_idx=PAD_BAND)
        self.tok_norm = nn.LayerNorm(d_model)
        self.cls0 = nn.Parameter(torch.randn(d_model) * 0.02)
        self.W_g = nn.Linear(n_gobs, d_model)
        self.cls_norm = nn.LayerNorm(d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.recon_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2))
        self.attn_pool = AttnPool(d_model, 64)
        self.band_pool = band_pool
        if band_pool:  # per-band attention heads preserve colors / secondary i,z bumps
            self.band_pools = nn.ModuleList([AttnPool(d_model, 64) for _ in range(4)])
        self.W_lat = nn.Linear((7 if band_pool else 3) * d_model, d_latent)
        # Round 2: empty-band pooled slots fall back to the global attention summary (instead of
        # zeros) and a 4-d ``band_present`` flag enters the latent through ``W_bp``. Off by default,
        # so Round 1 checkpoints / shapes are unchanged (``W_bp`` is a new, zero-initialized layer).
        self.band_fallback = bool(band_fallback and band_pool)
        if self.band_fallback:
            self.W_bp = nn.Linear(4, d_latent)
            nn.init.zeros_(self.W_bp.weight)
            nn.init.zeros_(self.W_bp.bias)
        self.lat_norm = nn.LayerNorm(d_latent)
        self.head_dropout = nn.Dropout(head_dropout)
        self.cls_head = nn.Linear(d_latent, num_classes)

    # ------------------------------------------------------------------ embedding / encoder
    def embed(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        u, dt, band, valid = batch["u"], batch["dt"], batch["band"], batch["valid"]
        masked = batch.get("masked")
        feat = self.feat_mlp(u)
        if masked is not None:
            feat = torch.where(masked.unsqueeze(-1), self.mask_vec.to(feat.dtype).expand_as(feat), feat)
        band = torch.where(valid, band, torch.full_like(band, PAD_BAND))
        e = self.tok_norm(feat + self.time_enc(dt).to(feat.dtype) + self.band_emb(band))
        g = batch["gobs"]
        cls = self.cls0 + (self.W_g(g) if self.use_global_scale else 0.0 * self.W_g(g))
        cls = self.cls_norm(cls).unsqueeze(1)
        x = torch.cat([cls.to(e.dtype), e], 1)
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        return x, pad

    def encode(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(h_cls [B, d], H [B, L, d])``."""
        x, pad = self.embed(batch)
        h = self.final_norm(self.encoder(x, src_key_padding_mask=pad))
        return h[:, 0], h[:, 1:]

    # ------------------------------------------------------------------ SSL reconstruction
    def reconstruct(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Predicted ``(flux_norm_hat, log_scale_hat)`` for every token ``[B, L]``."""
        _, H = self.encode(batch)
        out = self.recon_head(H).float()
        return out[..., 0], out[..., 1]

    # ------------------------------------------------------------------ latent z + classifier
    def _latent(self, h_cls, H, valid, band=None) -> tuple[torch.Tensor, torch.Tensor]:
        h_attn, alpha = self.attn_pool(H, valid)
        m = valid.unsqueeze(-1).to(H.dtype)
        h_mean = (H * m).sum(1) / m.sum(1).clamp_min(1.0)
        parts = [h_cls, h_attn, h_mean]
        present = []
        if self.band_pool:
            for b, pool in enumerate(self.band_pools):
                vb = valid & (band == b)
                hb, _ = pool(H, vb)
                has = vb.any(1, keepdim=True).to(H.dtype)
                present.append(has)
                if self.band_fallback:
                    parts.append(hb * has + h_attn * (1 - has))
                else:
                    parts.append(hb * has)
        lat = self.W_lat(torch.cat(parts, -1))
        if self.band_fallback:
            lat = lat + self.W_bp(torch.cat(present, -1).to(lat.dtype))
        z = self.lat_norm(lat)
        return z, alpha

    def encode_latent(self, batch: dict, return_attn: bool = False):
        h_cls, H = self.encode(batch)
        z, alpha = self._latent(h_cls, H, batch["valid"], batch.get("band"))
        z = z.float()
        return (z, alpha) if return_attn else z

    def forward_classify(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_latent(batch)
        return self.cls_head(self.head_dropout(z)), z

    forward = forward_classify

    @torch.no_grad()
    def encode_latent_mc(self, batch: dict, n_samples: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
        """MC-dropout latent: returns ``(z̄ [B, 64], σ_z [B, 64])`` with dropout kept active."""
        was = self.training
        self.train()
        try:
            zs = torch.stack([self.encode_latent(batch) for _ in range(n_samples)])
        finally:
            self.train(was)
        return zs.mean(0), zs.std(0, unbiased=False)

    @torch.no_grad()
    def predict_mc(self, batch: dict, n_samples: int = 20) -> torch.Tensor:
        """MC-dropout class probabilities ``[T, B, C]`` from the linear head."""
        was = self.training
        self.train()
        try:
            ps = torch.stack([F.softmax(self.forward_classify(batch)[0].float(), -1) for _ in range(n_samples)])
        finally:
            self.train(was)
        return ps

    @torch.no_grad()
    def attention_maps(self, batch: dict) -> list[torch.Tensor]:
        """Per-layer self-attention weights ``[B, heads, L+1, L+1]`` (eval mode, for visualization)."""
        x, pad = self.embed(batch)
        maps = []
        for layer in self.encoder.layers:
            h = layer.norm1(x)
            a, w = layer.self_attn(h, h, h, key_padding_mask=pad, need_weights=True, average_attn_weights=False)
            maps.append(w)
            x = x + layer.dropout1(a)
            x = x + layer._ff_block(layer.norm2(x))
        return maps

    def backbone_parameters(self):
        head = set(id(p) for p in self.head_parameters())
        return [p for p in self.parameters() if id(p) not in head]

    def head_parameters(self):
        mods = [self.attn_pool, self.W_lat, self.lat_norm, self.cls_head]
        if self.band_pool:
            mods.append(self.band_pools)
        if self.band_fallback:
            mods.append(self.W_bp)
        return [p for m in mods for p in m.parameters()]


def ssl_loss(f_hat: torch.Tensor, s_hat: torch.Tensor, target: torch.Tensor, target_err: torch.Tensor,
             masked: torch.Tensor, loss_type: str = "huber", delta: float = 0.5) -> torch.Tensor:
    """Masked reconstruction loss on ``flux_norm`` at masked positions only."""
    m = masked
    if m.sum() == 0:
        return f_hat.sum() * 0.0
    f, t, e = f_hat[m].float(), target[m].float(), target_err[m].float()
    if loss_type == "huber":
        w = (1.0 / (e.pow(2) + 0.05 ** 2)).clamp(0.1, 100.0)
        return (w * F.huber_loss(f, t, reduction="none", delta=delta)).sum() / w.sum()
    if loss_type == "gaussian_nll":
        sig = F.softplus(s_hat[m].float()) + 1e-3
        var = sig.pow(2) + e.pow(2)
        return ((f - t).pow(2) / (2 * var) + 0.5 * var.log()).mean()
    raise ValueError(loss_type)
