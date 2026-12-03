"""Full-light-curve token Transformer for DECam v1 (multi-season, variable length, multi-task).

Differences from :class:`decam_snia.models.transformer.MaskedLightCurveTransformer` (Zenodo M4–M6):

* consumes the whole multi-season light curve (no 80-epoch crop; ``max_len`` ~256) with time measured from the first
  visible epoch (no peak anchor), continuous Fourier time encoding with periods 0.5–1000 d (seasons + AGN-like
  variability) plus a learned per-band embedding;
* 6 pre-norm encoder layers using PyTorch SDPA (flash / memory-efficient attention under bf16 autocast);
* heads: binary Ia logit, ``n_classes``-way multi-class (Ia / CC_II / CC_Ibc / Iax / 91bg / SLSN / TDE / AGN / ...),
  8 sim-truth aux regressions (z, absolute peak mags, A_V, x1, c; NaN-masked), and a masked-epoch reconstruction head
  for self-supervised pretraining (predicts the normalised flux of masked epochs from (Δt, band) queries).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from decam_snia.models.transformer import AttnPool, ContinuousTimeFourier

PAD_BAND = 4


class SeqTransformerV1(nn.Module):
    def __init__(self, n_feat: int = 4, n_global: int = 8, d_model: int = 128, n_heads: int = 4, n_layers: int = 6,
                 dim_ff: int = 512, dropout: float = 0.1, n_freq: int = 24, p_min: float = 0.5, p_max: float = 1000.0,
                 n_classes: int = 10, n_aux: int = 8, head_dropout: float = 0.1, **_):
        super().__init__()
        self.cfg = dict(n_feat=n_feat, n_global=n_global, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                        dim_ff=dim_ff, dropout=dropout, n_freq=n_freq, p_min=p_min, p_max=p_max, n_classes=n_classes,
                        n_aux=n_aux, head_dropout=head_dropout)
        self.feat = nn.Sequential(nn.Linear(n_feat, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.mask_vec = nn.Parameter(torch.randn(d_model) * 0.02)
        self.time_enc = ContinuousTimeFourier(d_model, n_freq, p_min, p_max)
        self.band_emb = nn.Embedding(5, d_model, padding_idx=PAD_BAND)
        self.tok_norm = nn.LayerNorm(d_model)
        self.cls0 = nn.Parameter(torch.randn(d_model) * 0.02)
        self.glob = nn.Linear(n_global, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.pool = AttnPool(d_model, 64)
        self.trunk = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.GELU(), nn.LayerNorm(d_model),
                                   nn.Dropout(head_dropout))
        self.head_bin = nn.Linear(d_model, 1)
        self.head_cls = nn.Linear(d_model, n_classes)
        self.head_aux = nn.Linear(d_model, n_aux)
        self.recon = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def encode(self, b: dict, masked: torch.Tensor | None = None):
        valid = b["valid"]
        x = self.feat(b["u"])
        if masked is not None:
            x = torch.where(masked.unsqueeze(-1), self.mask_vec.to(x.dtype).expand_as(x), x)
        band = torch.where(valid, b["band"], torch.full_like(b["band"], PAD_BAND))
        e = self.tok_norm(x + self.time_enc(b["dt"]).to(x.dtype) + self.band_emb(band))
        cls = (self.cls0 + self.glob(b["g"])).unsqueeze(1).to(e.dtype)
        h = torch.cat([cls, e], 1)
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        h = self.final_norm(self.encoder(h, src_key_padding_mask=pad))
        return h[:, 0], h[:, 1:]

    def forward(self, b: dict) -> dict:
        hc, H = self.encode(b)
        valid = b["valid"]
        ha, _ = self.pool(H, valid)
        m = valid.unsqueeze(-1).to(H.dtype)
        hm = (H * m).sum(1) / m.sum(1).clamp_min(1.0)
        z = self.trunk(torch.cat([hc, ha, hm], -1))
        return {"bin": self.head_bin(z).squeeze(-1), "cls": self.head_cls(z), "aux": self.head_aux(z), "z": z}

    def reconstruct(self, b: dict, masked: torch.Tensor) -> torch.Tensor:
        _, H = self.encode(b, masked)
        return self.recon(H).squeeze(-1)

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith(("trunk", "head_"))]
