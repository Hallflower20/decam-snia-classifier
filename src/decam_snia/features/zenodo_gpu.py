"""Vectorized (NumPy / on-GPU) feature builders for the Zenodo 3265189 memmap pipeline.

* :func:`gpu_tokenize` – exact batched re-implementation of
  :func:`~decam_snia.features.normalization.tokenize` (5-d tokens + ``Δt`` + 12-d ``g_obs``) from the
  scale-free token cache. With an ``unmasked`` set ``U`` the per-LC scale ``s_lc(U)``, the anchor
  ``t_anchor(U)`` and ``g_obs(U)`` are computed **from U only** (leakage-free masked SSL).
* :func:`snn_batch` – applies a fold-fit ``LogDtScaler`` to the raw ``Δt`` channel of the SNN step cache.
* :func:`gp_summary_features` – 73 fast summary statistics computed directly from the ``[10, 65]`` GP grid
  (no ``least_squares`` Bazin fits).
* :class:`ChunkedLoader` – shuffled mini-batches from on-disk memmaps via sorted chunk gathers.
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import torch

from decam_snia.features.physics_features import COLOR_PHASES, GRID_PHASES, SOFT
from decam_snia.features.tabular_features import TABULAR_NAMES

PAD_BAND = 4
FLUX_CLIP, ERR_MIN, SCALE_FLOOR = 50.0, 1e-6, 1e-3


# --------------------------------------------------------------------------------------------
# Transformer tokens
# --------------------------------------------------------------------------------------------
def gpu_tokenize(tok: torch.Tensor, dt: torch.Tensor, band: torch.Tensor, length: torch.Tensor, s0: torch.Tensor,
                 masked: torch.Tensor | None = None, anchor_shift: torch.Tensor | None = None) -> dict:
    """Batched :func:`tokenize` (``n_feat = 5``).

    ``tok [B, L, 4] = (flux/s0, fluxerr/s0, clean, detect)``, ``dt [B, L]`` (days from the full-set anchor),
    ``band [B, L]``, ``length [B]``, ``s0 [B]``; ``masked [B, L]`` (True = hidden from the encoder).
    Returns the model batch ``{dt, band, u, valid, masked, gobs_raw}``.
    """
    B, L = dt.shape
    f, e = tok[..., 0].float(), tok[..., 1].float()
    ar = torch.arange(L, device=dt.device)
    valid = ar[None, :] < length[:, None]
    masked = torch.zeros_like(valid) if masked is None else (masked & valid)
    U = valid & ~masked
    nan = torch.full_like(f, float("nan"))
    vals = torch.cat([torch.where(U, f.abs(), nan), torch.where(U, e, nan)], 1)
    q = torch.nanquantile(vals, 0.99, dim=1)
    s0f = s0.float()
    s_abs = torch.clamp(q * s0f, min=SCALE_FLOOR)
    s_rel = (s_abs / s0f)[:, None]
    fn = torch.clamp(f / s_rel, -FLUX_CLIP, FLUX_CLIP)
    en = torch.clamp(e / s_rel, ERR_MIN, FLUX_CLIP)
    ash = torch.asinh(f / (0.05 * s_rel))
    lsnr = torch.sign(f) * torch.log1p(f.abs() / e.clamp_min(1e-12))
    u = torch.stack([fn, en, ash, lsnr, tok[..., 2].float()], -1)
    u = torch.where(valid[..., None], u, torch.zeros_like(u))
    snr = torch.where(U, f / e.clamp_min(1e-12), torch.full_like(f, -float("inf")))
    ia = snr.argmax(1)
    t_anc = dt.gather(1, ia[:, None])
    if anchor_shift is not None:
        t_anc = t_anc + anchor_shift[:, None]
    dtn = torch.where(valid, dt - t_anc, torch.zeros_like(dt))
    # ---- g_obs(U)
    nU = U.sum(1).float()
    g = torch.zeros(B, 12, device=dt.device)
    g[:, 0] = torch.log10(s_abs)
    med = torch.nanquantile(torch.where(U, e * s0f[:, None], nan), 0.5, dim=1)
    g[:, 1] = torch.log10(med + 1e-3)
    for b in range(4):
        mb = U & (band == b)
        g[:, 2 + b] = mb.sum(1).float() / nU.clamp_min(1)
        pk = torch.where(mb, fn, torch.full_like(fn, -float("inf"))).amax(1)
        g[:, 6 + b] = torch.where(mb.any(1), pk, torch.zeros_like(pk))
    g[:, 10] = torch.log1p(nU)
    big = torch.full_like(dt, float("inf"))
    span = torch.where(U, dt, -big).amax(1) - torch.where(U, dt, big).amin(1)
    g[:, 11] = torch.log1p(span.clamp_min(0))
    bandv = torch.where(valid, band.long(), torch.full_like(band.long(), PAD_BAND))
    return {"dt": dtn, "band": bandv, "u": u, "valid": valid, "masked": masked, "gobs_raw": g}


def random_token_mask(length: torch.Tensor, L: int, ratio: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """``draw_mask`` vectorized: ``k = min(max(1, floor(ratio·n)), n-2)`` random valid tokens per row."""
    B = len(length)
    dev = length.device
    r = torch.rand(B, L, device=dev, generator=gen)
    valid = torch.arange(L, device=dev)[None] < length[:, None]
    r = torch.where(valid, r, torch.full_like(r, 2.0))
    rank = r.argsort(1).argsort(1)
    k = torch.clamp(torch.floor(ratio * length.float()).long().clamp_min(1), max=(length - 2).clamp_min(0))
    return (rank < k[:, None]) & valid


# --------------------------------------------------------------------------------------------
# SuperNNova steps
# --------------------------------------------------------------------------------------------
def fit_logdt(snn: np.ndarray, lens: np.ndarray, dt_ch: int = 8) -> tuple[float, float]:
    """``LogDtScaler`` moments of ``ln(Δt + 1e-5)`` over all valid steps of ``snn`` (fold-train rows only)."""
    s1 = s2 = 0.0
    n = 0
    for a in range(0, len(snn), 200_000):
        x = np.asarray(snn[a:a + 200_000, :, dt_ch], np.float64)
        ln = np.asarray(lens[a:a + 200_000])
        m = np.arange(x.shape[1])[None] < ln[:, None]
        v = np.log(x[m] + 1e-5)
        s1 += v.sum()
        s2 += (v * v).sum()
        n += v.size
    mu = s1 / n
    return float(mu), float(max(np.sqrt(max(s2 / n - mu * mu, 0.0)), 1e-6))


def snn_batch(x: torch.Tensor, lens: torch.Tensor, mu: float, sigma: float, dt_ch: int = 8) -> torch.Tensor:
    """Float32 step batch with ``ch8 = (ln(Δt + 1e-5) - μ) / σ`` on valid steps (0 on padding), trimmed to
    the longest sequence in the batch."""
    L = int(lens.max().clamp_min(1))
    x = x[:, :L].float().clone()
    valid = torch.arange(L, device=x.device)[None] < lens[:, None]
    ld = (torch.log(x[..., dt_ch].clamp_min(0) + 1e-5) - mu) / sigma
    x[..., dt_ch] = torch.where(valid, ld, torch.zeros_like(ld))
    return x


# --------------------------------------------------------------------------------------------
# GP-grid summary features (vectorized over N objects)
# --------------------------------------------------------------------------------------------
PAIRS = ((0, 1), (1, 2), (2, 3), (0, 2))
PAIR_NAMES = ("g_r", "r_i", "i_z", "g_i")
B4 = "griz"


def _gp_summary_names() -> list[str]:
    n = [f"gp_peak_mu_{b}" for b in B4] + [f"gp_peak_phase_{b}" for b in B4]
    n += [f"gp_lag_{b}_minus_r" for b in "giz"]
    n += [f"gp_rise_half_{b}" for b in B4] + [f"gp_fall_half_{b}" for b in B4] + [f"gp_fwhm_{b}" for b in B4]
    n += [f"gp_dm15_{b}" for b in B4]
    n += [f"gp_color_{p}_ph{ph:+d}" for ph in COLOR_PHASES for p in PAIR_NAMES]
    n += [f"gp_color_slope_{p}_0_30" for p in PAIR_NAMES]
    n += ["gp_bump_excess_i", "gp_bump_excess_z", "gp_bump_ratio_i", "gp_bump_ratio_z"]
    n += [f"gp_sd_peak_{b}" for b in B4] + [f"gp_sd_p20_{b}" for b in B4]
    n += ["gp_log10_s_peak_m2", "gp_oow_rms_fn"]
    n += [f"gp_decline_slope_30_60_{b}" for b in B4]
    return n


GP_SUMMARY_NAMES: tuple[str, ...] = tuple(_gp_summary_names())
TAB_FEATURE_NAMES: tuple[str, ...] = tuple(TABULAR_NAMES) + GP_SUMMARY_NAMES
assert len(GP_SUMMARY_NAMES) == 73 and len(TAB_FEATURE_NAMES) == 101


def _amag(f):
    return -2.5 / np.log(10) * np.arcsinh(np.asarray(f) / (2 * SOFT))


def _interp_rows(ph: np.ndarray, Y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Row-wise linear interpolation of ``Y [n, T]`` (common abscissa ``ph``) at per-row ``x [n]``."""
    x = np.clip(x, ph[0], ph[-1])
    j = np.clip(np.searchsorted(ph, x) - 1, 0, len(ph) - 2)
    w = (x - ph[j]) / (ph[j + 1] - ph[j])
    r = np.arange(len(Y))
    return (1 - w) * Y[r, j] + w * Y[r, j + 1]


def _half_crossings(ph, mu, k):
    """Linear-interp half-max crossing distances before / after per-row peak index ``k``."""
    n, T = mu.shape
    r = np.arange(n)
    pk = mu[r, k]
    half = 0.5 * pk
    below = mu < half[:, None]
    idx = np.arange(T)[None]
    pre = below & (idx < k[:, None])
    post = below & (idx > k[:, None])
    jp = np.where(pre.any(1), T - 1 - np.argmax(pre[:, ::-1], 1), -1)      # last below before peak
    jq = np.where(post.any(1), np.argmax(post, 1), -1)                      # first below after peak
    rise = np.full(n, np.nan)
    fall = np.full(n, np.nan)
    m = jp >= 0
    if m.any():
        j = jp[m]
        y0, y1 = mu[r[m], j], mu[r[m], j + 1]
        x = ph[j] + (half[m] - y0) * (ph[j + 1] - ph[j]) / (y1 - y0 + 1e-12)
        rise[m] = ph[k[m]] - x
    m = jq >= 0
    if m.any():
        j = jq[m]
        y0, y1 = mu[r[m], j - 1], mu[r[m], j]
        x = ph[j - 1] + (half[m] - y0) * (ph[j] - ph[j - 1]) / (y1 - y0 - 1e-12)
        fall[m] = x - ph[k[m]]
    return rise, fall


def gp_summary_features(G: np.ndarray, crop: int = 2) -> np.ndarray:
    """``[N, 73]`` summary statistics from GP grids ``G [N, 10, 65]`` (central 61 phases ``-30..+90`` d)."""
    G = np.asarray(G, np.float64)
    ph = GRID_PHASES[crop:len(GRID_PHASES) - crop]
    mu = G[:, 0:4, crop:G.shape[2] - crop]
    sd = G[:, 4:8, crop:G.shape[2] - crop]
    n = len(G)
    r = np.arange(n)
    cols = []
    k = mu.argmax(2)                                   # [n, 4]
    pk = np.take_along_axis(mu, k[..., None], 2)[..., 0]
    tpk = ph[k]
    cols += [pk[:, b] for b in range(4)] + [tpk[:, b] for b in range(4)]
    cols += [tpk[:, b] - tpk[:, 1] for b in (0, 2, 3)]
    rises, falls = [], []
    for b in range(4):
        ri, fa = _half_crossings(ph, mu[:, b], k[:, b])
        rises.append(ri)
        falls.append(fa)
    cols += rises + falls + [ri + fa for ri, fa in zip(rises, falls)]
    for b in range(4):
        m15 = _interp_rows(ph, mu[:, b], tpk[:, b] + 15.0)
        cols.append(_amag(m15) - _amag(pk[:, b]))
    amag = _amag(mu)
    cph = {}
    for p in COLOR_PHASES:
        x = np.full(n, float(p))
        cph[p] = [_interp_rows(ph, amag[:, b], x) for b in range(4)]
    for p in COLOR_PHASES:
        for (a, b) in PAIRS:
            cols.append(cph[p][a] - cph[p][b])
    for (a, b) in PAIRS:
        cols.append(((cph[30][a] - cph[30][b]) - (cph[0][a] - cph[0][b])) / 30.0)
    w = (ph >= 15) & (ph <= 45)
    for b in (2, 3):
        m10 = _interp_rows(ph, mu[:, b], np.full(n, 10.0))
        m50 = _interp_rows(ph, mu[:, b], np.full(n, 50.0))
        line = m10[:, None] + (m50 - m10)[:, None] * (ph[w] - 10.0)[None] / 40.0
        cols.append((mu[:, b][:, w] - line).mean(1))
    for b in (2, 3):
        cols.append(mu[:, b][:, w].max(1) / np.maximum(np.abs(pk[:, b]), 1e-3))
    cols += [sd[r, b, k[:, b]] for b in range(4)]
    cols += [_interp_rows(ph, sd[:, b], tpk[:, b] + 20.0) for b in range(4)]
    cols += [G[:, 8, crop], G[:, 9, crop]]
    for b in range(4):
        a30 = _interp_rows(ph, amag[:, b], np.full(n, 30.0))
        a60 = _interp_rows(ph, amag[:, b], np.full(n, 60.0))
        cols.append((a60 - a30) / 30.0)
    X = np.stack(cols, 1).astype(np.float32)
    assert X.shape[1] == len(GP_SUMMARY_NAMES)
    return X


# --------------------------------------------------------------------------------------------
# Chunked memmap batch loader
# --------------------------------------------------------------------------------------------
class ChunkedLoader:
    """Shuffled batches from memmapped arrays without random single-row reads.

    Each epoch the index set is permuted, split into chunks of ``chunk`` rows; every chunk is **sorted**
    (sequential page reads), gathered from each array, shuffled again in memory and yielded as
    ``batch_size`` slices. A background thread prefetches ``prefetch`` chunks.
    """

    def __init__(self, arrays: dict, idx: np.ndarray, batch_size: int, shuffle: bool = True, seed: int = 0,
                 chunk: int = 131072, prefetch: int = 2, drop_last: bool = False):
        self.arrays, self.idx = arrays, np.asarray(idx, np.int64)
        self.bs, self.shuffle, self.chunk, self.prefetch, self.drop_last = batch_size, shuffle, chunk, prefetch, drop_last
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        n = len(self.idx)
        return n // self.bs if self.drop_last else (n + self.bs - 1) // self.bs

    def _chunks(self):
        idx = self.rng.permutation(self.idx) if self.shuffle else self.idx
        for a in range(0, len(idx), self.chunk):
            c = idx[a:a + self.chunk]
            order = np.argsort(c, kind="stable")
            cs = c[order]
            data = {k: np.ascontiguousarray(v[cs]) for k, v in self.arrays.items()}
            if self.shuffle:
                p = self.rng.permutation(len(cs))
                data = {k: v[p] for k, v in data.items()}
                cs = cs[p]
            data["_idx"] = cs
            yield data

    def __iter__(self):
        q: queue.Queue = queue.Queue(self.prefetch)
        sentinel = object()

        def work():
            try:
                for d in self._chunks():
                    q.put(d)
            finally:
                q.put(sentinel)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        carry = None
        while True:
            d = q.get()
            if d is sentinel:
                break
            if carry is not None:
                d = {k: np.concatenate([carry[k], d[k]]) for k in d}
                carry = None
            n = len(d["_idx"])
            full = (n // self.bs) * self.bs
            for s in range(0, full, self.bs):
                yield {k: v[s:s + self.bs] for k, v in d.items()}
            if full < n:
                carry = {k: v[full:] for k, v in d.items()}
        if carry is not None and not self.drop_last and len(carry["_idx"]):
            yield carry
        th.join()


# --------------------------------------------------------------------------------------------
# GP-grid augmentation (vectorized form of ``curriculum.grid_augment``) + crops
# --------------------------------------------------------------------------------------------
GRID_LEN = 61


def crop_grid(x: torch.Tensor, off: torch.Tensor | int = 0, margin: int = 2) -> torch.Tensor:
    """``[B, C, 65] → [B, C, 61]`` starting at ``margin + off`` (per-row ``off`` allowed)."""
    if isinstance(off, int):
        return x[:, :, margin + off: margin + off + GRID_LEN]
    idx = (margin + off)[:, None] + torch.arange(GRID_LEN, device=x.device)[None, :]
    return torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))


def grid_augment_fast(x: torch.Tensor, gen: torch.Generator, p_band: float = 0.15, p_pre: float = 0.15,
                      max_shift: int = 2) -> torch.Tensor:
    """Same augmentation family as :func:`decam_snia.training.curriculum.grid_augment` (±4 d phase jitter,
    random 1–2 band dropout with μ→0 / σ→2, pre-peak masking with cut ``U(-5, +15)`` d) without
    per-row Python loops. ``gen`` must live on ``x.device``."""
    B, dev = x.shape[0], x.device
    off = torch.randint(-max_shift, max_shift + 1, (B,), generator=gen, device=dev)
    x = crop_grid(x, off).clone()
    sel = torch.rand(B, generator=gen, device=dev) < p_band
    nb = 1 + (torch.rand(B, generator=gen, device=dev) < 0.5).long()
    rank = torch.rand(B, 4, generator=gen, device=dev).argsort(1).argsort(1)
    drop = sel[:, None] & (rank < nb[:, None])                       # [B, 4]
    sel2 = torch.rand(B, generator=gen, device=dev) < p_pre
    cut = -5.0 + 20.0 * torch.rand(B, generator=gen, device=dev)
    phases = -30.0 + 2.0 * torch.arange(GRID_LEN, device=dev)
    pre = sel2[:, None] & (phases[None] < cut[:, None])             # [B, 61]
    m = drop[:, :, None] | pre[:, None, :]                          # [B, 4, 61]
    x[:, 0:4] = torch.where(m, torch.zeros_like(x[:, 0:4]), x[:, 0:4])
    x[:, 4:8] = torch.where(m, torch.full_like(x[:, 4:8], 2.0), x[:, 4:8])
    return x


# --------------------------------------------------------------------------------------------
# Platt calibration (fit on the fold's early-stopping rows only)
# --------------------------------------------------------------------------------------------
def fit_platt(z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """``(a, b)`` minimizing the NLL of ``sigmoid(a·z + b)``."""
    from scipy.optimize import minimize
    z = np.asarray(z, np.float64)
    y = np.asarray(y, np.float64)

    def f(p):
        t = p[0] * z + p[1]
        nll = np.logaddexp(0.0, t) - y * t
        g = 1.0 / (1.0 + np.exp(-t)) - y
        return nll.mean(), np.array([(g * z).mean(), g.mean()])

    r = minimize(f, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    return float(r.x[0]), float(r.x[1])


def logit_np(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def sigmoid_np(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))
