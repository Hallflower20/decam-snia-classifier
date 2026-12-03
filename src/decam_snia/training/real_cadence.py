"""Real-DES cadence transplant for simulated light curves (training-time augmentation; no labels involved).

SNANA DES sims draw their epochs from the real observing log, so a simulated light curve in field F lies on the
same nights as real DES light curves in F, but it keeps more of them (no CCD gaps, failed subtractions or flag
rejections) and a tidier window. ``RealCadenceLibrary.transplant`` picks a real "donor" light curve in the same
field whose peak lies within ``dpeak`` days of the simulated one and keeps only the simulated epochs whose
(night, band) the donor actually has. The simulated fluxes are untouched; optionally the flux errors are raised to
the donor's sky-limited level (with matching extra Gaussian noise) when the donor is noisier.

Because a simulated cadence is itself a real LIBID cadence, a strict (night, band) intersection thins twice. The
default therefore transplants the donor's *window and gap structure*: a simulated epoch survives when the donor
observed within ``tol_days`` of that night, and epochs the donor lacks in that exact (night, band) are dropped
with probability ``p_band_drop``.

Only unlabeled real quantities are used: MJD, band, FLUXCALERR, field and the flux-maximum epoch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

NIGHT_SHIFT = 0.3          # DECam nights span MJD x.95 – (x+1).45; floor(mjd + 0.3) is constant within a night


def night_code(mjd, band) -> np.ndarray:
    return (np.floor(np.asarray(mjd, np.float64) + NIGHT_SHIFT).astype(np.int64) * 4 + np.asarray(band, np.int64))


class RealCadenceLibrary:
    def __init__(self, fields, centers, peak, off, code, err, flux, order_by_field):
        self.fields, self.centers = fields, centers          # [F] names, [F, 2] ra/dec
        self.peak, self.off, self.code, self.err, self.flux = peak, off, code, err, flux
        self.by_field = order_by_field                       # list of (sorted peaks, donor indices)

    def __len__(self):
        return len(self.peak)

    @classmethod
    def build(cls, lc_path, cat_path, exclude_snids=(), min_epochs: int = 8) -> "RealCadenceLibrary":
        import pandas as pd
        cat = pd.read_parquet(cat_path, columns=["snid", "field", "ra", "dec", "peak_mjd_flux"])
        cat = cat[cat["field"].astype(str).str.len() > 0]
        cen = cat.groupby("field")[["ra", "dec"]].median()
        fields = cen.index.to_numpy()
        lc = pd.read_parquet(lc_path, columns=["snid", "mjd", "band_id", "fluxcal", "fluxcalerr"])
        lc = lc[~lc["snid"].isin(set(int(s) for s in exclude_snids))]
        lc = lc.merge(cat[["snid", "field", "peak_mjd_flux"]], on="snid").dropna(subset=["peak_mjd_flux"])
        lc["code"] = night_code(lc["mjd"].to_numpy(), lc["band_id"].to_numpy())
        lc = lc.sort_values(["snid", "code"], kind="mergesort").drop_duplicates(["snid", "code"])
        n = lc.groupby("snid")["code"].transform("size")
        lc = lc[n >= min_epochs]
        sn = lc["snid"].to_numpy()
        starts = np.flatnonzero(np.r_[True, sn[1:] != sn[:-1]])
        off = np.r_[starts, len(sn)].astype(np.int64)
        peak = lc["peak_mjd_flux"].to_numpy(np.float64)[starts]
        fid = np.searchsorted(fields, lc["field"].to_numpy()[starts])
        by_field = []
        for k in range(len(fields)):
            idx = np.flatnonzero(fid == k)
            idx = idx[np.argsort(peak[idx])]
            by_field.append((peak[idx], idx))
        return cls(fields, cen.to_numpy(np.float64), peak, off, lc["code"].to_numpy(np.int64),
                   lc["fluxcalerr"].to_numpy(np.float32), lc["fluxcal"].to_numpy(np.float32), by_field)

    def field_id(self, ra, dec) -> np.ndarray:
        """Nearest real field centre (DES SN fields are > 1.5 deg apart; a pointing is ~1.1 deg in radius)."""
        ra, dec = np.asarray(ra, np.float64), np.asarray(dec, np.float64)
        out = np.empty(len(ra), np.int16)
        for a in range(0, len(ra), 500_000):
            r, d = ra[a:a + 500_000, None], dec[a:a + 500_000, None]
            dra = (r - self.centers[None, :, 0] + 180) % 360 - 180
            out[a:a + 500_000] = np.hypot(dra * np.cos(np.deg2rad(d)), d - self.centers[None, :, 1]).argmin(1)
        return out

    def transplant(self, t, band, flux, err, field_id: int, peak: float, rng, dpeak: float = 20.0,
                   min_epochs: int = 4, noise: bool = True, tol_days: float = 3.0, p_band_drop: float = 0.08):
        """Returns ``(keep mask, flux, err)`` or ``None`` when no donor fits (caller keeps the light curve as is)."""
        if field_id < 0 or not np.isfinite(peak):
            return None
        pk, idx = self.by_field[int(field_id)]
        lo, hi = np.searchsorted(pk, peak - dpeak), np.searchsorted(pk, peak + dpeak)
        if hi <= lo:
            return None
        code = night_code(t, band)
        for _ in range(3):                                   # a few tries: some donors barely overlap
            j = int(idx[rng.integers(lo, hi)])
            a, b = int(self.off[j]), int(self.off[j + 1])
            dcode = self.code[a:b]
            pos = np.searchsorted(dcode, code)
            pos[pos >= len(dcode)] = len(dcode) - 1
            exact = dcode[pos] == code
            if tol_days < 0:                                 # strict: same night and band
                keep = exact
            else:                                            # donor window + gaps: a donor night within tol_days
                dn = np.unique(dcode // 4)
                n = code // 4
                q = np.clip(np.searchsorted(dn, n), 1, len(dn) - 1) if len(dn) > 1 else np.zeros(len(n), int)
                dist = np.minimum(np.abs(dn[q] - n), np.abs(dn[q - 1] - n)) if len(dn) > 1 else np.abs(dn[0] - n)
                keep = dist <= tol_days
                if p_band_drop > 0:                          # real light curves lose single bands within a night
                    keep &= exact | (rng.random(len(code)) >= p_band_drop)
            if keep.sum() >= min_epochs:
                break
        else:
            return None
        flux, err = np.array(flux, np.float32), np.array(err, np.float32)
        if noise:
            de, df = self.err[a:b][pos], self.flux[a:b][pos]
            sky = keep & exact & (np.abs(flux) < 3 * err) & (np.abs(df) < 3 * de) & (err > 0) & (de > 0)
            if sky.sum() >= 5:
                r = float(np.clip(np.median(de[sky] / err[sky]), 1.0, 2.5))
                if r > 1.02:                                # donor is noisier: inflate errors and add the difference
                    flux = flux + rng.normal(0, 1, len(flux)).astype(np.float32) * err * np.float32(np.sqrt(r * r - 1))
                    err = err * np.float32(r)
        return keep, flux, err
