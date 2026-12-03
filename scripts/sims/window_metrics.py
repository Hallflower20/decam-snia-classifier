#!/usr/bin/env python3
"""Per-light-curve observing-window / noise metrics for SNANA FITS products (sims and real DES) + comparisons.

Used for Phase 0b (our upstream reproduction vs PIP_D5YR_SIM_V2) and Phase 1 window tuning (DECam v1 vs the
full real DES-SN5YR catalog). Metric definitions are those of the gap-doc §5 table and are taken from
``decam_snia.data.snana_sim.lc_window_summary`` when importable (so ingest/validation and tuning agree); a
verbatim fallback copy is used otherwise (recorded in the output as ``summary_impl``).

Clean epoch: MJD > 0 (drops the -777 sentinel), finite flux/err, err > 0, ``(PHOTFLAG & 1016) == 0``.
Detection: ``PHOTFLAG & 4096``.

Usage (needs numpy + astropy; e.g. the decam-snia or snana-py env)::

    python scripts/sims/window_metrics.py summarize OUT.npz HEADFILE_OR_DIR [...] [--label NAME]
    python scripts/sims/window_metrics.py compare  OUT.json A.npz B.npz [--names a b] [--plot PREFIX]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PHOTFLAG_REJECT = 1016
PHOTFLAG_DETECT = 4096
BAND_IDS = {"g": 0, "r": 1, "i": 2, "z": 3}

try:  # identical definitions to the ingest / validation code
    sys.path.insert(0, str(REPO / "src"))
    from decam_snia.data.snana_sim import SUMMARY_NAMES, lc_window_summary  # type: ignore
    SUMMARY_IMPL = "decam_snia.data.snana_sim.lc_window_summary"
except Exception:  # noqa: BLE001  - fallback: verbatim copy (2026-12-01)
    SUMMARY_IMPL = "fallback copy in scripts/sims/window_metrics.py"
    SUMMARY_NAMES = ("n_clean", "t_first_rel", "t_last_rel", "span", "n_season", "n_nights", "max_gap",
                     "med_night_dt", "bands_per_night", "snr_max", "log10_fpk", "err_faint_med", "frac_neg3",
                     "n_detect", "color_gr_peak", "peak_mag")

    def lc_window_summary(mjd, band, flux, err, detect, peakmjd):
        out = np.full(len(SUMMARY_NAMES), np.nan)
        n = len(mjd)
        out[0] = n
        if n == 0:
            return out
        o = np.argsort(mjd, kind="mergesort")
        t, b, f, e = (np.asarray(mjd, float)[o], np.asarray(band)[o], np.asarray(flux, float)[o],
                      np.asarray(err, float)[o])
        pk = float(peakmjd) if peakmjd is not None and np.isfinite(peakmjd) and peakmjd > 40000 else np.nan
        out[1], out[2], out[3] = t[0] - pk, t[-1] - pk, t[-1] - t[0]
        ns = np.concatenate([[True], np.diff(t) > 0.5])
        nid = np.cumsum(ns) - 1
        nt = t[ns]
        gaps = np.diff(nt)
        out[4] = 1 + int((gaps > 100.0).sum())
        out[5] = len(nt)
        out[6] = gaps.max() if gaps.size else 0.0
        out[7] = np.median(gaps) if gaps.size else np.nan
        nb = np.zeros(len(nt))
        for bb in range(4):
            nb += np.bincount(nid[b == bb], minlength=len(nt)) > 0
        out[8] = nb.mean()
        with np.errstate(all="ignore"):
            snr = f / e
        out[9] = np.nanmax(snr)
        good = snr > 3
        if good.any():
            fp = f[good].max()
            out[10] = np.log10(fp)
            out[15] = 27.5 - 2.5 * np.log10(fp)
        faint = np.abs(snr) < 2
        out[11] = np.median(e[faint]) if faint.any() else np.nan
        out[12] = float((snr < -3).mean())
        out[13] = float(np.asarray(detect, bool)[o].sum())
        k = int(np.argmax(np.where(good, f, -np.inf))) if good.any() else -1
        if k >= 0:
            sel = nid == nid[k]
            fg, fr = f[sel & (b == 0) & good], f[sel & (b == 1) & good]
            if fg.size and fr.size:
                out[14] = -2.5 * np.log10(fg.max() / fr.max())
        return out

HEAD_KEEP = ("SNTYPE", "PEAKMJD", "REDSHIFT_FINAL", "HOSTGAL_SPECZ", "HOSTGAL_PHOTOZ", "HOSTGAL_SNSEP",
             "HOSTGAL_LOGMASS", "HOSTGAL_MAG_r", "SIM_TYPE_INDEX", "SIM_TEMPLATE_INDEX", "SIM_REDSHIFT_CMB",
             "SIM_PEAKMJD", "SIM_PEAKMAG_r", "SIM_PEAKMAG_i", "SIM_MODEL_INDEX", "NOBS", "MJD_TRIGGER")


def band_ids(arr) -> np.ndarray:
    s = np.char.strip(np.asarray(arr).astype(str))
    last = np.array([x[-1:] if x else "?" for x in s])  # 'DES-g' -> 'g'
    return np.vectorize(lambda c: BAND_IDS.get(c, -1))(last).astype(np.int8)


def head_files(paths) -> list[str]:
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "*_HEAD.FITS*")))
        else:
            out += sorted(glob.glob(p))
    return out


def summarize_pair(head_path: str, max_rows: int | None = None):
    from astropy.io import fits
    phot_path = head_path.replace("_HEAD.FITS", "_PHOT.FITS")
    with fits.open(head_path, memmap=False) as hh, fits.open(phot_path, memmap=False) as pp:
        H, P = hh[1].data, pp[1].data
        n = len(H) if max_rows is None else min(len(H), max_rows)
        mjd_all = np.asarray(P["MJD"], float)
        band_all = band_ids(P["BAND"])
        # SNANA >= 2026-04 writes ZP_FLUXCAL=31.4 (nJy) by default; rescale everything to the DES 27.5 convention
        zscale = 10 ** (-0.4 * (float(hh[0].header.get("ZP_FLUXCAL", 27.5)) - 27.5))
        fl_all = np.asarray(P["FLUXCAL"], float) * zscale
        er_all = np.asarray(P["FLUXCALERR"], float) * zscale
        pf_all = np.asarray(P["PHOTFLAG"], np.int64)
        lo = np.asarray(H["PTROBS_MIN"], np.int64) - 1
        hi = np.asarray(H["PTROBS_MAX"], np.int64)
        pk = np.asarray(H["PEAKMJD"], float)
        S = np.full((n, len(SUMMARY_NAMES)), np.nan)
        night_dt = []
        for i in range(n):
            sl = slice(lo[i], hi[i])
            m, f, e, pf, b = mjd_all[sl], fl_all[sl], er_all[sl], pf_all[sl], band_all[sl]
            ok = (m > 0) & np.isfinite(f) & np.isfinite(e) & (e > 0) & ((pf & PHOTFLAG_REJECT) == 0) & (b >= 0)
            S[i] = lc_window_summary(m[ok], b[ok], f[ok], e[ok], (pf[ok] & PHOTFLAG_DETECT) > 0, pk[i])
            if ok.sum() > 1:
                t = np.sort(m[ok])
                nt = t[np.concatenate([[True], np.diff(t) > 0.5])]
                night_dt.append(np.diff(nt))
        cols = {k: (np.asarray(H[k], float)[:n] if k in H.columns.names else np.full(n, np.nan)) for k in HEAD_KEEP}
        cols["SNID"] = np.char.strip(np.asarray(H["SNID"]).astype(str))[:n]
    return S, cols, (np.concatenate(night_dt) if night_dt else np.zeros(0))


def cmd_summarize(a):
    files = head_files(a.inputs)
    if not files:
        raise SystemExit(f"no HEAD files in {a.inputs}")
    Ss, C, dts, src = [], {}, [], []
    for hp in files:
        from astropy.io import fits as _f
        with _f.open(hp) as _h:
            if len(_h[1].data) == 0:
                continue  # job wrote no LC
        S, cols, dt = summarize_pair(hp, a.max_rows)
        Ss.append(S)
        dts.append(dt)
        src += [os.path.basename(hp)] * len(S)
        for k, v in cols.items():
            C.setdefault(k, []).append(v)
        print(f"  {os.path.basename(hp)}: {len(S)} LCs", flush=True)
    S = np.concatenate(Ss)
    out = {"summary": S, "summary_names": np.array(SUMMARY_NAMES), "night_dt": np.concatenate(dts),
           "head_file": np.array(src), "label": np.array(a.label or Path(a.out).stem),
           "summary_impl": np.array(SUMMARY_IMPL)}
    for k, v in C.items():
        out["H_" + k] = np.concatenate(v)
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}: {len(S)} LCs from {len(files)} files ({SUMMARY_IMPL})")


def load(p):
    d = np.load(p, allow_pickle=False)
    names = [str(x) for x in d["summary_names"]]
    return d, names


METRICS = [  # (name, extractor, description)
    ("t_first_rel", "first clean epoch - PEAKMJD [d]"),
    ("t_last_rel", "last clean epoch - PEAKMJD [d]"),
    ("span", "span of clean epochs [d]"),
    ("n_clean", "clean epochs per LC"),
    ("n_nights", "nightly steps (distinct nights) per LC"),
    ("bands_per_night", "mean bands per visit"),
    ("n_season", "number of seasons (gap > 100 d)"),
    ("snr_max", "peak S/N"),
    ("log10_fpk", "log10 peak FLUXCAL (S/N>3)"),
    ("err_faint_med", "sky-limited FLUXCALERR (|S/N|<2)"),
    ("med_night_dt", "median night-to-night dt per LC [d]"),
]


def stats_of(x):
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {"n": int(x.size), "median": float(np.median(x)), "mean": float(np.mean(x)),
            "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95))}


def two_sample(a, b):
    from scipy import stats
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return {}
    ks = stats.ks_2samp(a, b)
    return {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "wasserstein": float(stats.wasserstein_distance(a, b))}


def dataset_metrics(d, names, mask=None):
    S = d["summary"]
    if mask is not None:
        S = S[mask]
    res = {"n_lc": int(len(S))}
    for m, desc in METRICS:
        res[m] = stats_of(S[:, names.index(m)])
    ns = S[:, names.index("n_season")]
    res["multi_season_frac"] = float(np.mean(ns[np.isfinite(ns)] > 1)) if np.isfinite(ns).any() else None
    sz = d["H_HOSTGAL_SPECZ"] if mask is None else d["H_HOSTGAL_SPECZ"][mask]
    res["hostz_missing_frac"] = float(np.mean(~(sz > 0)))
    z = d["H_REDSHIFT_FINAL"] if mask is None else d["H_REDSHIFT_FINAL"][mask]
    zt = d["H_SIM_REDSHIFT_CMB"] if mask is None else d["H_SIM_REDSHIFT_CMB"][mask]
    res["z_final"] = stats_of(np.where(z > 0, z, np.nan))
    res["z_true"] = stats_of(np.where(zt > 0, zt, np.nan))
    pk = d["H_PEAKMJD"] if mask is None else d["H_PEAKMJD"][mask]
    res["peakmjd_defined_frac"] = float(np.mean(pk > 40000))
    return res


def cmd_compare(a):
    ds = [load(p) for p in a.inputs]
    names_ = a.names or [str(d["label"]) for d, _ in ds]
    out = {"inputs": a.inputs, "names": names_, "summary_impl": [str(d["summary_impl"]) for d, _ in ds],
           "datasets": {}, "vs_reference": {}}
    for (d, nm), lab in zip(ds, names_):
        out["datasets"][lab] = dataset_metrics(d, nm)
        out["datasets"][lab]["night_dt"] = stats_of(d["night_dt"])
    ref, refn = ds[0]
    for (d, nm), lab in zip(ds[1:], names_[1:]):
        cmp = {}
        for m, _ in METRICS:
            cmp[m] = two_sample(d["summary"][:, nm.index(m)], ref["summary"][:, refn.index(m)])
        cmp["night_dt"] = two_sample(d["night_dt"], ref["night_dt"])
        out["vs_reference"][f"{lab}_vs_{names_[0]}"] = cmp
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: {m: v.get(m, {}).get("median") if isinstance(v.get(m), dict) else v.get(m)
                          for m in ("t_first_rel", "t_last_rel", "span", "n_clean", "multi_season_frac", "n_lc")}
                      for k, v in out["datasets"].items()}, indent=1))
    if a.plot:
        plot_compare(ds, names_, a.plot)


def plot_compare(ds, labels, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["pdf.fonttype"] = 42
    panels = [("t_first_rel", (-400, 100)), ("t_last_rel", (-50, 600)), ("span", (0, 1000)), ("n_clean", (0, 400)),
              ("n_nights", (0, 120)), ("bands_per_night", (1, 4)), ("n_season", (0.5, 6.5)), ("night_dt", (0, 40))]
    fig, axs = plt.subplots(2, 4, figsize=(16, 7))
    for ax, (m, rng) in zip(axs.ravel(), panels):
        for (d, nm), lab in zip(ds, labels):
            x = d["night_dt"] if m == "night_dt" else d["summary"][:, nm.index(m)]
            x = x[np.isfinite(x)]
            bins = np.arange(0.5, 7.5, 1) if m == "n_season" else np.linspace(*rng, 50)
            ax.hist(np.clip(x, *rng), bins=bins, density=True, histtype="step", lw=1.5, label=f"{lab} (N={len(x)})")
        ax.set_xlabel({"night_dt": "night-to-night dt [d]"}.get(m, m))
        ax.set_ylabel("density")
        for s in ax.spines.values():
            s.set_visible(True)
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(labels), frameon=True, framealpha=1.0, facecolor="white",
               edgecolor="black")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(prefix + ".png", dpi=300)
    fig.savefig(prefix + ".pdf")
    print(f"wrote {prefix}.png/.pdf")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("summarize")
    s.add_argument("out")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--label")
    s.add_argument("--max-rows", type=int, default=None)
    c = sp.add_parser("compare")
    c.add_argument("out")
    c.add_argument("inputs", nargs="+")
    c.add_argument("--names", nargs="+")
    c.add_argument("--plot")
    a = ap.parse_args(argv)
    {"summarize": cmd_summarize, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
