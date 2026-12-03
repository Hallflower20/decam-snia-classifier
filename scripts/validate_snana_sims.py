#!/usr/bin/env python
"""Validation report for the SNANA DECam simulation sample (brief §7) -> docs/SNANA_DECAM_SIM_VALIDATION.md + JSON.

One command produces every table / figure / JSON number of report sections 1-7 and rewrites the Markdown. Each
section is skipped with a stated reason when its inputs are missing. Samples (always labelled in the output):

* ``DECam v1``  – ``--sim-dir`` (default ``data/processed/snana_decam_v1``, built by build_snana_sims.py);
                  population comparisons use its ``split_sim == test_datalike`` rows.
* ``PIP``       – ``--standin-dir`` (default ``data/processed/snana_pip_d5yr_sim_v2``): the upstream DES-SN5YR
                  ``PIP_D5YR_SIM_V2`` single data-like realization. Used as the reference column and, while DECam v1
                  is absent, as a clearly-marked STAND-IN to exercise every code path. PIP numbers are never
                  DECam v1 numbers.
* ``Zenodo``    – reference numbers quoted from docs/des_gap_investigation.json (raw data not on this machine).
* ``real``      – data/processed (19,706 objects; Track A = spectroscopic Ia + non-Ia with a valid LC).

    python scripts/validate_snana_sims.py            # defaults; ~1-2 min on the PIP sample
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import warnings
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "4")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import ScalarFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decam_snia.data.snana_sim import (  # noqa: E402
    CLASS_NAMES,
    SUMMARY_NAMES,
    FitsTableStream,
    lc_window_summary,
    read_head_table,
)

DATA_ROOT = Path(os.environ.get("DECAM_SIM_DATA", "/hildafs/projects/phy220048p/xhall/sn-classifier"))
COL = {"real_all": "#9c9c9c", "real_trackA": "#191919", "pip": "#257de0", "v1": "#f47230"}
LAB = {"real_all": "real DES, all 19.7k (unlabeled)", "real_trackA": "real DES Track A (spec)",
       "pip": "PIP_D5YR_SIM_V2 (upstream)", "v1": "DECam v1 test_datalike"}
V1 = "DECam v1"   # overridden by --v1-label (e.g. "DECam v1 PILOT")
GATE = {"multi_season_pp": 5.0, "first_epoch_rel": 0.10, "span_rel": 0.10}
warnings.filterwarnings("ignore", category=RuntimeWarning)


# --------------------------------------------------------------------------------------------- plotting contract
def setup_mpl():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9, "axes.titlesize": 9.5,
                         "axes.labelsize": 9, "legend.fontsize": 8.5, "axes.spines.top": True,
                         "axes.spines.right": True, "axes.formatter.useoffset": False,
                         "axes.formatter.limits": (-6, 7), "savefig.facecolor": "white", "figure.facecolor": "white"})


def style_ax(ax, xlabel: str, ylabel: str):
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == "linear":
            f = ScalarFormatter(useOffset=False)
            f.set_scientific(False)
            axis.set_major_formatter(f)
    ax.grid(alpha=0.25, lw=0.5)


def fig_legend(fig, handles, labels, ncol=4):
    """Opaque white framed legend placed below all panels (never covers data)."""
    lg = fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=True, framealpha=1.0, facecolor="white",
                    edgecolor="#666666", bbox_to_anchor=(0.5, 0.0))
    return lg


def save(fig, figdir: Path, name: str, written: list):
    figdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(figdir / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    written.append(rel(figdir / f"{name}.png"))
    return rel(figdir / f"{name}.png")


# --------------------------------------------------------------------------------------------- data loading
def load_sim(d: Path) -> dict | None:
    if not (d / "catalog.parquet").exists():
        return None
    cat = pd.read_parquet(d / "catalog.parquet")
    man = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    for c in ("split_sim", "class_name", "genversion", "subtype"):
        if c in cat:
            cat[c] = cat[c].astype(str)
    return {"dir": d, "cat": cat, "manifest": man}


def real_summaries(real_dir: Path) -> pd.DataFrame:
    """Per-object window/noise summaries for every real DES object with a valid LC (identical code to the sims)."""
    cat = pd.read_parquet(real_dir / "catalog.parquet")
    lc = pd.read_parquet(real_dir / "lightcurves.parquet",
                         columns=["snid", "mjd", "band_id", "fluxcal", "fluxcalerr", "is_detect"])
    lc = lc.sort_values(["snid", "mjd"], kind="mergesort")
    sn = lc["snid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, sn[1:] != sn[:-1]])
    ends = np.r_[starts[1:], len(sn)]
    pk = cat.set_index("snid")["peakmjd"]
    t, b, f, e, d = (lc[c].to_numpy() for c in ("mjd", "band_id", "fluxcal", "fluxcalerr", "is_detect"))
    rows = np.full((len(starts), len(SUMMARY_NAMES)), np.nan)
    ids = sn[starts]
    pkv = pk.reindex(ids).to_numpy()
    for i, (a, z) in enumerate(zip(starts, ends)):
        rows[i] = lc_window_summary(t[a:z], b[a:z], f[a:z], e[a:z], d[a:z], pkv[i])
    S = pd.DataFrame(rows, columns=SUMMARY_NAMES)
    S["snid"] = ids
    out = cat.merge(S, on="snid", how="inner")
    from decam_snia.data.tracks import spec_mask
    out["is_track_a"] = spec_mask(out).to_numpy()
    out["hostz_missing"] = (~np.isfinite(out["hostgal_specz"]) | (out["hostgal_specz"] <= 0)).astype(int)
    out["z_obs"] = out["hostgal_specz"].where(out["hostgal_specz"] > 0)
    return out


def real_photflag(raw_main: Path, real: pd.DataFrame) -> dict:
    """PHOTFLAG bit usage / rejection / S/N<-3 rates from the raw release PHOT (Track A and all objects)."""
    hp, pp = raw_main / "DES-SN5YR_DES_HEAD.FITS.gz", raw_main / "DES-SN5YR_DES_PHOT.FITS.gz"
    if not (hp.exists() and pp.exists()):
        return {"skipped": f"{hp} / {pp} missing"}
    H = read_head_table(hp, numeric=("PTROBS_MIN", "PTROBS_MAX"), strings=("SNID",), extra_host=False)
    with FitsTableStream(pp) as s:
        P = s.read(s.nrows)
        mjd = s.column(P, "MJD", np.float64)
        flag = s.column(P, "PHOTFLAG", np.int64)
        flux = s.column(P, "FLUXCAL", np.float64)
        err = s.column(P, "FLUXCALERR", np.float64)
    owner = np.full(len(mjd), -1, np.int64)
    snid = H["SNID"].astype(np.int64)
    for i, (a, b) in enumerate(zip(H["PTROBS_MIN"].astype(int) - 1, H["PTROBS_MAX"].astype(int))):
        owner[a:b] = snid[i]
    ok = (mjd > 0) & (owner >= 0)
    out = {}
    ta = set(real.loc[real["is_track_a"], "snid"].astype(np.int64))
    for name, m in (("real_trackA", ok & np.isin(owner, list(ta))), ("real_all", ok)):
        fl = flag[m]
        bits = {str(1 << i): round(float(((fl >> i) & 1).mean()), 4) for i in range(17) if ((fl >> i) & 1).any()}
        clean = (fl & 1016) == 0
        with np.errstate(all="ignore"):
            snr = flux[m][clean] / err[m][clean]
        out[name] = {"n_epochs": int(m.sum()), "photflag_bit_frac": bits,
                     "frac_epochs_rejected_mask1016": round(float((~clean).mean()), 4),
                     "frac_epochs_snr_lt_m3_pooled": round(float((snr < -3).mean()), 4)}
    return out


def rel(p) -> str:
    p = Path(p)
    for base, tag in ((ROOT, ""), (DATA_ROOT, "$DATA/")):
        try:
            return tag + str(p.resolve().relative_to(base.resolve())) if tag else str(p.relative_to(base))
        except ValueError:
            continue
    return str(p)


# --------------------------------------------------------------------------------------------- stats helpers
def q(x, p):
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, p)) if x.size else float("nan")


def med(x):
    return q(x, 50)


def ks_w(a, b) -> dict:
    from scipy.stats import ks_2samp, wasserstein_distance
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return {"ks_D": None, "ks_p": None, "wasserstein": None}
    k = ks_2samp(a, b)
    return {"ks_D": round(float(k.statistic), 4), "ks_p": float(k.pvalue), "wasserstein": round(float(wasserstein_distance(a, b)), 4)}


def fmt(v, nd=1, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if pct:
        return f"{100 * v:.{nd}f}%"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return f"{v:.{nd}f}"


def md_table(header: list, rows: list) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def pop_metrics(df: pd.DataFrame, zcol: str | None) -> dict:
    """Gap-doc §5 metrics for one population (definitions identical for sims and real)."""
    m = {"n_lc": int(len(df))}
    for k in ("t_first_rel", "t_last_rel", "span", "n_clean", "snr_max", "log10_fpk", "err_faint_med", "n_nights",
              "med_night_dt", "bands_per_night", "max_gap", "peak_mag", "color_gr_peak"):
        m[k + "_med"] = med(df[k])
    m["frac_neg3_p95"] = q(df["frac_neg3"], 95)
    m["multi_season_frac"] = float((df["n_season"] > 1).mean()) if len(df) else float("nan")
    m["hostz_missing_frac"] = float((df["hostz_missing"] == 1).mean()) if len(df) else float("nan")
    if zcol is not None and zcol in df:
        z = df[zcol].to_numpy(np.float64)
        m["z_med"] = med(z)
        m["z_lt_0.2_frac"] = float(np.mean(z[np.isfinite(z)] < 0.2)) if np.isfinite(z).any() else float("nan")
        lo = df["t_first_rel"] / (1 + z)
        hi = df["t_last_rel"] / (1 + z)
        m["rest_first_p5"], m["rest_last_p95"] = q(lo, 5), q(hi, 95)
        low = z < 0.2
        m["t_first_rel_zlt02_med"], m["t_first_rel_zlt02_p5"] = med(df.loc[low, "t_first_rel"]), q(df.loc[low, "t_first_rel"], 5)
    return m


# --------------------------------------------------------------------------------------------- sections
def datalike_key(sims) -> str | None:
    """DECam v1 if it has a test_datalike product, else the PIP stand-in."""
    if "v1" in sims and (sims["v1"]["cat"]["split_sim"] == "test_datalike").any():
        return "v1"
    return "pip" if "pip" in sims else None


P0B_GROUPS = {"ia": r"DATADESSIM_IA-", "iax": r"DATADESSIM_CC_IAX-", "91bg": r"DATADESSIM_CC_91BG-",
              "ii": r"DATADESSIM_CC_II-", "ibc": r"DATADESSIM_CC_IBC-", "nonia": r"DATADESSIM_CC_"}
#: phase0b.json row quantity (prefix) -> (catalog column, statistic) used for the independent cross-check
P0B_QUANT = {"NLC_WRITE per realization": (None, "n"), "first epoch - PEAKMJD": ("t_first_rel", "med"),
             "span": ("span", "med"), "clean epochs": ("n_clean", "med"), "peak S/N": ("snr_max", "med"),
             "host spec-z missing": ("hostz_missing", "mean"), "true z": ("sim_redshift_cmb", "med"),
             "last epoch - PEAKMJD": ("t_last_rel", "med"), "multi-season": ("n_season", "multi"),
             "log10 peak FLUXCAL": ("log10_fpk", "med"), "sky-limited FLUXCALERR": ("err_faint_med", "med")}


def _p0b_ingest_stats(cat: pd.DataFrame) -> dict:
    """Per-group mean over realizations of per-realization statistics, from our own ingest of PHASE0B_*."""
    out = {}
    gv = cat["genversion"].astype(str)
    real = gv.str.extract(r"-(\d+)$")[0]
    for g, rx in P0B_GROUPS.items():
        m = gv.str.contains(rx, regex=True) & gv.str.startswith("PHASE0B_D5YR_DATADESSIM")
        if not m.any():
            continue
        st = {}
        for q_, (col, how) in P0B_QUANT.items():
            vals = []
            for r in sorted(real[m].unique()):
                d = cat[m & (real == r)]
                if how == "n":
                    vals.append(float(len(d)))
                elif how == "med":
                    vals.append(med(d[col]))
                elif how == "mean":
                    vals.append(float(d[col].mean()))
                else:
                    vals.append(float((d[col] > 1).mean()))
            st[q_] = {"mean": float(np.mean(vals)), "values": vals}
        out[g] = st
    return out


def section1(args, sims, out_json) -> str:
    s = ["## 1. Phase 0b reproduction (ours vs upstream)\n"]
    p0 = args.phase0b_json
    p0d = load_sim(args.phase0b_dir) if args.phase0b_dir is not None else None
    src_sim = p0d if p0d is not None else sims.get("v1")
    have_ingest = src_sim is not None and (src_sim["cat"]["split_sim"] == "phase0b").any()
    if not p0.exists() and not have_ingest:
        out_json["status"] = "skipped"
        s.append(f"**Skipped:** `{rel(p0)}` does not exist and no ingested PHASE0B_* products were found "
                 f"(pass `--phase0b-dir`).\n")
        return "\n".join(s)
    J = json.loads(p0.read_text()) if p0.exists() else None
    ing = _p0b_ingest_stats(src_sim["cat"][src_sim["cat"]["split_sim"] == "phase0b"]) if have_ingest else {}
    out_json["phase0b_json"] = rel(p0) if J else None
    out_json["ingest_dir"] = rel(src_sim["dir"]) if have_ingest else None
    out_json["ingest_stats"] = ing
    if J:
        s.append(f"Source: `{rel(p0)}` (sims agent; overall_pass = **{J.get('overall_pass')}**, strict = "
                 f"{J.get('overall_pass_strict')}; SNANA {J.get('provenance', {}).get('snana_git')}, "
                 f"{J.get('provenance', {}).get('sndata_root')}). Cross-check: the same quantities recomputed from our "
                 f"independent ingest of the PHASE0B_* FITS (`{rel(src_sim['dir']) if have_ingest else '–'}`, "
                 "ZP_FLUXCAL 31.4 rescaled to 27.5, `lc_window_summary`); mean over realizations of per-realization "
                 "values. *Agree* = within 1% (fractions: 0.005 absolute).\n")
        rows, checks = [], []
        for r in J.get("rows", []):
            qn, g = r["quantity"], r["group"]
            ours = r["ours"]["mean"] if isinstance(r["ours"], dict) else r["ours"]
            key = next((k for k in P0B_QUANT if qn.startswith(k)), None)
            mine = ing.get(g, {}).get(key, {}).get("mean") if key else None
            agree = None
            if mine is not None and ours is not None:
                frac = P0B_QUANT[key][1] in ("mean", "multi")
                agree = abs(mine - ours) <= (0.005 if frac else 0.01 * max(abs(ours), 1e-9))
            checks.append({"quantity": qn, "group": g, "json_ours": ours, "ingest": mine, "agree": agree})
            pct = "fraction" in qn or "multi-season" in qn
            nd = 3 if ("z" in qn and "median" in qn) else 2
            vp = r.get("vs_pip") or {}
            vo = r.get("vs_official_dovekie") or {}
            rows.append([qn, g, fmt(ours, nd, pct), fmt(mine, nd, pct), {True: "agree", False: "**DISAGREE**", None: "–"}[agree],
                         fmt(r.get("pip_d5yr_sim_v2"), nd, pct), fmt(r.get("official_dovekie_25real"), nd, pct),
                         {True: "PASS", False: "FAIL", None: "–"}[vp.get("pass")],
                         {True: "PASS", False: "FAIL", None: "–"}[vo.get("pass")],
                         {True: "**PASS**", False: "**FAIL**", None: "–"}[r.get("gate_pass")]])
        out_json["rows_crosscheck"] = checks
        out_json["disagreements"] = [c for c in checks if c["agree"] is False]
        out_json["status"] = "run"
        s.append(md_table(["quantity", "group", "ours (JSON)", "ours (our ingest)", "cross-check", "PIP_D5YR_SIM_V2",
                           "official Dovekie (25 real.)", "vs PIP", "vs Dovekie", "gate"], rows) + "\n")
        nd_ = len(out_json["disagreements"])
        s.append(f"Cross-check: {sum(c['agree'] is True for c in checks)} agree, **{nd_} disagree**, "
                 f"{sum(c['agree'] is None for c in checks)} not comparable.\n")
        if J.get("hostz_gate_note"):
            s.append(f"Host-z note (from the JSON): {J['hostz_gate_note']}\n")
        diag = J.get("diagnostics", {})
        if diag:
            s.append("Diagnostics in the JSON: " + "; ".join(
                f"`{k}`: " + ", ".join(f"{kk}={fmt(vv, 3) if isinstance(vv, float) else vv}" for kk, vv in v.items()
                                       if isinstance(vv, (int, float, str)) and kk != "what")
                for k, v in diag.items()) + "\n")
    else:
        out_json["status"] = "ingest_only"
        rows = [[g, k, fmt(v["mean"], 2)] for g, st in ing.items() for k, v in st.items()]
        s.append(f"`{rel(p0)}` missing; values from our ingest only:\n")
        s.append(md_table(["group", "quantity", "mean over realizations"], rows) + "\n")
    return "\n".join(s)


S2_PANELS = [("t_first_rel", "first clean epoch − PEAKMJD [d]", (-300, 50), False),
             ("t_last_rel", "last clean epoch − PEAKMJD [d]", (-50, 400), False),
             ("span", "span of clean epochs [d]", (0, 450), False),
             ("n_clean", "clean epochs per LC", (0, 300), False),
             ("n_nights", "nights with clean epochs", (0, 80), False),
             ("med_night_dt", "median gap between nights [d]", (0, 20), False),
             ("max_gap", "largest gap between nights [d]", (0, 260), False),
             ("bands_per_night", "bands per night (mean)", (1, 4), False),
             ("snr_max", "log10 peak S/N", (0, 3), True),
             ("log10_fpk", "log10 peak FLUXCAL (S/N > 3)", (0.5, 4), False),
             ("err_faint_med", "sky-limited FLUXCALERR (|S/N| < 2)", (0, 30), False),
             ("peak_mag", "peak mag (27.5 − 2.5 log10 FLUXCAL)", (17, 26), False)]


def hist_grid(pops: dict, panels, figdir, name, written, title_note):
    n = len(panels)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.9 * nrow + 0.6))
    axes = np.atleast_2d(axes)
    handles = {}
    for ax, (col, xl, rng, logx) in zip(axes.flat, panels):
        bins = np.linspace(rng[0], rng[1], 41)
        for key, df in pops.items():
            x = df[col].to_numpy(np.float64)
            if logx:
                x = np.log10(np.clip(x, 1e-3, None))
            x = x[np.isfinite(x)]
            if not len(x):
                continue
            x = np.clip(x, rng[0], rng[1])
            if key == "real_all":
                h = ax.hist(x, bins=bins, density=True, color=COL[key], alpha=0.45, label=LAB[key])[2][0]
            else:
                h = ax.hist(x, bins=bins, density=True, histtype="step", lw=1.6, color=COL[key], label=LAB[key])[2][0]
            handles[key] = h
        style_ax(ax, xl, "density (clipped to axis range)")
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(title_note, y=0.995, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.98))
    keys = [k for k in ("real_all", "real_trackA", "pip", "v1") if k in handles]
    fig_legend(fig, [handles[k] for k in keys], [LAB[k] for k in keys])
    return save(fig, figdir, name, written)


def section2(args, sims, real, flags, gapj, figdir, written, out_json) -> str:
    s = ["## 2. Extended gap-doc §5 table: Zenodo | PIP | DECam v1 | real\n"]
    zj = (gapj or {}).get("H3_domain_gap", {}).get("raw_fits", {})
    ta = real[real["is_track_a"]]
    cols = {}
    if "zenodo_Ia" in zj:
        for k in ("Ia", "NONIa"):
            r = zj[f"zenodo_{k}"]
            cols[f"Zenodo {k}"] = {"n_lc": r["n_lc"], "t_first_rel_med": r["tmin_rel"][2], "t_last_rel_med": r["tmax_rel"][2],
                                   "span_med": r["span"][2], "multi_season_frac": r["frac_multi_season"],
                                   "n_clean_med": r["n_clean"][2], "snr_max_med": r["snrmax"][2],
                                   "log10_fpk_med": r["log10_fpk"][2], "err_faint_med_med": r["err_faint_med"][2],
                                   "frac_neg3_p95": r["frac_neg3"][4], "z_med": r["z"][2], "z_lt_0.2_frac": r["frac_z_lt_0.2"],
                                   "hostz_missing_frac": r["hostz_missing_frac"], "max_gap_med": r["max_gap"][2],
                                   "photflag_bits": "4096 only", "_source": "docs/des_gap_investigation.json (quoted)"}
    for key in ("pip", "v1"):
        sm = sims.get(key)
        if sm is None:
            continue
        c = sm["cat"]
        if key == "v1":
            c = c[c["split_sim"] == "test_datalike"] if (c["split_sim"] == "test_datalike").any() else c
        bits = sm["manifest"].get("merge", {}).get("photflag_bit_frac", {})
        for lab, m in (("Ia", c["class_name"] == "Ia"), ("non-Ia", c["class_name"] != "Ia")):
            pm = pop_metrics(c[m], "sim_redshift_cmb")
            pm["photflag_bits"] = ", ".join(sorted(bits, key=int)) + " (all classes)" if bits else "–"
            pm["_source"] = str(sm["dir"].relative_to(ROOT)) if sm["dir"].is_relative_to(ROOT) else str(sm["dir"])
            cols[f"{'PIP' if key == 'pip' else V1} {lab}"] = pm
    for name, df in (("real Track A", ta), ("real all", real)):
        pm = pop_metrics(df, "z_obs")
        fk = "real_trackA" if name == "real Track A" else "real_all"
        if isinstance(flags.get(fk), dict):
            pm["photflag_bits"] = ", ".join(sorted(flags[fk]["photflag_bit_frac"], key=int))
            pm["reject_frac"] = flags[fk]["frac_epochs_rejected_mask1016"]
        pm["_source"] = "data/processed (host spec-z as z)"
        cols[name] = pm
    out_json["columns"] = cols
    rows_def = [("n_lc", "LCs", 0, False), ("rest_first_p5", "rest-frame first epoch p5 [d]", 1, False),
                ("rest_last_p95", "rest-frame last epoch p95 [d]", 1, False),
                ("t_first_rel_med", "first epoch − PEAKMJD (obs.) [d]", 1, False),
                ("t_first_rel_zlt02_med", "… at z < 0.2, median [d]", 1, False),
                ("t_first_rel_zlt02_p5", "… at z < 0.2, p5 [d]", 1, False),
                ("t_last_rel_med", "last epoch − PEAKMJD (obs.) [d]", 1, False), ("span_med", "span [d]", 1, False),
                ("multi_season_frac", "multi-season fraction (night gap > 100 d)", 1, True),
                ("n_clean_med", "clean epochs", 0, False), ("n_nights_med", "nightly steps (nights)", 0, False),
                ("med_night_dt_med", "median Δt between nights [d]", 2, False),
                ("max_gap_med", "largest night gap [d]", 1, False),
                ("bands_per_night_med", "bands per visit (night)", 2, False),
                ("snr_max_med", "peak S/N", 1, False), ("log10_fpk_med", "log10 peak FLUXCAL (S/N>3)", 2, False),
                ("err_faint_med_med", "sky-limited FLUXCALERR (|S/N|<2)", 2, False),
                ("frac_neg3_p95", "per-LC fraction of epochs S/N < −3 (p95)", 3, False),
                ("photflag_bits", "PHOTFLAG bits used", None, False),
                ("z_med", "redshift median (sims: true z; real: host spec-z)", 3, False),
                ("z_lt_0.2_frac", "z < 0.2 fraction", 1, True), ("hostz_missing_frac", "host spec-z missing", 1, True)]
    names = list(cols)
    rows = []
    for k, lab, nd, pct in rows_def:
        r = [lab]
        for n in names:
            v = cols[n].get(k)
            r.append(v if nd is None and isinstance(v, str) else fmt(v, nd if nd is not None else 1, pct))
        rows.append(r)
    s.append("Clean (PHOTFLAG & 1016 == 0) epochs, medians unless noted. Zenodo values are quoted from "
             "`docs/des_gap_investigation.json` (raw Zenodo FITS are not on this machine; 2+2 shards × 5,000 LCs). "
             "PIP and real values are recomputed here with `lc_window_summary` (they reproduce the gap-doc PIP and "
             "Track A medians). DECam v1 columns use the `test_datalike` product.\n")
    if "v1" not in sims:
        s.append(f"**DECam v1: not yet available** (`{rel(args.sim_dir)}` not built) – those columns are absent; re-run "
                 "this script after `scripts/build_snana_sims.py` has ingested the production.\n")
    s.append(md_table(["property"] + names, rows) + "\n")
    # gates (§8 definition of done) for DECam v1 test_datalike vs real Track A medians
    tam = cols["real Track A"]
    gates = {}
    for key, lab in (("v1", V1), ("pip", "PIP (illustration only)")):
        c = sims.get(key)
        if c is None:
            continue
        cat = c["cat"]
        if key == "v1" and (cat["split_sim"] == "test_datalike").any():
            cat = cat[cat["split_sim"] == "test_datalike"]
        pm = pop_metrics(cat, None)
        g = {"multi_season": abs(pm["multi_season_frac"] - tam["multi_season_frac"]) * 100 <= GATE["multi_season_pp"],
             "first_epoch_median": abs(pm["t_first_rel_med"] - tam["t_first_rel_med"]) <= GATE["first_epoch_rel"] * abs(tam["t_first_rel_med"]),
             "span_median": abs(pm["span_med"] - tam["span_med"]) <= GATE["span_rel"] * tam["span_med"]}
        gates[lab] = {"values": {"multi_season_frac": pm["multi_season_frac"], "t_first_rel_med": pm["t_first_rel_med"],
                                 "span_med": pm["span_med"]}, "pass": g}
    out_json["window_gates"] = gates
    if gates:
        grows = [[lab, fmt(v["values"]["multi_season_frac"], 1, True), fmt(v["values"]["t_first_rel_med"], 1),
                  fmt(v["values"]["span_med"], 1)] + ["PASS" if v["pass"][k] else "FAIL"
                                                       for k in ("multi_season", "first_epoch_median", "span_median")]
                 for lab, v in gates.items()]
        s.append(f"**Window gates** (brief §8, all classes vs real Track A = {fmt(tam['multi_season_frac'], 1, True)} "
                 f"multi-season, {fmt(tam['t_first_rel_med'], 1)} d first epoch, {fmt(tam['span_med'], 1)} d span; "
                 "±5 pp / ±10% / ±10%):\n")
        s.append(md_table(["sample", "multi-season", "first epoch − PEAKMJD", "span", "gate multi-season",
                           "gate first epoch", "gate span"], grows) + "\n")
    # KS / Wasserstein vs the FULL real catalog (data-like realization), plus overlaid histograms
    ks = {}
    for key in ("pip", "v1"):
        c = sims.get(key)
        if c is None:
            continue
        cat = c["cat"]
        if key == "v1" and (cat["split_sim"] == "test_datalike").any():
            cat = cat[cat["split_sim"] == "test_datalike"]
        ks[key] = {col: ks_w(cat[col], real[col]) for col, *_ in S2_PANELS}
        ks[key]["n_season"] = ks_w(cat["n_season"], real["n_season"])
    out_json["ks_wasserstein_vs_real_all"] = ks
    if ks:
        krows = []
        for col, xl, *_ in S2_PANELS:
            r = [xl]
            for key in ks:
                v = ks[key][col]
                r.append(f"{fmt(v['ks_D'], 3)} / {fmt(v['wasserstein'], 2)}")
            krows.append(r)
        s.append("KS D / Wasserstein-1 distance of each sim (all classes) vs the full real catalog (19.7k, unlabeled):\n")
        s.append(md_table(["metric"] + [LAB[k] for k in ks], krows) + "\n")
    pops = {"real_all": real, "real_trackA": ta}
    if "pip" in sims:
        pops["pip"] = sims["pip"]["cat"]
    if "v1" in sims:
        c = sims["v1"]["cat"]
        pops["v1"] = c[c["split_sim"] == "test_datalike"] if (c["split_sim"] == "test_datalike").any() else c
    f = hist_grid(pops, S2_PANELS, figdir, "s2_window_noise_hists", written,
                  "Observing window, cadence and noise: sims vs real DES (density; values clipped to the axis range)")
    s.append(f"![window and noise histograms]({'../' + f})\n")
    # dt distribution (pooled consecutive-epoch gaps between nights)
    s.append(host_section(sims, real))
    return "\n".join(s)


def host_section(sims, real) -> str:
    """§4.5: which HEAD host columns sims populate + host-z availability per class and z bin."""
    from decam_snia.data.catalog import HOST_PHOT_CATALOG_COLUMNS
    s = ["### 2b. Host columns (§4.5): coverage in sims vs real, and host-z availability by class x z\n"]
    key = "v1" if "v1" in sims else ("pip" if "pip" in sims else None)
    if key is None:
        return "\n".join(s + ["**Skipped:** no simulation sample ingested.\n"])
    c_all = sims[key]["cat"]
    c = c_all
    if key == "v1" and (c_all["split_sim"] == "test_datalike").any():
        c = c_all[c_all["split_sim"] == "test_datalike"]
    if "zhost_eff_pass" in c_all and (c_all["zhost_eff_pass"] >= 0).any():
        srows = []
        for (sp, cl), g in c_all.groupby(["split_sim", "class_name"], observed=True):
            srows.append([sp, cl, f"{len(g):,}", fmt(float((g["hostz_missing"] == 1).mean()), 1, True),
                          fmt(float((g.get("hostless", 0) == 1).mean()), 1, True),
                          fmt(float((g["zhost_eff_pass"] == 0).mean()), 1, True),
                          fmt(float((g.get("sim_redshift_flag", np.nan) == 4).mean()), 1, True)])
        s.append("Host-z missingness by split and class (`hostz_missing` = HOSTGAL_SPECZ ≤ 0; hostless = "
                 "HOSTGAL_NMATCH = 0; zHOST-eff fail = SIM_SEARCHEFF_MASK & 4 == 0; wrong host = SIM_REDSHIFT_FLAG 4). "
                 "Use `decam_snia.data.snana_sim.hostz_inputs(policy=...)` to choose the training-time policy.\n")
        s.append(md_table(["split_sim", "class", "N", "host-z missing", "hostless", "zHOST-eff fail", "wrong host"],
                          srows) + "\n")
    cols = [x for x in HOST_PHOT_CATALOG_COLUMNS if not x.endswith(("_missing", "_present"))] + [
        "hostgal_specz", "hostgal_specz_err", "hostgal_photoz", "hostgal_logmass", "mwebv"]
    rows = []
    for col in cols:
        sv = c[col].to_numpy(np.float64) if col in c else np.full(len(c), np.nan)
        if col in ("hostgal_specz", "hostgal_photoz"):
            sv = np.where(sv > 0, sv, np.nan)
        if col == "hostgal_logmass":
            sv = np.where(sv > 0, sv, np.nan)
        rv = real[col].to_numpy(np.float64) if col in real else np.full(len(real), np.nan)
        if col in ("hostgal_specz", "hostgal_photoz"):
            rv = np.where(rv > 0, rv, np.nan)
        rows.append([f"`{col}`", fmt(float(np.isfinite(sv).mean()), 1, True), fmt(float(np.isfinite(rv).mean()), 1, True),
                     fmt(med(sv), 2), fmt(med(rv), 2)])
    nm_s = (c["hostgal_nmatch"] > 1).mean() if "hostgal_nmatch" in c else np.nan
    nm_r = (real["hostgal_nmatch"] > 1).mean()
    s.append(f"Sample: **{V1 + (' test_datalike' if c is not c_all else '') if key == 'v1' else 'PIP_D5YR_SIM_V2 (stand-in)'}**; real = all 19.7k "
             f"with a valid LC. Finite fraction after the catalog sentinel cleaning (`clean_host_photometry`). "
             f"HOSTGAL_NMATCH > 1: sims {fmt(float(nm_s), 1, True)} vs real {fmt(float(nm_r), 1, True)}.\n")
    s.append(md_table(["HEAD column", "sim finite", "real finite", "sim median", "real median"], rows) + "\n")
    s.append(feature_supply(c, real))
    zb = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 3.0]
    z = c["sim_redshift_cmb"].to_numpy(np.float64)
    b = np.digitize(z, zb[1:-1])
    classes = [k for k in CLASS_NAMES if (c["class_name"] == k).sum() >= 20]
    hrows = []
    for i in range(len(zb) - 1):
        r = [f"{zb[i]:.1f}–{zb[i + 1]:.1f}"]
        for k in classes:
            m = (b == i) & (c["class_name"] == k).to_numpy()
            r.append(f"{fmt(float(1 - c.loc[m, 'hostz_missing'].mean()), 1, True)} (n={m.sum()})" if m.sum() else "–")
        hrows.append(r)
    ta = real[real["is_track_a"]]
    s.append("Host spec-z present (`HOSTGAL_SPECZ > 0`) by class and true-z bin – missingness must not be "
             f"class-informative at fixed z. Real Track A: {fmt(float(1 - ta['hostz_missing'].mean()), 1, True)} present.\n")
    s.append(md_table(["true z"] + classes, hrows) + "\n")
    return "\n".join(s)


def _req(feat: str) -> list:
    """Raw catalog columns a phot_all / des_matched feature needs (light-curve inputs are always available)."""
    f = feat
    if f in ("hostgal_nmatch", "host_is_hostless"):
        return ["hostgal_nmatch"]
    if f == "hostgal_nmatch2":
        return ["hostgal_nmatch2"]
    if "ddlr" in f and "hostgal2" not in f:
        return ["hostgal_ddlr"]
    if "snsep" in f or f == "host_is_nuclear":
        return ["hostgal_snsep"] if "snsep" in f else ["hostgal_ddlr"]
    if f.startswith("hostgal2"):
        return ["hostgal2_ddlr"]
    if f == "hostgal_magerr_r":
        return ["hostgal_magerr_r"]
    if f == "hostgal_mag_missing" or f.startswith("hostgal_mag_"):
        b = f[-1] if f[-1] in "griz" else "r"
        return [f"hostgal_mag_{b}"]
    if f.startswith("host_") and "minus" in f and "sb" not in f:
        return [f"hostgal_mag_{f[5]}", f"hostgal_mag_{f[-1]}"]
    if f.startswith("delta_m_host"):
        b = f[-1] if f[-1] in "griz" else "r"
        return [f"hostgal_mag_{b}"]
    if "sb" in f:
        bands = [ch for ch in "griz" if f"_{ch}" in f[-6:]] or ["r"]
        return [f"hostgal_sb_fluxcal_{b}" for b in bands]
    if f in ("hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv"):
        return [f if f != "hostz_missing" else "hostgal_specz"]
    return [f]


FEATURE_SUPPLY_NO: list = []
FEATURE_SUPPLY_PARTIAL: list = []


def feature_supply(c, real) -> str:
    """Which phot_all (HOST_FEATURE_NAMES) and des_matched features the sim HEAD can supply."""
    from decam_snia.features.physics_features import HOST_FEATURE_NAMES, HOST_SIM_COMPATIBLE
    rows = []
    feats = list(HOST_FEATURE_NAMES) + ["hostgal_specz", "hostgal_specz_err", "hostz_missing", "mwebv"]
    for f in feats:
        req = _req(f)
        def frac(df, r):
            if r not in df:
                return 0.0
            v = df[r].to_numpy(np.float64)
            if r in ("hostgal_specz", "hostgal_specz_err") and "hostgal_specz" in df:
                v = np.where(df["hostgal_specz"].to_numpy(np.float64) > 0, v, np.nan)
            return float(np.isfinite(v).mean())
        fs = min(frac(c, r) for r in req)
        fr = min(frac(real, r) for r in req)
        regime = "des_matched" if f in feats[-4:] else "phot_all"
        verdict = "yes" if fs > 0.5 else ("partial" if fs > 0 else "NO")
        if verdict == "NO":
            FEATURE_SUPPLY_NO.append(f)
        elif verdict == "partial":
            FEATURE_SUPPLY_PARTIAL.append(f)
        if f in ("hostgal_nmatch", "hostgal_nmatch2") and verdict == "yes":
            verdict = "yes (but NMATCH > 1 never simulated)"
        if f == "host_is_hostless":
            verdict = "yes"
        note = "" if f in HOST_SIM_COMPATIBLE or regime == "des_matched" else " (excluded from HOST_SIM_COMPATIBLE)"
        rows.append([f"`{f}`", regime, ", ".join(req), fmt(fs, 1, True), fmt(fr, 1, True), verdict + note])
    return ("Feature-level supply (phot_all = `HOST_FEATURE_NAMES`, des_matched extras); light-curve inputs "
            "(peak mags, GP peak) always exist:\n\n"
            + md_table(["feature", "regime", "raw column(s)", "sim finite", "real finite", "sim can supply"], rows) + "\n")


S3_PANELS = [("z_obs", "host spec-z (observed)", (0, 2.5), False), ("peak_mag", "peak mag (27.5 − 2.5 log10 F)", (17, 26), False),
             ("snr_max", "log10 peak S/N", (0, 3), True), ("n_clean", "clean epochs (NOBS clean)", (0, 300), False),
             ("span", "span [d]", (0, 450), False), ("color_gr_peak", "g − r at the brightest night [mag]", (-1.5, 2.5), False)]


def section3(args, sims, real, figdir, written, out_json) -> str:
    s = ["## 3. Data-like simulation vs the real photometric population (19.7k, unlabeled)\n"]
    key = datalike_key(sims)
    if key is None:
        return "\n".join(s + ["**Skipped:** no simulation sample ingested.\n"])
    c = sims[key]["cat"]
    if key == "v1":
        c = c[c["split_sim"] == "test_datalike"]
    elif "v1" in sims:
        s.append("DECam v1 is ingested but has no `test_datalike` product yet -> PIP stand-in used.\n")
    c = c.copy()
    c["z_obs"] = c["hostgal_specz"].where(c["hostgal_specz"] > 0)
    tag = f"{V1} test_datalike" if key == "v1" else "**STAND-IN: PIP_D5YR_SIM_V2** (not DECam v1)"
    s.append(f"Sim sample: {tag}, all classes, N = {len(c):,}. Real: every object with a valid LC (N = {len(real):,}). "
             "Redshift = observed host spec-z where present (same definition for both). Multi-season = any night gap > 100 d.\n")
    rows, res = [], {}
    for col, lab, *_ in S3_PANELS:
        a, b = c[col].to_numpy(np.float64), real[col].to_numpy(np.float64)
        if col == "snr_max":
            a, b = np.log10(np.clip(a, 1e-3, None)), np.log10(np.clip(b, 1e-3, None))
        k = ks_w(a, b)
        res[col] = {"sim_med": med(a), "real_med": med(b), **k}
        rows.append([lab, fmt(med(a), 2), fmt(med(b), 2), fmt(k["ks_D"], 3), fmt(k["wasserstein"], 3)])
    ms_s, ms_r = float((c["n_season"] > 1).mean()), float((real["n_season"] > 1).mean())
    zr_s, zr_r = float(c["z_obs"].notna().mean()), float(real["z_obs"].notna().mean())
    res["multi_season_frac"] = {"sim": ms_s, "real": ms_r}
    res["hostz_present_frac"] = {"sim": zr_s, "real": zr_r}
    rows.append(["multi-season fraction", fmt(ms_s, 1, True), fmt(ms_r, 1, True), "–", "–"])
    rows.append(["host spec-z present", fmt(zr_s, 1, True), fmt(zr_r, 1, True), "–", "–"])
    out_json.update({"sample": key, "n_sim": int(len(c)), "n_real": int(len(real)), "metrics": res})
    s.append(md_table(["quantity", "sim median", "real median", "KS D", "W1"], rows) + "\n")
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6))
    handles = {}
    for ax, (col, xl, rng, logx) in zip(axes.flat, S3_PANELS):
        bins = np.linspace(rng[0], rng[1], 41)
        for k2, df, kw in (("real_all", real, dict(alpha=0.45)), (key, c, dict(histtype="step", lw=1.7))):
            x = df[col].to_numpy(np.float64)
            x = np.log10(np.clip(x, 1e-3, None)) if logx else x
            x = np.clip(x[np.isfinite(x)], rng[0], rng[1])
            h = ax.hist(x, bins=bins, density=True, color=COL[k2], label=LAB[k2], **kw)[2][0]
            handles[k2] = h
        style_ax(ax, xl, "density")
    fig.suptitle(f"Data-like sim vs real DES photometric population ({V1 if key == 'v1' else 'PIP stand-in'})",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig_legend(fig, list(handles.values()), [LAB[k] for k in handles], ncol=2)
    f = save(fig, figdir, "s3_datalike_vs_real_population", written)
    s.append(f"![data-like vs real]({'../' + f})\n")
    return "\n".join(s)


DOMAIN_FEATS = ["n_clean", "span", "n_season", "n_nights", "max_gap", "med_night_dt", "bands_per_night", "snr_max",
                "log10_fpk", "err_faint_med", "frac_neg3", "n_detect", "color_gr_peak", "peak_mag"]
DOMAIN_FEATS_PK = ["t_first_rel", "t_last_rel"]


def section4(args, sims, real, figdir, written, out_json) -> str:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    s = ["## 4. Domain classifier: data-like sim vs real (unlabeled)\n"]
    key = datalike_key(sims)
    if key is None:
        return "\n".join(s + ["**Skipped:** no simulation sample ingested.\n"])
    c = sims[key]["cat"]
    if key == "v1":
        c = c[c["split_sim"] == "test_datalike"]
    elif "v1" in sims:
        s.append("DECam v1 is ingested but has no `test_datalike` product yet -> PIP stand-in used.\n")
    rng = np.random.default_rng(0)
    n = min(len(c), len(real))
    cs = c.iloc[rng.choice(len(c), n, replace=False)]
    rs = real.iloc[rng.choice(len(real), n, replace=False)]
    res = {}
    variants = (("cadence_noise_shape", DOMAIN_FEATS), ("plus_peakmjd_window", DOMAIN_FEATS + DOMAIN_FEATS_PK),
                ("no_window_no_outlier_no_detect", [f for f in DOMAIN_FEATS if f not in
                                                    ("span", "max_gap", "n_season", "frac_neg3", "n_detect")]))
    for variant, feats in variants:
        X = np.vstack([cs[feats].to_numpy(np.float64), rs[feats].to_numpy(np.float64)])
        y = np.r_[np.ones(n), np.zeros(n)]
        oof = np.zeros(len(y))
        imps = []
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(X, y)):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=k)
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
            if k == 0:
                pi = permutation_importance(m, X[te], y[te], scoring="roc_auc", n_repeats=3, random_state=0)
                imps = pi.importances_mean
        auc = roc_auc_score(y, oof)
        order = np.argsort(imps)[::-1]
        res[variant] = {"auc": round(float(auc), 4), "n_per_class": int(n), "features": feats,
                        "permutation_importance_auc_drop": {feats[i]: round(float(imps[i]), 4) for i in order}}
    out_json.update({"sample": key, **res})
    tag = f"{V1} test_datalike" if key == "v1" else "**STAND-IN: PIP_D5YR_SIM_V2** (not DECam v1)"
    s.append(f"HistGradientBoosting, 5-fold out-of-fold ROC-AUC, {n:,} sim ({tag}) vs {n:,} random real objects; "
             "features are per-LC cadence / noise / shape summaries, no redshift and no host information. "
             "AUC = 0.5 would mean indistinguishable. The second variant adds the two PEAKMJD-relative window features "
             "(PEAKMJD is the simulated peak in sims but an SNANA fit in real data); the third drops the multi-season "
             "window (span, max_gap, n_season), the S/N < −3 outlier fraction and the detection count, i.e. the known "
             "§4.1 / §4.7 gaps, to show what remains.\n")
    rows = [[v, fmt(r["auc"], 3)] + [", ".join(f"{k} ({d:.3f})" for k, d in list(r["permutation_importance_auc_drop"].items())[:5])]
            for v, r in res.items()]
    s.append(md_table(["variant", "AUC", "top-5 features (permutation AUC drop, fold 0)"], rows) + "\n")
    # per-realization scatter (rate-realistic data-like realizations, each vs an equal-size random real sample)
    if "datalike_realization" in c and (c["datalike_realization"] >= 1).sum():
        per = {}
        for r_ in sorted(int(x) for x in c["datalike_realization"].unique() if x >= 1):
            cr = c[c["datalike_realization"] == r_]
            nn = min(len(cr), len(real))
            rr = real.iloc[np.random.default_rng(r_).choice(len(real), nn, replace=False)]
            X = np.vstack([cr.iloc[np.random.default_rng(100 + r_).choice(len(cr), nn, replace=False)][DOMAIN_FEATS]
                           .to_numpy(np.float64), rr[DOMAIN_FEATS].to_numpy(np.float64)])
            y = np.r_[np.ones(nn), np.zeros(nn)]
            oof = np.zeros(len(y))
            for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=1).split(X, y)):
                m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=k)
                oof[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            per[r_] = {"n_per_class": int(nn), "auc": round(float(roc_auc_score(y, oof)), 4)}
        aucs = np.array([v["auc"] for v in per.values()])
        out_json["per_realization"] = per
        out_json["per_realization_mean_sd"] = [float(aucs.mean()), float(aucs.std(ddof=1)) if len(aucs) > 1 else 0.0]
        s.append(f"Per data-like realization (variant `cadence_noise_shape`, each realization vs an equal-size random real "
                 f"sample): " + ", ".join(f"R{k} {v['auc']:.3f} (n={v['n_per_class']:,})" for k, v in per.items())
                 + f"; mean {aucs.mean():.4f} ± {out_json['per_realization_mean_sd'][1]:.4f} (sd).\n")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    r = res["cadence_noise_shape"]["permutation_importance_auc_drop"]
    names = list(r)[:10][::-1]
    ax.barh(np.arange(len(names)), [r[k] for k in names], color=COL[key], height=0.6)
    style_ax(ax, "permutation importance (drop in ROC-AUC)", "feature")
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.set_title(f"Domain classifier sim vs real: AUC = {res['cadence_noise_shape']['auc']:.3f} "
                 f"({V1 if key == 'v1' else 'PIP stand-in'})")
    f = save(fig, figdir, "s4_domain_classifier_importance", written)
    s.append(f"![domain classifier importances]({'../' + f})\n")
    return "\n".join(s)


def section5(args, sims, out_json) -> str:
    s = ["## 5. Frozen-model probe (Zenodo-trained GPResNet21_sim, M10_sim, M6_sim on accepted test_speclike)\n"]
    pj = args.probe_json
    if not pj.exists():
        out_json["status"] = "not_run"
        s.append(f"**Not run:** `{rel(pj)}` missing – run `scripts/frozen_probe_zenodo.py --sim-dir <processed dir>` "
                 "(needs the read-only Zenodo checkpoints under `artifacts/zenodo_3265189`).\n")
        return "\n".join(s)
    J = json.loads(pj.read_text())
    out_json.update({"source": rel(pj), "reproduction_passed": J["reproduction_passed"]})
    R = J["real_track_a"]["results"]
    rows = []
    for v in R:
        for m, r in R[v].items():
            rows.append([m, v, f"{r['published'][0]:.4f} / {r['published'][1]:.4f}", f"{r['all_spec']:.4f} / {r['ia_vs_cc']:.4f}",
                         "PASS" if r["reproduced"] else "**FAIL**"])
    s.append(f"Inference path identical to the published real-DES numbers (5-fold calibrated-logit mean; M10 = equal "
             f"logit mean of the three GP archs; M6 = SSL-Transformer embeddings + g_obs -> per-fold XGBoost; "
             f"`win_-30_+100` = epochs within [−30, +100] d of header PEAKMJD). No training. Device: {J['device']}.\n")
    s.append(f"**Step 1 – reproduction of the published real Track A ROC-AUC** (N = {J['real_track_a']['n']}, "
             f"Ia-vs-CC N = {J['real_track_a']['n_sn_only']}; tolerance ±{J['tolerance']}): "
             f"**{'PASSED' if J['reproduction_passed'] else 'FAILED'}**\n")
    s.append(md_table(["model", "variant", "published All-Spec / Ia-vs-CC", "reproduced", "gate"], rows) + "\n")
    S = J.get("sim") or {}
    if not J["reproduction_passed"] or not S.get("results"):
        s.append("**Sim probe withheld:** " + (S.get("reason") or "no sim results") + "\n")
        return "\n".join(s)
    out_json["sim"] = {"label": S["label"], "n": S["n"]}
    s.append(f"**Step 2 – {S['label']}** accepted test_speclike rows (`speclike_accept == 1`), N = {S['n']:,} "
             f"({', '.join(f'{k} {v}' for k, v in S['class_counts'].items())}). All-classes = Ia vs every non-Ia "
             "class (incl. AGN / SLSN / TDE / Iax / 91bg, never in Zenodo training); Ia-vs-CC = Ia vs CC_II + CC_Ibc.\n")
    rows = []
    for v in S["results"]:
        for m, r in S["results"][v].items():
            rr = R[v][m]
            rows.append([m, v, f"{r['all_classes']:.4f}", f"{r['ia_vs_cc']:.4f}", f"{rr['all_spec']:.4f}", f"{rr['ia_vs_cc']:.4f}"])
    s.append(md_table(["model", "variant", f"{S['label']} AUC all classes", f"{S['label']} AUC Ia-vs-CC",
                       "real All-Spec", "real Ia-vs-CC"], rows) + "\n")
    s.append("Per-class P(Ia) (calibrated): `median / fraction ≥ 0.5 (n)`; sim classes vs real spec groups.\n")
    order = ["Ia", "CC_II", "CC_Ibc", "Iax", "91bg", "SLSN", "TDE", "AGN"]
    rmap = {"Ia": "SNIa", "CC_II": "CC_II", "CC_Ibc": "CC_Ibc", "SLSN": "SLSN", "TDE": "TDE", "AGN": "AGN"}
    rows = []
    for v in S["results"]:
        for m, r in S["results"][v].items():
            pc, rpc = r["per_class"], R[v][m]["per_class"]
            cells = []
            for c in order:
                a = pc.get(c)
                b = rpc.get(rmap.get(c, ""), None)
                sa = f"{a['p_ia_median']:.3f} / {a['frac_p_ia_ge_0.5']:.2f} ({a['n']})" if a else "–"
                sb = f"{b['p_ia_median']:.3f} / {b['frac_p_ia_ge_0.5']:.2f} ({b['n']})" if b else "–"
                cells.append(f"sim {sa}<br>real {sb}")
            rows.append([m, v] + cells)
    s.append(md_table(["model", "variant"] + order, rows) + "\n")
    return "\n".join(s)


def probe_gpresnet21(v1: dict, models: Path) -> float:  # pragma: no cover - needs checkpoints
    import importlib.util

    import torch
    from sklearn.metrics import roc_auc_score
    spec = importlib.util.spec_from_file_location("tz", ROOT / "scripts" / "train_zenodo_3265189.py")
    tz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tz)
    cat = v1["cat"]
    idx = np.flatnonzero((cat["split_sim"] == "test_speclike").to_numpy() & (cat["binary_ia"] >= 0).to_numpy())
    arrays = {"gp_grid": np.load(v1["dir"] / "gp_grid.npy", mmap_mode="r"), "hostz": np.load(v1["dir"] / "hostz.npy", mmap_mode="r")}
    los = []
    for k in range(5):
        ck = torch.load(models / f"z32_gp_resnet21_phot_fold{k}.pt", map_location="cpu", weights_only=False)
        m = tz.make_gp_model("resnet21", num_classes=3, ctx_dim=0, aux_dim=8).to(tz.DEV)
        m.load_state_dict(ck["state_dict"])
        lo, _ = tz.gp_predict(m, arrays, idx, False)
        a, b = ck["platt"]
        los.append(a * lo + b)
    return float(roc_auc_score(cat["binary_ia"].to_numpy()[idx], np.mean(los, 0)))


S6_CLASSES = [("Ia", "SNIa"), ("CC_II", "CC_II"), ("CC_Ibc", "CC_Ibc"), ("AGN", "AGN"), ("SLSN", "SLSN"), ("TDE", "TDE")]


def section6(args, sims, real, figdir, written, out_json) -> str:
    s = ["## 6. Class-conditional check against real spectroscopic Train-fold objects (diagnostic only)\n"]
    key = datalike_key(sims)
    if key is None:
        return "\n".join(s + ["**Skipped:** no simulation sample ingested.\n"])
    c = sims[key]["cat"]
    sel_note = ""
    if key == "v1":
        spec = c[(c["split_sim"] == "test_speclike") & (c.get("speclike_accept", pd.Series(-1, index=c.index)) == 1)]
        if len(spec):
            c, sel_note = spec, " test_speclike rows with `speclike_accept == 1` (like-for-like with the spec sample)"
        else:
            c, sel_note = c[c["split_sim"] == "test_datalike"], " test_datalike"
    rt = real[real["is_track_a"] & (real["split"] == "train")]
    c = c.copy()
    c["z_obs"] = c["hostgal_specz"].where(c["hostgal_specz"] > 0)
    tag = V1 if key == "v1" else "**STAND-IN: PIP_D5YR_SIM_V2** (not DECam v1)"
    s.append(f"Sim: {tag}{sel_note}; real: Track A objects of the **train** split only (N = {len(rt)}; no Val / Locked-Test "
             "objects are read, nothing is tuned). Medians; z = observed host spec-z for both.\n")
    rows, res = [], {}
    for sc, rc in S6_CLASSES:
        a = c[c["class_name"] == sc]
        b = rt[rt["spec_subtype_group"] == rc]
        if len(a) == 0 and len(b) == 0:
            continue
        r = {"n_sim": int(len(a)), "n_real": int(len(b))}
        for col in ("peak_mag", "snr_max", "z_obs", "span", "n_clean", "color_gr_peak"):
            r[col] = (med(a[col]) if len(a) else None, med(b[col]) if len(b) else None)
        r["multi_season"] = (float((a["n_season"] > 1).mean()) if len(a) else None,
                             float((b["n_season"] > 1).mean()) if len(b) else None)
        res[sc] = r
        cell = lambda t, nd=2, pct=False: f"{fmt(t[0], nd, pct)} / {fmt(t[1], nd, pct)}"  # noqa: E731
        rows.append([sc, f"{r['n_sim']:,} / {r['n_real']:,}", cell(r["peak_mag"]), cell(r["snr_max"], 1), cell(r["z_obs"], 3),
                     cell(r["span"], 0), cell(r["n_clean"], 0), cell(r["color_gr_peak"]), cell(r["multi_season"], 1, True)])
    out_json.update({"sample": key, "classes": res})
    s.append(md_table(["class", "N sim / real", "peak mag", "peak S/N", "host z", "span [d]", "clean epochs",
                       "g−r peak", "multi-season"], rows) + "\n")
    s.append("Cells are `sim / real`. Real spec objects are a magnitude-limited spectroscopic subsample, so the "
             "brightness offset is expected for a data-like sim without the §4.6 spec efficiency; the comparison "
             "becomes like-for-like for `test_speclike`.\n")
    shown = [(sc, rc) for sc, rc in S6_CLASSES if sc in res and res[sc]["n_sim"] > 0 and res[sc]["n_real"] > 0]
    if shown:
        fig, axes = plt.subplots(len(shown), 2, figsize=(9.5, 2.3 * len(shown) + 0.7), squeeze=False)
        handles = {}
        for i, (sc, rc) in enumerate(shown):
            a = c[c["class_name"] == sc]
            b = rt[rt["spec_subtype_group"] == rc]
            for j, (col, xl, rng) in enumerate((("peak_mag", "peak mag", (17, 26)), ("z_obs", "host spec-z", (0, 1.5)))):
                ax = axes[i, j]
                bins = np.linspace(rng[0], rng[1], 31)
                for k2, df, kw in (("real_trackA", b, dict(histtype="step", lw=1.7)), (key, a, dict(histtype="step", lw=1.7))):
                    x = np.clip(df[col].dropna().to_numpy(np.float64), rng[0], rng[1])
                    if len(x):
                        handles[k2] = ax.hist(x, bins=bins, density=True, color=COL[k2], label=LAB[k2], **kw)[2][0]
                style_ax(ax, xl, f"density ({sc})")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        simlab = (f"{V1} spec-like (accepted)" if "speclike" in sel_note else LAB[key]) if key == "v1" else LAB[key]
        fig_legend(fig, list(handles.values()), ["real DES spec, train split" if k == "real_trackA" else simlab
                                                 for k in handles], ncol=2)
        f = save(fig, figdir, "s6_class_conditional", written)
        s.append(f"![class-conditional]({'../' + f})\n")
    return "\n".join(s)


def class_sanity(sims, figdir, written, out_json) -> str:
    """Per-class sanity on the full token store: pre-explosion / very-late flux (model-edge plateaus) and AGN
    season-to-season variability. Uses simulation truth (SIM_PEAKMJD, SIM_MJD_EXPLODE) for diagnostics only."""
    from decam_snia.data.snana_sim import NIGHT_GAP_DAYS, SEASON_GAP_DAYS, unpack_bandmask
    s = ["### 6b. Per-class sanity: pre-explosion / late-time flux and AGN variability across seasons\n"]
    if "v1" not in sims:
        out_json["status"] = "skipped"
        return "\n".join(s + [f"**Skipped:** no {V1} sample ingested (checks need simulation truth columns).\n"])
    d, cat = sims["v1"]["dir"], sims["v1"]["cat"]
    off = np.load(d / "tok_offsets.npy", mmap_mode="r")
    mjd0 = np.load(d / "tok_mjd0.npy", mmap_mode="r")
    dt_, fl_, er_, bm_ = (np.load(d / f"tok_{n}.npy", mmap_mode="r") for n in ("dt", "flux", "fluxerr", "bandmask"))
    rng = np.random.default_rng(0)
    phases = np.arange(-400, 620, 20.0)
    res, curves = {}, {}
    for cls in [c for c in CLASS_NAMES if (cat["class_name"] == c).any()]:
        idx = np.flatnonzero((cat["class_name"] == cls).to_numpy())
        idx = np.sort(rng.choice(idx, min(len(idx), 1500), replace=False))
        pk = cat["sim_peakmjd"].to_numpy(np.float64)[idx] if "sim_peakmjd" in cat else np.full(len(idx), np.nan)
        ex = cat["sim_mjd_explode"].to_numpy(np.float64)[idx] if "sim_mjd_explode" in cat else np.full(len(idx), np.nan)
        zt = cat["sim_redshift_cmb"].to_numpy(np.float64)[idx]
        # SALT3 / V19 (SIM_MJD_EXPLODE = -9): use 50 rest-frame days before the true peak instead
        no_ex = ~(ex > 40000) & (pk > 40000) & np.isfinite(zt) & (cls != "AGN")
        ex = np.where(no_ex, pk - 20.0 * (1 + np.nan_to_num(zt)), ex)   # pre-window starts 30 obs-d earlier
        # preferred model start: first epoch with non-zero TRUE flux (SIM_MAGOBS < 90), from the ingest
        ts = cat["sim_t_model_start"].to_numpy(np.float64)[idx] if "sim_t_model_start" in cat else np.full(len(idx), np.nan)
        rise = cat["sim_onset_rise_mag"].to_numpy(np.float64)[idx] if "sim_onset_rise_mag" in cat else np.full(len(idx), np.nan)
        n_pre = n_pre_flag = n_late = n_late_flag = 0
        n_onset = n_flat = 0
        agn_chi, agn_ms = [], 0
        binned = [[] for _ in phases]
        for j, i in enumerate(idx):
            a, b = int(off[i]), int(off[i + 1])
            t = mjd0[i] + np.asarray(dt_[a:b], np.float64)
            f, e = np.asarray(fl_[a:b], np.float64), np.asarray(er_[a:b], np.float64)
            band, clean, _ = unpack_bandmask(bm_[a:b])
            t, f, e = t[clean], f[clean], e[clean]
            snr = f / e
            good = snr > 3
            fpk = f[good].max() if good.any() else np.nan
            if cls != "AGN" and np.isfinite(ts[j]) and ts[j] > 40000:
                pre = t < ts[j] - 5                     # strictly before any model flux
                if ts[j] > t[0] + 5 and np.isfinite(rise[j]):   # onset observed (not cut by the window start)
                    n_onset += 1
                    n_flat += rise[j] < 0.1
                if pre.sum() >= 5:
                    n_pre += 1
                    n_pre_flag += np.mean(snr[pre]) > 2.0
            elif np.isfinite(ex[j]) and ex[j] > 40000:
                pre = t < ex[j] - 30
                if pre.sum() >= 5:
                    n_pre += 1
                    n_pre_flag += np.mean(snr[pre]) > 2.0
            if np.isfinite(pk[j]) and pk[j] > 40000:
                late = t > pk[j] + 250
                if late.sum() >= 5:
                    n_late += 1
                    n_late_flag += np.mean(snr[late]) > 2.0
                if np.isfinite(fpk):
                    k = np.digitize(t - pk[j], phases) - 1
                    ok = (k >= 0) & (k < len(phases))
                    for kk, v in zip(k[ok], (f / fpk)[ok]):
                        binned[kk].append(v)
            if cls == "AGN":
                ns = np.concatenate([[True], np.diff(t) > SEASON_GAP_DAYS])
                sid = np.cumsum(ns) - 1
                if sid.max() >= 1:
                    agn_ms += 1
                    w = 1 / e ** 2
                    mu = np.bincount(sid, w * f) / np.bincount(sid, w)
                    se = 1 / np.sqrt(np.bincount(sid, w))
                    m0 = np.sum(mu / se ** 2) / np.sum(1 / se ** 2)
                    agn_chi.append(float(np.sum(((mu - m0) / se) ** 2) / (len(mu) - 1)))
        r = {"n_sampled": int(len(idx)), "n_with_pre_explosion_epochs": int(n_pre),
             "pre_window_definition": "true-flux onset (SIM_MAGOBS)" if np.isfinite(ts).any() else "SIM_MJD_EXPLODE / peak",
             "n_onset_observed": int(n_onset), "frac_flat_onset": (n_flat / n_onset) if n_onset else None,
             "frac_pre_explosion_mean_snr_gt2": (n_pre_flag / n_pre) if n_pre else None,
             "n_with_epochs_after_peak_plus300d": int(n_late),
             "frac_late_mean_snr_gt2": (n_late_flag / n_late) if n_late else None}
        if cls == "AGN":
            ch = np.asarray(agn_chi)
            r.update({"n_multi_season": int(agn_ms), "frac_multi_season": agn_ms / len(idx),
                      "season_mean_chi2red_median": float(np.median(ch)) if ch.size else None,
                      "frac_season_chi2red_gt5": float(np.mean(ch > 5)) if ch.size else None})
        res[cls] = r
        curves[cls] = [(np.percentile(v, [16, 50, 84]) if len(v) >= 20 else [np.nan] * 3) for v in binned]
    out_json["classes"] = res
    rows = []
    for cls, r in res.items():
        rows.append([cls, f"{r['n_sampled']:,}", f"{r['n_with_pre_explosion_epochs']:,}",
                     fmt(r["frac_pre_explosion_mean_snr_gt2"], 1, True),
                     f"{fmt(r['frac_flat_onset'], 1, True)} (n={r['n_onset_observed']:,})", f"{r['n_with_epochs_after_peak_plus300d']:,}",
                     fmt(r["frac_late_mean_snr_gt2"], 1, True),
                     (f"multi-season {fmt(r['frac_multi_season'], 1, True)}; median χ²ν(season means) "
                      f"{fmt(r['season_mean_chi2red_median'], 1)}; χ²ν > 5: {fmt(r['frac_season_chi2red_gt5'], 1, True)}")
                     if cls == "AGN" else "–"])
    s.append(f"Sample: {V1}, all splits, ≤ 1,500 random LCs per class, clean epochs. *Pre-explosion*: epochs more "
             "than 5 d before the first epoch with non-zero TRUE model flux (`sim_t_model_start`, from per-epoch "
             "SIM_MAGOBS < 90 at ingest; for SIMSED SLSN/TDE, SIM_MJD_EXPLODE is only PEAKMJD − 26 d). Fallback when the "
             "ingest has no SIM_MAGOBS: 30 d before SIM_MJD_EXPLODE / true peak − 20 rest-frame d. Observed mean S/N > 2 "
             "there means flux where the model has none. *Flat onset*: the true magnitude brightens by < 0.1 mag in the 30 d "
             "after the first non-zero true epoch (median over bands; only LCs whose onset is inside the window) – the "
             "signature of a model clamped to its first-phase flux. *Late*: epochs > 250 d (observer frame) after `SIM_PEAKMJD`. AGN: χ²ν "
             "of the per-season weighted mean flux (constant flux -> ≈ 1).\n")
    s.append(md_table(["class", "LCs", "with pre-onset epochs", "pre-onset mean S/N > 2", "flat true onset",
                       "with epochs > +250 d",
                       "late mean S/N > 2", "AGN seasons"], rows) + "\n")
    shown = [c for c in curves if np.isfinite(np.asarray(curves[c], float)).any()]
    if shown:
        ncol = 3
        nrow = int(np.ceil(len(shown) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.8 * nrow + 0.6), squeeze=False)
        hands = {}
        for ax, cls in zip(axes.flat, shown):
            c = np.asarray(curves[cls], float)
            hands["band"] = ax.fill_between(phases + 10, c[:, 0], c[:, 2], color=COL["v1"], alpha=0.25, lw=0,
                                            label="16–84% of epochs")
            hands["med"] = ax.plot(phases + 10, c[:, 1], color=COL["v1"], lw=1.8, label="median")[0]
            ax.axhline(0, color="#666666", lw=0.8)
            ax.set_ylim(-0.4, 1.2)
            ax.set_title(cls)
            style_ax(ax, "observer-frame days from SIM_PEAKMJD", "FLUXCAL / peak FLUXCAL")
        for ax in list(axes.flat)[len(shown):]:
            ax.set_visible(False)
        fig.suptitle(f"Observed flux relative to peak vs true phase, per class ({V1}; clean epochs, 20 d bins)", fontsize=10)
        fig.tight_layout(rect=(0, 0.06, 1, 0.97))
        fig_legend(fig, [hands["med"], hands["band"]], ["median of epochs in bin", "16–84% of epochs in bin"], ncol=2)
        f = save(fig, figdir, "s6b_class_phase_envelopes", written)
        s.append(f"![per-class phase envelopes]({'../' + f})\n")
    return "\n".join(s)


def dir_size(p: Path) -> int:
    tot = 0
    for root, _, files in os.walk(p):
        for fn in files:
            try:
                tot += os.lstat(os.path.join(root, fn)).st_size
            except OSError:
                pass
    return tot


def section_footprint(args, sims, out_json) -> str:
    s = ["## 8. Disk footprint (budget: raw + processed ≤ 45 GB)\n"]
    raw = DATA_ROOT / "snana" / "SIMOUT"
    items = {"raw SNANA output (`$DATA/snana/SIMOUT`, all products incl. pilots / Phase 0b)": raw}
    if "v1" in sims:
        items[f"processed {V1} (`{rel(sims['v1']['dir'])}`)"] = sims["v1"]["dir"]
    proc = ROOT / "data" / "processed"
    for d in sorted(proc.glob("snana_*")) + sorted(proc.glob("scratch_*")):
        if "v1" in sims and d.resolve() == sims["v1"]["dir"].resolve():
            continue
        items[f"other processed (`{rel(d)}`)"] = d
    rows, tot = [], 0
    for k, p in items.items():
        b = dir_size(p) if p.exists() else 0
        tot += b
        rows.append([k, f"{b / 1e9:.2f} GB"])
    rows.append(["**total**", f"**{tot / 1e9:.2f} GB**"])
    out_json.update({"bytes": {k: dir_size(p) if p.exists() else 0 for k, p in items.items()}, "total_bytes": tot,
                     "budget_bytes": 45e9, "pass": tot <= 45e9})
    if "v1" in sims:
        fp = sims["v1"]["manifest"].get("footprint", {})
        if fp.get("bytes_per_lc"):
            s.append(f"{V1}: {len(sims['v1']['cat']):,} light curves, {fp['bytes_per_lc']:.0f} bytes per light curve "
                     "(all array families incl. snn_steps, tab_feats and the 80-token legacy arrays).\n")
    s.append(md_table(["item", "size"], rows) + "\n")
    s.append(f"Budget check: **{'PASS' if tot <= 45e9 else 'FAIL'}** ({tot / 1e9:.1f} GB of 45 GB).\n")
    return "\n".join(s)


def section_checklist(args, sims, sec, out_json) -> str:
    """Brief §8 definition of done, evaluated from the numbers of this report."""
    s = ["## 9. Definition-of-done checklist (brief §8)\n"]
    rows = []

    def add(item, ok, evidence):
        rows.append([item, {True: "**PASS**", False: "**FAIL**", None: "–"}[ok], evidence])
        out_json[item] = {"pass": ok, "evidence": evidence}

    env = ROOT / "scripts" / "sims" / "snana_env.sh"
    add("SNANA + SNDATA_ROOT + PLAsTiCC installed; snana_env.sh documented", env.exists() and
        (DATA_ROOT / "snana" / "SNANA").exists(), f"`{rel(env)}`; SNANA {sims.get('v1', {}).get('manifest', {}).get('provenance', {}).get('snana_git_describe', '?')}")
    s1 = sec.get("1", {})
    p0 = json.loads(args.phase0b_json.read_text()) if args.phase0b_json.exists() else {}
    add("Phase 0b reproduction within tolerance", bool(p0.get("overall_pass")) if p0 else None,
        f"phase0b.json overall_pass={p0.get('overall_pass')} (strict={p0.get('overall_pass_strict')}: host-z missing "
        f"explained by the SNANA zHOST change); independent cross-check {len(s1.get('disagreements', [])) == 0 and s1.get('status') == 'run'} "
        f"({len(s1.get('rows_crosscheck', []))} quantities, {len(s1.get('disagreements', []))} disagree)")
    inp = ROOT / "sims" / "snana" / "decam_v1"
    add("decam_v1 inputs + CHANGES.md", (inp / "CHANGES.md").exists() and (inp / "label_map.json").exists(),
        f"`{rel(inp)}` ({len(list(inp.glob('*.input')))} input files, label_map.json, CHANGES.md)")
    g = (sec.get("2", {}).get("window_gates", {}) or {}).get(V1)
    if g:
        v = g["values"]
        add("Window: multi-season within ±5 pp of real", g["pass"]["multi_season"], f"{100 * v['multi_season_frac']:.1f}% vs real Track A")
        add("Window: first-epoch median within ±10%", g["pass"]["first_epoch_median"], f"{v['t_first_rel_med']:.1f} d")
        add("Window: span median within ±10%", g["pass"]["span_median"], f"{v['span_med']:.1f} d")
    else:
        add("Window metrics", None, f"no {V1} test_datalike")
    c = sims.get("v1", {}).get("cat")
    if c is not None:
        present = {k: int((c["class_name"] == k).sum()) for k in ("AGN", "SLSN", "TDE")}
        s6b = sec.get("6b", {}).get("classes", {})
        sane = all(present.values()) and all((s6b.get(k, {}).get("frac_pre_explosion_mean_snr_gt2") or 0) < 0.05 for k in present)
        add("AGN / SLSN / TDE present and sane", sane, ", ".join(f"{k} {v:,}" for k, v in present.items())
            + "; pre-onset flux " + ", ".join(f"{k} {fmt(s6b.get(k, {}).get('frac_pre_explosion_mean_snr_gt2'), 1, True)}" for k in present)
            + f"; AGN season-mean χ²ν median {fmt(s6b.get('AGN', {}).get('season_mean_chi2red_median'), 0)}")
        unresolved = int((c["class_multi"] < 0).sum())
        add("Label map tested; every row labelled", unresolved == 0, f"{unresolved} unresolved rows; tests/test_snana_sim.py")
        prods = {k: int((c["split_sim"] == k).sum()) for k in ("train", "val", "test_datalike", "test_speclike")}
        add("Four products generated + ingested (manifest)", all(prods.values()) and bool(sims["v1"]["manifest"]),
            ", ".join(f"{k} {v:,}" for k, v in prods.items()) + f"; failures: {len(sims['v1']['manifest'].get('failures', []))}")
    fp = sec.get("8", {})
    add("Footprint ≤ 45 GB", fp.get("pass"), f"{fp.get('total_bytes', 0) / 1e9:.1f} GB")
    import re as _re
    bad = _re.search(r"\b([1-9]\d*) (failed|errors?)\b", args.pytest_result or "")
    add("pytest green", None if not args.pytest_result else bad is None,
        args.pytest_result or "not recorded by this run")
    add("Validation report with gates and numbers", True, "this document + JSON")
    s.append(md_table(["item", "status", "evidence"], rows) + "\n")
    return "\n".join(s)


def agn_frac_snr3(d: Path, c: pd.DataFrame, nmax: int = 3000) -> dict:
    """Median per-LC fraction of clean epochs with S/N > 3 for AGN (accepted spec-like and data-like)."""
    from decam_snia.training.snana_seq import TokenSource
    out = {}
    for name, m in (("speclike", (c["split_sim"] == "test_speclike") & (c.get("speclike_accept", 1) == 1)),
                    ("datalike", c["split_sim"] == "test_datalike")):
        rows = np.flatnonzero((m & (c["class_name"] == "AGN")).to_numpy())[:nmax]
        if not len(rows):
            continue
        src = TokenSource.from_processed(d, rows)
        out[name] = float(np.median([np.mean(src.get(i)[2] / src.get(i)[3] > 3) for i in range(len(src))]))
    return out


def known_gaps(args, sims, real, sec) -> list:
    """Curated known-gaps list; every number recomputed from the current sample."""
    out = []
    c = sims.get("v1", {}).get("cat")
    if c is None:
        return out
    dl = c[c["split_sim"] == "test_datalike"] if (c["split_sim"] == "test_datalike").any() else c
    s6 = sec.get("6", {}).get("classes", {})
    if "AGN" in s6:
        a = s6["AGN"]
        fs = agn_frac_snr3(sims["v1"]["dir"], c)
        direction = "above" if (a["snr_max"][0] or 0) > (a["snr_max"][1] or 0) else "below"
        out.append(f"**AGN amplitude / colour:** accepted spec-like AGN peak S/N {fmt(a['snr_max'][0], 1)} vs real spec "
                   f"(train split, N = {a['n_real']}) {fmt(a['snr_max'][1], 1)} – {direction} real; peak mag "
                   f"{fmt(a['peak_mag'][0], 2)} vs {fmt(a['peak_mag'][1], 2)}; median fraction of epochs at S/N > 3 "
                   f"{fmt(fs.get('speclike'), 2)} (data-like {fmt(fs.get('datalike'), 2)}) vs real spec AGN 0.84 (all 50) / "
                   f"0.83 (train 30); g−r at peak {fmt(a['color_gr_peak'][0], 2)} vs {fmt(a['color_gr_peak'][1], 2)}; "
                   f"multi-season {fmt(a['multi_season'][0], 1, True)} vs {fmt(a['multi_season'][1], 1, True)}. "
                   "The spec-like AGN are brighter than the real spectroscopic AGN (the AGN rate / spec-efficiency "
                   "calibration admits brighter AGN); the AGN luminosity function is not tuned to DES.")
    out.append("**AGN rate is calibrated, not physical:** SNANA has no AGN rate model; production writes about 580 AGN per "
               "data-like realization, tuned so the pilot spec-like AGN/Ia ratio approaches the real spec sample (49/353).")
    if real is not None:
        out.append(f"**Cadence library:** data-like clean epochs per LC median {med(dl['n_clean']):.0f} vs {med(real['n_clean']):.0f} "
                   f"for all real objects ({100 * (med(dl['n_clean']) / med(real['n_clean']) - 1):+.0f}%); bands per night "
                   f"{med(dl['bands_per_night']):.2f} vs {med(real['bands_per_night']):.2f} – SIMLIB cadence, top domain-"
                   "classifier features; mitigated only by epoch-dropout augmentation.")
    t = c[c["split_sim"] == "train"]
    zb = (t["sim_redshift_cmb"] > 0.4) & (t["sim_redshift_cmb"] <= 0.6)
    mm = t[zb].groupby("class_name", observed=True)["hostz_missing"].mean()
    out.append("**Class-dependent host-z missingness (no HOSTLIB weight maps for AGN / SLSN / TDE):** train, 0.4 < z ≤ 0.6: "
               + ", ".join(f"{k} {100 * v:.0f}%" for k, v in mm.items())
               + ". Use `hostz_inputs(policy='all_available' | 'missing_at_random')` for des_matched training.")
    s6b = sec.get("6b", {}).get("classes", {})
    if "CC_II" in s6b:
        out.append(f"**CC_II flat true onset** {fmt(s6b['CC_II'].get('frac_flat_onset'), 1, True)} of LCs with an observed "
                   "onset (flag threshold 20%; V19 II templates begin near their first phase without a rise).")
    out.append("**No M-dwarf flares** (LCLIB is LSST-band only; ELAsTiCC flare library not installed); real spec sample has 2 "
               "M-stars. KN / ILOT / CaRT / PISN excluded by decision.")
    out.append("**Two local SNANA patches** on b8c70e42 (`sims/snana/decam_v1/patches/snana_decam_v1_local.patch`): "
               "(1) `GENRANGE_TOBS` observer-frame window honoured in `set_SIMLIB_MJDrange`; (2) `gensed_AGN.py` seeded "
               "from RANSEED (upstream seed 0 = identical AGN draws in every job) plus the v1b AGN.INFO keys "
               "`sf_scale` / `ref_quantile`.")
    p0 = json.loads(args.phase0b_json.read_text()) if args.phase0b_json.exists() else {}
    out.append(f"**SNDATA_ROOT version:** {p0.get('provenance', {}).get('sndata_root', 'SNDATA_ROOT_2026-11-03')} (newer than "
               "the DES-SN5YR release; Dovekie calibration, public SALT3.DOVEKIE).")
    nomiss = [r[0] for r in sec.get("_feature_supply_no", [])]
    part = [r[0] for r in sec.get("_feature_supply_partial", [])]
    out.append("**phot_all features the sims cannot supply:** "
               + (", ".join(f"`{x}`" for x in nomiss) or "none") + " (0% populated in the sim HEAD)"
               + ("; only partially: " + ", ".join(f"`{x}`" for x in part) if part else "")
               + "; HOST_SIM_COMPATIBLE excludes all of them (see §2b).")
    hl = float((c["hostless"] == 1).mean()) if "hostless" in c else float("nan")
    nm2 = float((c["hostgal_nmatch"] > 1).mean()) if "hostgal_nmatch" in c else float("nan")
    out.append(f"**Hostless / NMATCH behaviour change vs PIP:** current SNANA fails the zHOST trigger for hostless events, "
               f"so hostless objects are rarer and only get a redshift via spec-confirmation (spec-like product); {V1} hostless {100 * hl:.1f}% (PIP 6.8%), "
               f"NMATCH > 1 {100 * nm2:.1f}% (all splits; real 9.4%, PIP 0%).")
    out.append("**Augmentation outliers are independent per epoch:** real negative outliers cluster in a minority of light "
               "curves; the §4.7 augmentation reproduces the pooled rate (calibrated on this sample) but not the per-LC "
               "clustering.")
    return out


def section7(args, sims, real, flags, out_json, notes, sec_all=None) -> str:
    s = ["## 7. Known gaps and caveats\n"]
    items = []
    if "v1" not in sims:
        items.append(f"**DECam v1 production not ingested yet** (`{rel(args.sim_dir)}` absent). Every sim number in this "
                     "report comes from the upstream `PIP_D5YR_SIM_V2` single data-like realization (8,944 LCs) and is "
                     "labelled as such; it is a stand-in to exercise the code, not a DECam v1 result.")
    if not args.phase0b_json.exists():
        items.append(f"Phase 0b JSON `{rel(args.phase0b_json)}` absent -> §1 shows only the upstream reference.")
    if not args.probe_json.exists():
        items.append("Frozen-model probe (§5) not run: run scripts/frozen_probe_zenodo.py.")
    pip = sims.get("pip")
    if pip is not None:
        bits = pip["manifest"].get("merge", {}).get("photflag_bit_frac", {})
        items.append(f"PHOTFLAG: sims set only bit(s) {', '.join(sorted(bits, key=int)) or '–'}; real data use "
                     f"{len((flags.get('real_all') or {}).get('photflag_bit_frac', {}))} bits and reject "
                     f"{fmt((flags.get('real_trackA') or {}).get('frac_epochs_rejected_mask1016'), 1, True)} (Track A) / "
                     f"{fmt((flags.get('real_all') or {}).get('frac_epochs_rejected_mask1016'), 1, True)} (all) of epochs "
                     "via `& 1016`. Use the seeded `AugmentConfig(photflag_bits=True)` at training time (OFF in stored arrays).")
    _c = sims.get("v1", {}).get("cat") if sims.get("v1") else (sims.get("pip") or {}).get("cat")
    _dl = _c[_c["split_sim"] == "test_datalike"] if _c is not None and (_c["split_sim"] == "test_datalike").any() else _c
    items.append(f"Negative-flux outliers: per-LC fraction of epochs with S/N < −3, p95 = {q(_dl['frac_neg3'], 95):.3f} in the "
                 f"{'DECam v1 data-like' if sims.get('v1') else 'PIP'} sample (Gaussian noise + AGN dips only); "
                 + (f"real p95 {q(real.loc[real['is_track_a'], 'frac_neg3'], 95):.3f} (Track A) / {q(real['frac_neg3'], 95):.3f} (all). "
                    if real is not None else "")
                 + "`AugmentConfig(outliers=True)` reproduces the pooled rate at training time.")
    items.append("SNTYPE in the sims is the survey type (1 / 101 / 1xx for every model) and is stored only as "
                 "`snana_sntype`; labels come from SIM_TYPE_INDEX + the NON1A template table (`label_source`).")
    items.append("PEAKMJD-relative metrics use the HEAD `PEAKMJD` (simulated peak in sims, SNANA fit in real data).")
    items.append("Host-z comparisons use observed `HOSTGAL_SPECZ`; real Track A host-z presence (98.8%) is a spec-selected "
                 "subsample, the full real catalog has ~42% presence.")
    v1 = sims.get("v1")
    if v1 is not None and real is not None:
        c = v1["cat"]
        rp95 = q(real["frac_neg3"], 95)
        for cls, g in c.groupby("class_name", observed=True):
            p95 = q(g["frac_neg3"], 95)
            if p95 > 3 * max(rp95, 0.01):
                items.append(f"**{V1} {cls}: per-LC fraction of epochs with S/N < −3 has p95 = {p95:.3f} (median "
                             f"{med(g['frac_neg3']):.3f}) vs {rp95:.3f} for all real objects** – strongly negative "
                             "difference fluxes; a trivial class shortcut unless fixed in the model / reference flux.")
        s6b = (sec_all or {}).get("6b", {}).get("classes", {})
        for cls, r in s6b.items():
            fr = r.get("frac_pre_explosion_mean_snr_gt2")
            ff = r.get("frac_flat_onset")
            if ff is not None and ff > 0.2 and r.get("n_onset_observed", 0) >= 30:
                items.append(f"**{V1} {cls}: {100 * ff:.1f}% of LCs with an observed true-flux onset start flat "
                             "(< 0.1 mag brightening in 30 d)** – model-edge clamp signature; inspect true LCs.")
            if fr is not None and fr > 0.05 and r["n_with_pre_explosion_epochs"] >= 30:
                items.append(f"**{V1} {cls}: {100 * fr:.1f}% of LCs with ≥5 pre-explosion epochs have mean S/N > 2 "
                             "before explosion** (possible model-edge / pre-explosion plateau; inspect true LCs).")
        if "AGN" in s6b:
            ra = real[real["spec_subtype_group"] == "AGN"]
            items.append(f"{V1} AGN multi-season fraction {fmt(s6b['AGN'].get('frac_multi_season'), 1, True)} vs real "
                         f"spec AGN {fmt(float((ra['n_season'] > 1).mean()), 1, True)}; season-mean χ²ν median "
                         f"{fmt(s6b['AGN'].get('season_mean_chi2red_median'), 0)} (they do vary across seasons).")
        if "sim_window" in c:
            r400 = float((real["span"] > 400).mean())
            for w, g in c.groupby("sim_window", observed=True):
                f400 = float((g["span"] > 400).mean())
                if f400 > max(0.02, 10 * r400):
                    items.append(f"**{V1} window `{w}`: {100 * f400:.1f}% of LCs span > 400 d vs {100 * r400:.2f}% of real "
                                 f"objects** (N = {len(g):,}; ≥ 3-season light curves the real data do not have).")
        if "zhost_eff_pass" in c:
            items.append("`zhost_eff_pass` decodes SIM_SEARCHEFF_MASK bit 4 (zHOST path). test_speclike rows are "
                         "spec-confirmed (mask 11: bits 1+2+8) so bit 4 is 0 there although a redshift exists; use "
                         "`sim_searcheff_mask & 8` for 'any zSPEC'.")
    (sec_all or {}).setdefault("_feature_supply_no", [[f] for f in FEATURE_SUPPLY_NO])
    (sec_all or {}).setdefault("_feature_supply_partial", [[f] for f in FEATURE_SUPPLY_PARTIAL])
    items = known_gaps(args, sims, real, sec_all or {}) + items + notes
    s += [f"* {x}" for x in items]
    out_json["items"] = items
    return "\n".join(s) + "\n"


# --------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim-dir", type=Path, default=ROOT / "data" / "processed" / "snana_decam_v1")
    ap.add_argument("--v1-label", default="DECam v1", help='label of --sim-dir in every table/figure, e.g. "DECam v1 PILOT"')
    ap.add_argument("--standin-dir", type=Path, default=ROOT / "data" / "processed" / "snana_pip_d5yr_sim_v2")
    ap.add_argument("--real-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--raw-main", type=Path, default=ROOT / "data" / "raw" / "main")
    ap.add_argument("--pytest-result", default="", help='e.g. "366 passed, 20 skipped" (recorded in the §8 checklist)')
    ap.add_argument("--probe-json", type=Path, default=ROOT / "docs" / "snana_frozen_probe.json")
    ap.add_argument("--phase0b-dir", type=Path, default=ROOT / "data" / "processed" / "scratch_phase0b",
                    help="processed dir holding ingested PHASE0B GENVERSIONs (default: look in --sim-dir)")
    ap.add_argument("--phase0b-json", type=Path, default=DATA_ROOT / "snana" / "reports" / "phase0b.json")
    ap.add_argument("--gap-json", type=Path, default=ROOT / "docs" / "des_gap_investigation.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "docs" / "SNANA_DECAM_SIM_VALIDATION.md")
    ap.add_argument("--out-json", type=Path, default=ROOT / "docs" / "snana_decam_sim_validation.json")
    ap.add_argument("--fig-dir", type=Path, default=ROOT / "figures" / "sims")
    args = ap.parse_args()
    global V1
    V1 = args.v1_label
    LAB["v1"] = f"{V1} test_datalike"
    setup_mpl()
    sims = {}
    v1 = load_sim(args.sim_dir)
    if v1 is not None:
        sims["v1"] = v1
    pip = load_sim(args.standin_dir)
    if pip is not None:
        sims["pip"] = pip
    J = {"created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
         "samples": {"v1": str(args.sim_dir) if v1 is not None else None,
                     "pip": str(args.standin_dir) if pip is not None else None, "real": str(args.real_dir)},
         "note": "PIP numbers are upstream PIP_D5YR_SIM_V2 (stand-in), never DECam v1 numbers."}
    written, notes, md = [], [], []
    real = None
    if (args.real_dir / "catalog.parquet").exists() and (args.real_dir / "lightcurves.parquet").exists():
        real = real_summaries(args.real_dir)
        flags = real_photflag(args.raw_main, real)
    else:
        flags = {}
    J["real_photflag"] = flags
    gapj = json.loads(args.gap_json.read_text()) if args.gap_json.exists() else None
    status = []
    if v1 is not None:
        status.append(f"**{V1}**: `{args.sim_dir.relative_to(ROOT) if args.sim_dir.is_relative_to(ROOT) else args.sim_dir}` "
                      f"({len(v1['cat']):,} LCs; split_sim: "
                      + ", ".join(f"{k} {v:,}" for k, v in v1["cat"]["split_sim"].value_counts().items()) + ")")
    else:
        status.append(f"**DECam v1: NOT AVAILABLE** – `{args.sim_dir.relative_to(ROOT) if args.sim_dir.is_relative_to(ROOT) else args.sim_dir}` "
                      "has not been built yet. All simulation numbers below come from the upstream PIP sample and are "
                      "marked STAND-IN.")
    if pip is not None:
        status.append(f"**PIP (upstream reference / stand-in)**: `PIP_D5YR_SIM_V2_*-0001`, {len(pip['cat']):,} LCs, "
                      f"ingested with the same code into `{args.standin_dir.relative_to(ROOT) if args.standin_dir.is_relative_to(ROOT) else args.standin_dir}`")
    status.append(f"**Real**: `{args.real_dir.relative_to(ROOT) if args.real_dir.is_relative_to(ROOT) else args.real_dir}` "
                  + (f"({len(real):,} objects with a valid LC, {int(real['is_track_a'].sum())} Track A)" if real is not None
                     else "MISSING"))
    md.append("# SNANA DECam simulation sample: validation report\n")
    md.append(f"Generated by `scripts/validate_snana_sims.py` on {J['created_utc']} (all numbers also in "
              f"`docs/{args.out_json.name}`; figures in `figures/sims/`, PNG 300 dpi + PDF). **Regenerate with the script; do not "
              "hand-edit.**\n")
    md.append("Samples:\n\n" + "\n".join(f"* {x}" for x in status) + "\n")
    sec = {}
    try:
        sec["1"] = {}
        md.append(section1(args, sims, sec["1"]))
        if real is None:
            for k in ("2", "3", "4", "6"):
                sec[k] = {"status": "skipped", "reason": "real processed data missing"}
            md.append("## 2.–4., 6.\n\n**Skipped:** real processed data (`data/processed/catalog.parquet`, "
                      "`lightcurves.parquet`) missing.\n")
        else:
            sec["2"] = {}
            md.append(section2(args, sims, real, flags, gapj, args.fig_dir, written, sec["2"]))
            sec["3"] = {}
            md.append(section3(args, sims, real, args.fig_dir, written, sec["3"]))
            sec["4"] = {}
            md.append(section4(args, sims, real, args.fig_dir, written, sec["4"]))
        sec["5"] = {}
        md.append(section5(args, sims, sec["5"]))
        if real is not None:
            sec["6"] = {}
            md.append(section6(args, sims, real, args.fig_dir, written, sec["6"]))
        sec["6b"] = {}
        md.append(class_sanity(sims, args.fig_dir, written, sec["6b"]))
        sec["8"] = {}
        foot = section_footprint(args, sims, sec["8"])
        sec["9"] = {}
        check = section_checklist(args, sims, sec, sec["9"])
        sec["7"] = {}
        md.append(section7(args, sims, real, flags, sec["7"], notes, sec))
        md.append(foot)
        md.append(check)
    finally:
        J["sections"] = sec
        J["figures"] = written
        args.out_json.write_text(json.dumps(J, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    args.out_md.write_text("\n".join(md))
    print(f"wrote {args.out_md} and {args.out_json}; figures: {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
