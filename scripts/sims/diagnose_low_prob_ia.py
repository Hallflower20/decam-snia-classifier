#!/usr/bin/env python
"""Diagnose real spectroscopic SNe Ia that every classifier scores ~0 (DECam v1 coverage check).

For a list of real SNIDs (default: the six low-probability real Ia) this script

1. fits SALT3.DOVEKIE (the DECam v1 / DES-SN5YR LCFIT model, read from the local DES-SN5YR copy) at the known
   redshift to all real spectroscopic Train+Val objects (context population; Locked Test is never read: rows with
   split == "test" are dropped before anything else) and to a random sample of DECam v1 *train* Ia (same fitter,
   so fitted x1 / c / chi2 / Hubble residuals are directly comparable with the sim);
2. fits the six objects with SALT3 at free redshift and with the non-Ia SED libraries the sim actually uses
   (V19 CC templates, SIMSED 91bg, a subset of SIMSED Iax), each with free t0, amplitude and host E(B-V)
   (CCM89, R_V = 3.1), and reports chi2 and the implied rest-frame peak M_B;
3. writes a JSON summary (``--out-json``) and per-object fit tables.

sncosmo is NOT installed in the shared env; it is loaded from an isolated ``pip install --target`` directory given
by ``--pylib`` (prepended to sys.path) so the env used by running jobs is not touched.
Diagnostic only: no model, label or split file is modified.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_IDS = [1277971, 1879525, 1470031, 1674054, 1280201, 1782036]
BANDS = {0: "desg", 1: "desr", 2: "desi", 3: "desz"}
ZP = 27.5
ALPHA, BETA = 0.15, 3.1

G = {}  # per-process globals


def _init(pylib, salt_dir):
    if pylib:
        sys.path.insert(0, pylib)
    warnings.filterwarnings("ignore")
    import sncosmo  # noqa: F401
    from astropy.cosmology import FlatLambdaCDM

    G["sncosmo"] = sncosmo
    G["salt"] = sncosmo.SALT3Source(modeldir=salt_dir, name="salt3-dovekie")
    G["cosmo"] = FlatLambdaCDM(H0=70.0, Om0=0.315)


def _table(t, b, f, e):
    from astropy.table import Table

    return Table({"time": np.asarray(t, float), "band": [BANDS[int(x)] for x in b], "flux": np.asarray(f, float),
                  "fluxerr": np.asarray(e, float), "zp": np.full(len(t), ZP), "zpsys": ["ab"] * len(t)})


def _salt_model(z, mwebv):
    sn = G["sncosmo"]
    m = sn.Model(source=G["salt"], effects=[sn.CCM89Dust()], effect_names=["mw"], effect_frames=["obs"])
    m.set(z=z, mwebv=mwebv)
    return m


def _t0_guess(t, b, f, e, pk):
    """Brightest S/N > 5 r/i epoch (catalog PEAKMJD can be off by ~20 d, e.g. 1277971); fallback PEAKMJD."""
    snr = f / e
    ok = (snr > 5) & np.isin(b, (1, 2))
    if ok.any():
        return float(t[np.argmax(np.where(ok, f, -np.inf))])
    if pk is not None and np.isfinite(pk) and pk > 40000:
        return float(pk)
    return float(t[np.argmax(np.where(snr > 3, f, -np.inf))])


def fit_salt(rec, zfree=False, modelcov=False, _t0=None):
    """rec: dict(key, t, b, f, e, z, mwebv, pk). Returns dict of fitted params."""
    sn = G["sncosmo"]
    t, b, f, e = (np.asarray(rec[k]) for k in "tbfe")
    z = float(rec["z"])
    t0g = _t0_guess(t, b, f, e, rec.get("pk")) if _t0 is None else float(_t0)
    out = {"key": rec["key"], "z_in": z, "ok": False}
    sel = (t > t0g - 25 * (1 + z)) & (t < t0g + 55 * (1 + z))
    if sel.sum() < 5:
        out["err"] = "too few epochs"
        return out
    data = _table(t[sel], b[sel], f[sel], e[sel])
    m = _salt_model(z, rec["mwebv"])
    m.set(t0=t0g)
    try:
        # amplitude guess from the brightest point
        m.set(x0=1e-5)
        mf = m.bandflux(data["band"], data["time"], zp=ZP, zpsys="ab")
        if np.nanmax(mf) > 0:
            m.set(x0=1e-5 * np.nanmax(data["flux"]) / np.nanmax(mf))
        params = ["t0", "x0", "x1", "c"] + (["z"] if zfree else [])
        bounds = {"t0": (t0g - 30, t0g + 30), "x1": (-5, 5), "c": (-0.6, 2.0)}
        if zfree:
            bounds["z"] = (0.01, 1.2)
        res, fm = sn.fit_lc(data, m, params, bounds=bounds, phase_range=(-15, 45), modelcov=modelcov,
                            minsnr=0.0)
        if zfree:  # coarse grid restart to avoid local minima in z
            best = (res.chisq, res, fm)
            for zg in (0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8):
                m2 = _salt_model(zg, rec["mwebv"])
                m2.set(t0=fm.get("t0"), x0=fm.get("x0") * (fm.get("z") / zg) ** 2)
                try:
                    r2, f2 = sn.fit_lc(data, m2, params, bounds=bounds, phase_range=(-15, 45),
                                       modelcov=modelcov, minsnr=0.0)
                    if r2.chisq < best[0]:
                        best = (r2.chisq, r2, f2)
                except Exception:
                    pass
            _, res, fm = best
        if _t0 is None and abs(fm.get("t0") - t0g) > 5:  # re-centre the epoch window once and refit
            again = fit_salt(rec, zfree=zfree, modelcov=modelcov, _t0=fm.get("t0"))
            if again.get("ok"):
                return again
        zz = fm.get("z")
        mb = fm.source_peakmag("bessellb", "ab")
        mu_c = G["cosmo"].distmod(zz).value
        out.update(ok=True, t0=fm.get("t0"), x0=fm.get("x0"), x1=fm.get("x1"), c=fm.get("c"), z=zz,
                   x1_err=res.errors.get("x1", np.nan), c_err=res.errors.get("c", np.nan),
                   chisq=float(res.chisq), ndof=int(res.ndof), mB=float(mb), mu_cosmo=float(mu_c),
                   n_fit=int(len(res.data)) if hasattr(res, "data") else int(sel.sum()),
                   MB_raw=float(mb - mu_c))
    except Exception as ex:  # noqa: BLE001
        out["err"] = repr(ex)[:200]
    return out


# ------------------------------------------------------------------ non-Ia templates
def _read_sed(path):
    op = gzip.open if str(path).endswith(".gz") else open
    rows = []
    with op(path, "rt") as fh:
        for ln in fh:
            s = ln.split()
            if len(s) >= 3 and not ln.lstrip().startswith("#"):
                try:
                    rows.append((float(s[0]), float(s[1]), float(s[2])))
                except ValueError:
                    pass
    a = np.array(rows)
    ph = np.unique(a[:, 0])
    wv = np.unique(a[:, 1])
    fl = np.zeros((len(ph), len(wv)))
    ip = np.searchsorted(ph, a[:, 0])
    iw = np.searchsorted(wv, a[:, 1])
    fl[ip, iw] = a[:, 2]
    return ph, wv, np.clip(fl, 0, None)


def fit_template(args):
    rec, name, cls, path, t0ref = args
    sn = G["sncosmo"]
    try:
        ph, wv, fl = _read_sed(path)
        src = sn.TimeSeriesSource(ph, wv, fl, zero_before=True, name=name)
        m = sn.Model(source=src, effects=[sn.CCM89Dust(), sn.CCM89Dust()], effect_names=["host", "mw"],
                     effect_frames=["rest", "obs"])
        z = float(rec["z"])
        m.set(z=z, mwebv=rec["mwebv"], hostr_v=3.1, hostebv=0.0)
        t, b, f, e = (np.asarray(rec[k]) for k in "tbfe")
        sel = (t > t0ref - 25 * (1 + z)) & (t < t0ref + 55 * (1 + z))
        data = _table(t[sel], b[sel], f[sel], e[sel])
        best = None
        # template peak phase: phase of max integrated flux
        tpk = ph[np.argmax(fl.sum(1))]
        for dt in (-15, -5, 0, 5, 15):
            m.set(t0=t0ref - tpk * (1 + z) + dt, amplitude=1.0)
            mf = m.bandflux(data["band"], data["time"], zp=ZP, zpsys="ab")
            if not np.nanmax(mf) > 0:
                continue
            m.set(amplitude=np.nanmax(data["flux"]) / np.nanmax(mf))
            try:
                r, fm = sn.fit_lc(data, m, ["t0", "amplitude", "hostebv"],
                                  bounds={"hostebv": (0.0, 1.5),
                                          "t0": (t0ref - (tpk + 40) * (1 + z), t0ref - (tpk - 40) * (1 + z))},
                                  minsnr=0.0, guess_amplitude=False, guess_t0=False)
            except Exception:
                continue
            if best is None or r.chisq < best[0]:
                best = (r.chisq, r, fm)
        if best is None:
            return {"name": name, "cls": cls, "ok": False}
        _, r, fm = best
        try:
            MB = fm.source_peakabsmag("bessellb", "ab", cosmo=G["cosmo"])
        except Exception:
            MB = np.nan
        return {"name": name, "cls": cls, "ok": True, "chisq": float(r.chisq), "ndof": int(r.ndof),
                "n": int(sel.sum()), "hostebv": float(fm.get("hostebv")), "t0": float(fm.get("t0")),
                "MB_intrinsic": float(MB)}
    except Exception as ex:  # noqa: BLE001
        return {"name": name, "cls": cls, "ok": False, "err": repr(ex)[:200]}


def salt_chi2_nomodelcov(rec, fit):
    """chi2 of a SALT fit evaluated without model covariance on the same epoch selection as templates."""
    m = _salt_model(fit["z"], rec["mwebv"])
    m.set(t0=fit["t0"], x0=fit["x0"], x1=fit["x1"], c=fit["c"])
    t, b, f, e = (np.asarray(rec[k]) for k in "tbfe")
    z = fit["z"]
    sel = (t > fit["t0"] - 25 * (1 + z)) & (t < fit["t0"] + 55 * (1 + z))
    ph = (t[sel] - fit["t0"]) / (1 + z)
    ok = (ph > -20) & (ph < 50)
    bands = np.array([BANDS[int(x)] for x in b[sel]])
    mf = m.bandflux(bands[ok], t[sel][ok], zp=ZP, zpsys="ab")
    return float(np.sum(((f[sel][ok] - mf) / e[sel][ok]) ** 2)), int(ok.sum())


# ------------------------------------------------------------------ data loading
def real_records(repo: Path):
    cat = pd.read_parquet(repo / "data/processed/catalog.parquet")
    cat = cat[cat.split.isin(["train", "val"])]  # Locked Test never read
    cat = cat[cat.is_spec_ia.fillna(False) | cat.is_spec_non_ia.fillna(False) | cat.is_peculiar_ia.fillna(False)]
    lc = pd.read_parquet(repo / "data/processed/lightcurves.parquet")
    lc = lc[lc.snid.isin(cat.snid) & (lc.clean_flag == 1)]
    recs = {}
    for sn, g in lc.groupby("snid"):
        r = cat[cat.snid == sn].iloc[0]
        g = g.drop_duplicates(["mjd", "band_id", "fluxcal"])
        recs[int(sn)] = dict(key=int(sn), t=g.mjd.values, b=g.band_id.values, f=g.fluxcal.values,
                             e=g.fluxcalerr.values, z=float(r.redshift_final), mwebv=float(r.mwebv),
                             pk=float(r.peakmjd))
    return cat, recs


def sim_records(repo: Path, n_mid: int, n_low: int, seed: int):
    sys.path.insert(0, str(repo / "src"))
    from decam_snia.data.snana_loader import TokenStore

    d = repo / "data/processed/snana_decam_v1"
    cols = ["class_name", "split_sim", "sim_redshift_cmb", "sim_salt2x1", "sim_salt2c", "sim_av", "sim_rv", "mwebv",
            "sim_peakmjd", "peak_mag", "snr_max", "n_clean"]
    c = pd.read_parquet(d / "catalog.parquet", columns=cols)
    c["row"] = np.arange(len(c))
    ia = c[(c.class_name == "Ia") & (c.split_sim == "train") & (c.snr_max > 10)]
    rng = np.random.default_rng(seed)
    a = ia[(ia.sim_redshift_cmb > 0.15) & (ia.sim_redshift_cmb < 0.32)]
    bsel = ia[ia.sim_redshift_cmb < 0.07]
    pick = pd.concat([a.iloc[rng.choice(len(a), min(n_mid, len(a)), replace=False)],
                      bsel.iloc[rng.choice(len(bsel), min(n_low, len(bsel)), replace=False)]])
    ts = TokenStore(d)
    recs = {}
    for _, r in pick.iterrows():
        lc = ts.lc(int(r.row))
        recs[int(r.row)] = dict(key=int(r.row), t=lc.mjd, b=lc.band, f=lc.flux, e=lc.fluxerr,
                                z=float(r.sim_redshift_cmb), mwebv=float(r.mwebv), pk=float(r.sim_peakmjd))
    return pick, recs


def template_list(sndata: Path, plmodels: Path, n_iax: int):
    out = []
    v19 = sndata / "models/NON1ASED/NON1ASED.V19_CC_noHostXT"
    for ln in (v19 / "NON1A.LIST").read_text().splitlines():
        s = ln.split()
        if len(s) >= 4 and s[0] == "NON1A:":
            p = v19 / (s[3] + ".gz") if (v19 / (s[3] + ".gz")).exists() else v19 / s[3]
            out.append((f"V19_{s[1]}_{s[3].replace('pycoco_', '').replace('_noHostCorr.SED', '')}", s[2], p))
    for p in sorted((plmodels / "SIMSED.SNIa-91bg").glob("*.SED*")):
        out.append((p.name.split(".")[0], "91bg", p))
    iax = sorted((plmodels / "SIMSED.SNIax").glob("SED-Iax-*.dat*"))
    for p in iax[:: max(1, len(iax) // n_iax)][:n_iax]:
        out.append((p.name.split(".")[0], "Iax", p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--pylib", required=True, help="pip --target dir containing sncosmo, iminuit, extinction, h5py")
    ap.add_argument("--salt-dir", required=True, help="uncompressed SALT3.DOVEKIE directory")
    ap.add_argument("--sndata", required=True)
    ap.add_argument("--plasticc-models", required=True)
    ap.add_argument("--ids", type=int, nargs="*", default=DEFAULT_IDS)
    ap.add_argument("--n-sim-mid", type=int, default=1500)
    ap.add_argument("--n-sim-low", type=int, default=400)
    ap.add_argument("--n-iax", type=int, default=60)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--refit", action="store_true", help="ignore cached real-object fits")
    a = ap.parse_args()
    repo, outdir = Path(a.repo), Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cat, rrec = real_records(repo)
    print(f"real Train+Val spec objects with LCs: {len(rrec)}", flush=True)
    with Pool(a.nproc, initializer=_init, initargs=(a.pylib, a.salt_dir)) as pool:
        cache = outdir / "real_trainval_salt3_fits.parquet"
        if cache.exists() and not a.refit:
            rf = pd.read_parquet(cache)
        else:
            rf = pd.DataFrame(pool.map(fit_salt, list(rrec.values()), chunksize=4))
            rf = rf.rename(columns={"key": "snid"}).merge(
                cat[["snid", "split", "spec_subtype", "is_spec_ia", "in_des_hd_vincenzi24", "in_des_hd_dovekie",
                     "prob_snn_main", "field"]], on="snid", how="left")
            rf.to_parquet(cache)
        print("real fits done", rf.ok.sum(), flush=True)

        pick, srec = sim_records(repo, a.n_sim_mid, a.n_sim_low, a.seed)
        sf = pd.DataFrame(pool.map(fit_salt, list(srec.values()), chunksize=4)).rename(columns={"key": "row"})
        sf = sf.merge(pick, on="row", how="left")
        sf.to_parquet(outdir / "sim_v1_train_ia_salt3_fits.parquet")
        print("sim fits done", sf.ok.sum(), flush=True)

        targets = [rrec[i] for i in a.ids if i in rrec]
        zf = pd.DataFrame(pool.map(lambda_zfree, targets))
        zf.to_parquet(outdir / "target_salt3_zfree.parquet")

        tl = template_list(Path(a.sndata), Path(a.plasticc_models), a.n_iax)
        tres = []
        for r in targets:
            fx = rf[rf.snid == r["key"]].iloc[0]
            t0ref = fx.t0 if fx.ok else r["pk"]
            jobs = [(r, n, c, p, t0ref) for n, c, p in tl]
            out = pool.map(fit_template, jobs, chunksize=2)
            for o in out:
                o["snid"] = r["key"]
            tres += out
            print("templates done", r["key"], flush=True)
        tdf = pd.DataFrame(tres)
        tdf.to_parquet(outdir / "target_template_fits.parquet")
        # SALT chi2 without model covariance (comparable to template chi2)
        sc = pool.map(_salt_nomc, [(rrec[i], rf[rf.snid == i].iloc[0].to_dict()) for i in a.ids if i in rrec])
        pd.DataFrame(sc).to_parquet(outdir / "target_salt3_chi2_nomodelcov.parquet")
    print("done", flush=True)


def lambda_zfree(rec):
    return fit_salt(rec, zfree=True)


def _salt_nomc(args):
    rec, fit = args
    if not fit.get("ok"):
        return {"snid": rec["key"], "chisq_nomc": np.nan, "n_nomc": 0}
    c2, n = salt_chi2_nomodelcov(rec, fit)
    return {"snid": rec["key"], "chisq_nomc": c2, "n_nomc": n}


if __name__ == "__main__":
    main()
