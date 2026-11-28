"""Round 2 empirical 4-band light-curve template bank built **only** from the SNANA simulations.

Bank
----
* High-SNR simulated light curves (``max SNR > 15``, GP coverage from ``Δt <= -5`` to ``>= +45`` d
  around the GP peak) of each sim class ``0: SNIa, 1: CC_II, 2: CC_Ibc, 3: PecIa`` are turned into
  GP posterior-mean curves on ``Δt ∈ [-60, +150]`` d (1-d steps, 4 bands, units of the band-max peak).
* ``KMeans(5)`` per class (``random_state=0``) → 20 centroid templates, each re-normalized to a
  maximum of 1 over bands. Zero real light curves are read; the bank (plus the sim IDs it used) is
  written to ``artifacts/round2/sim_template_bank.npz``.

Fit (per light curve, strictly per-object)
------------------------------------------
``model_b(t) = A_b · T_b((t - t_ref - dt0) / stretch)`` with ``t_ref`` the observed peak epoch,
``dt0 ∈ [-45, +25]`` d (2.5-d steps; the negative range captures post-peak-only SNe Ia) and
``stretch ∈ [0.45, 1.65]`` (13 values; ``tpl-r3.0`` – Round 2 used ``[0.65, 1.55]``, which clipped
low-z bright real SNe Ia against z ≈ 0.45 sim templates). Fluxes are normalized by the observed
peak; the effective error adds a 10% systematic floor plus a 0.03 (peak-flux units) absolute floor
``e_eff = sqrt(e² + (0.10 · max(f, 0))² + 0.03²)`` (Round 2: 5%, no absolute floor). Amplitudes are the
analytic non-negative weighted least-squares solution, either one shared ``A`` (*fixed colour*) or
one ``A_b`` per band (*free band amplitude*). Observations with ``t - t_ref ∈ [-100, +200]`` d enter.

Features (:data:`TEMPLATE_NAMES`, 16): best ``log1p(χ²_ν)`` per class (4 fixed + 4 free), the
log-χ² differences CC − Ia, the best Ia stretch / ``dt0`` and the error-weighted cosine similarity
between the data and the best Ia fixed-colour model.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia.features.physics_features import (
    GP_WINDOW,
    LAMBDA_EFF,
    _limit_threads,
    gp_fit,
    gp_predict,
)

TEMPLATE_VERSION = "tpl-r3.0"
TPL_PHASES = np.arange(-60.0, 150.0 + 1e-9, 1.0)
DT0_GRID = np.arange(-45.0, 25.0 + 1e-9, 2.5)
STRETCH_GRID = np.linspace(0.45, 1.65, 13)
N_PER_CLASS = 5
CLASS_NAMES = ("SNIa", "CC_II", "CC_Ibc", "PecIa")
SYS_FLOOR = 0.10
ABS_FLOOR = 0.03
FIT_WINDOW = (-100.0, 200.0)

TEMPLATE_NAMES: tuple[str, ...] = (
    "tpl_chi2_fixed_ia", "tpl_chi2_fixed_ii", "tpl_chi2_fixed_ibc", "tpl_chi2_fixed_pec",
    "tpl_chi2_free_ia", "tpl_chi2_free_ii", "tpl_chi2_free_ibc", "tpl_chi2_free_pec",
    "dlog_minCC_Ia_fixed", "dlog_Ibc_Ia_fixed", "dlog_II_Ia_fixed", "dlog_minCC_Ia_free", "dlog_Ibc_Ia_free",
    "best_stretch_Ia", "best_dt0_Ia", "tpl_ia_cosine_sim",
)


# --------------------------------------------------------------------------------------------
# Bank construction (simulations only)
# --------------------------------------------------------------------------------------------
def gp_curve(mjd, band, flux, fluxerr):
    """GP posterior mean on :data:`TPL_PHASES` around the GP global peak, ``[4, P]`` normalized to
    a band-max of 1, plus the observed coverage ``(dt_min, dt_max)``; ``None`` if not measurable."""
    mjd = np.asarray(mjd, np.float64)
    if len(mjd) < 8:
        return None
    band = np.asarray(band, np.int64)
    flux = np.asarray(flux, np.float64)
    err = np.asarray(fluxerr, np.float64)
    snr = flux / err
    if not (snr > 3).any():
        return None
    ipk = int(np.argmax(np.where(snr > 3, flux, -np.inf)))
    tp = mjd[ipk]
    s = max(float(flux[ipk]), 1e-2)
    win = (mjd >= tp + GP_WINDOW[0]) & (mjd <= tp + GP_WINDOW[1])
    st = gp_fit(mjd[win] - tp, LAMBDA_EFF[band[win]], flux[win] / s, err[win] / s)
    if st is None:
        return None
    cg = np.arange(-100.0, 151.0, 1.0)
    tot = sum(gp_predict(st, cg, np.full(len(cg), LAMBDA_EFF[b])) for b in range(4))
    t0 = float(cg[int(np.argmax(tot))])
    C = np.stack([gp_predict(st, TPL_PHASES + t0, np.full(len(TPL_PHASES), LAMBDA_EFF[b])) for b in range(4)])
    pk = C.max()
    if not np.isfinite(pk) or pk <= 0.2:
        return None
    dt = mjd - tp - t0
    return np.clip(C / pk, -0.2, 1.5).astype(np.float32), (float(dt.min()), float(dt.max()))


def _curve_worker(items):
    out = []
    for it in items:
        with np.errstate(all="ignore"):
            out.append(gp_curve(*it))
    return out


def build_template_bank(sim_lcs, sim_y4: np.ndarray, sim_ids: np.ndarray, max_snr: np.ndarray,
                        n_jobs: int | None = None, max_per_class: int = 1500, seed: int = 0) -> dict:
    """Deterministic 20-template bank from simulations (no real light curve is ever passed)."""
    from sklearn.cluster import KMeans

    sim_y4 = np.asarray(sim_y4)
    rng = np.random.default_rng(seed)
    cand = []
    for c in range(4):
        idx = np.flatnonzero((sim_y4 == c) & (np.asarray(max_snr) > 15))
        if len(idx) > max_per_class:
            idx = np.sort(rng.choice(idx, max_per_class, replace=False))
        cand.append(idx)
    allidx = np.concatenate(cand)
    items = [(sim_lcs[i].mjd, sim_lcs[i].band, sim_lcs[i].flux, sim_lcs[i].fluxerr) for i in allidx]
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    chunks = [items[i:i + 64] for i in range(0, len(items), 64)]
    if n_jobs == 1:
        res = [_curve_worker(c) for c in chunks]
    else:
        with ProcessPoolExecutor(n_jobs, initializer=_limit_threads) as ex:
            res = list(ex.map(_curve_worker, chunks))
    curves = [r for c in res for r in c]
    templates, tcls, tn, used = [], [], [], []
    for c in range(4):
        sel = [(i, cv) for i, cv in zip(allidx, curves) if sim_y4[i] == c and cv is not None
               and cv[1][0] <= -5 and cv[1][1] >= 45]
        Xc = np.stack([cv[0].ravel() for _, cv in sel])
        km = KMeans(N_PER_CLASS, random_state=0, n_init=10).fit(Xc)
        for j in range(N_PER_CLASS):
            T = Xc[km.labels_ == j].mean(0).reshape(4, -1)
            T = T / T.max()
            templates.append(T.astype(np.float32))
            tcls.append(c)
            tn.append(int((km.labels_ == j).sum()))
        used.extend(int(sim_ids[i]) for i, _ in sel)
    bank = {"templates": np.stack(templates), "classes": np.asarray(tcls, np.int64), "n_members": np.asarray(tn),
            "phases": TPL_PHASES.astype(np.float32), "sim_ids_used": np.asarray(sorted(used), np.int64),
            "version": TEMPLATE_VERSION}
    bank["sha256"] = hashlib.sha256(bank["templates"].tobytes()).hexdigest()
    return bank


def save_bank(bank: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in bank.items()})


def load_bank(path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: (str(z[k]) if z[k].dtype.kind == "U" else z[k]) for k in z.files}


def bank_meta(bank: dict) -> dict:
    return {"version": str(bank["version"]), "sha256": str(bank["sha256"]), "n_templates": int(len(bank["classes"])),
            "per_class": {CLASS_NAMES[c]: int((bank["classes"] == c).sum()) for c in range(4)},
            "n_members": [int(x) for x in bank["n_members"]], "n_sims_used": int(len(bank["sim_ids_used"])),
            "dt0_grid": [float(DT0_GRID[0]), float(DT0_GRID[-1]), float(DT0_GRID[1] - DT0_GRID[0])],
            "stretch_grid": [float(STRETCH_GRID[0]), float(STRETCH_GRID[-1]), int(len(STRETCH_GRID))],
            "sys_floor": SYS_FLOOR, "abs_floor": ABS_FLOOR, "fit_version": TEMPLATE_VERSION}


# --------------------------------------------------------------------------------------------
# Per-object fit
# --------------------------------------------------------------------------------------------
def template_features(mjd, band, flux, fluxerr, templates: np.ndarray, classes: np.ndarray) -> np.ndarray:
    F = dict.fromkeys(TEMPLATE_NAMES, np.nan)
    mjd = np.asarray(mjd, np.float64)
    band = np.asarray(band, np.int64)
    flux = np.asarray(flux, np.float64)
    err = np.asarray(fluxerr, np.float64)
    if len(mjd) < 4 or not np.isfinite(flux).any():
        return np.array([F[k] for k in TEMPLATE_NAMES], np.float32)
    snr = flux / err
    ipk = int(np.argmax(np.where(snr > 3, flux, -np.inf))) if (snr > 3).any() else int(np.argmax(snr))
    tp = mjd[ipk]
    s = max(float(flux[ipk]), 3.0 * float(np.median(err)), 1e-2)
    m = (mjd - tp >= FIT_WINDOW[0]) & (mjd - tp <= FIT_WINDOW[1])
    t, b, f, e = mjd[m] - tp, band[m], flux[m] / s, err[m] / s
    e = np.sqrt(e ** 2 + (SYS_FLOOR * np.clip(f, 0, None)) ** 2 + ABS_FLOOR ** 2)
    w = 1.0 / e ** 2
    n = len(t)
    if n < 4:
        return np.array([F[k] for k in TEMPLATE_NAMES], np.float32)
    D, S = np.meshgrid(DT0_GRID, STRETCH_GRID, indexing="ij")
    D, S = D.ravel(), S.ravel()
    PH = (t[None, :] - D[:, None]) / S[:, None]                      # [G, n]
    bands_present = [k for k in range(4) if (b == k).any()]
    best = {("fixed", c): (np.inf, None) for c in range(4)} | {("free", c): (np.inf, None) for c in range(4)}
    wf2 = float(np.sum(w * f * f))
    for j, T in enumerate(templates):
        c = int(classes[j])
        M = np.zeros_like(PH)
        for k in bands_present:
            mk = b == k
            M[:, mk] = np.interp(PH[:, mk], TPL_PHASES, T[k], left=0.0, right=0.0)
        # fixed colour: one A >= 0
        num = M @ (w * f)
        den = (M * M) @ w
        A = np.clip(num / np.maximum(den, 1e-12), 0, None)
        chi = wf2 - 2 * A * num + A * A * den
        g = int(np.argmin(chi))
        nu = max(n - 3, 1)
        if chi[g] / nu < best[("fixed", c)][0]:
            best[("fixed", c)] = (chi[g] / nu, (g, j, A[g]))
        # free per-band amplitudes
        chi_f = np.full(len(D), wf2)
        for k in bands_present:
            mk = b == k
            Mk, wk, fk = M[:, mk], w[mk], f[mk]
            nk = Mk @ (wk * fk)
            dk = (Mk * Mk) @ wk
            Ak = np.clip(nk / np.maximum(dk, 1e-12), 0, None)
            chi_f += -2 * Ak * nk + Ak * Ak * dk
        g2 = int(np.argmin(chi_f))
        nu2 = max(n - 2 - len(bands_present), 1)
        if chi_f[g2] / nu2 < best[("free", c)][0]:
            best[("free", c)] = (chi_f[g2] / nu2, (g2, j, None))
    tags = ("ia", "ii", "ibc", "pec")
    L = {}
    for mode in ("fixed", "free"):
        for c in range(4):
            L[(mode, c)] = float(np.log1p(max(best[(mode, c)][0], 0.0)))
            F[f"tpl_chi2_{mode}_{tags[c]}"] = L[(mode, c)]
    F["dlog_minCC_Ia_fixed"] = min(L[("fixed", 1)], L[("fixed", 2)]) - L[("fixed", 0)]
    F["dlog_Ibc_Ia_fixed"] = L[("fixed", 2)] - L[("fixed", 0)]
    F["dlog_II_Ia_fixed"] = L[("fixed", 1)] - L[("fixed", 0)]
    F["dlog_minCC_Ia_free"] = min(L[("free", 1)], L[("free", 2)]) - L[("free", 0)]
    F["dlog_Ibc_Ia_free"] = L[("free", 2)] - L[("free", 0)]
    info = best[("fixed", 0)][1]
    if info is not None:
        g, j, A = info
        F["best_stretch_Ia"], F["best_dt0_Ia"] = float(S[g]), float(D[g])
        T = templates[j]
        mvec = np.zeros(n)
        for k in bands_present:
            mk = b == k
            mvec[mk] = np.interp(PH[g, mk], TPL_PHASES, T[k], left=0.0, right=0.0)
        mvec *= A
        den = np.sqrt(np.sum(w * f * f) * np.sum(w * mvec * mvec))
        F["tpl_ia_cosine_sim"] = float(np.sum(w * f * mvec) / den) if den > 0 else 0.0
    return np.array([F[k] for k in TEMPLATE_NAMES], np.float32)


_BANK = {}


def _tpl_init(templates, classes):
    _limit_threads()
    _BANK["t"], _BANK["c"] = templates, classes


def _tpl_worker(items):
    out = []
    for it in items:
        with np.errstate(all="ignore"):
            out.append(template_features(*it, _BANK["t"], _BANK["c"]))
    return out


def template_matrix(lcs, bank: dict, n_jobs: int | None = None, chunk: int = 32) -> np.ndarray:
    items = [(lc.mjd, lc.band, lc.flux, lc.fluxerr) for lc in lcs]
    if not items:
        return np.zeros((0, len(TEMPLATE_NAMES)), np.float32)
    n_jobs = n_jobs or max(1, (os.cpu_count() or 2) - 2)
    if n_jobs == 1 or len(items) <= chunk:
        _tpl_init(bank["templates"], bank["classes"])
        return np.stack(_tpl_worker(items))
    chunks = [items[i:i + chunk] for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(n_jobs, initializer=_tpl_init, initargs=(bank["templates"], bank["classes"])) as ex:
        res = list(ex.map(_tpl_worker, chunks))
    return np.stack([r for c in res for r in c]).astype(np.float32)


def cached_templates(lcs, ids, bank: dict, cache_path, id_col: str = "snid", n_jobs: int | None = None,
                     verbose: bool = True) -> pd.DataFrame:
    """Per-ID parquet cache tagged with the bank SHA-256 (a new bank invalidates the cache)."""
    cache_path = Path(cache_path)
    ids = np.asarray(ids, np.int64)
    tag = f"{TEMPLATE_VERSION}:{bank['sha256'][:16]}"
    have = pd.DataFrame()
    if cache_path.exists():
        have = pd.read_parquet(cache_path)
        if have["feature_version"].astype(str).ne(tag).any() or list(have.columns[2:]) != list(TEMPLATE_NAMES):
            have = pd.DataFrame()
    done = set(have[id_col].tolist()) if len(have) else set()
    todo = [i for i, x in enumerate(ids) if int(x) not in done]
    if todo:
        if verbose:
            print(f"[templates] fitting {len(todo)} light curves ({cache_path.name})", flush=True)
        X = template_matrix([lcs[i] for i in todo], bank, n_jobs)
        new = pd.DataFrame(X, columns=list(TEMPLATE_NAMES))
        new.insert(0, "feature_version", tag)
        new.insert(0, id_col, ids[todo])
        have = pd.concat([have, new], ignore_index=True) if len(have) else new
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        have.to_parquet(cache_path, index=False)
    return have.set_index(id_col).loc[ids].reset_index()
