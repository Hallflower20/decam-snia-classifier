#!/usr/bin/env python3
"""Generate run_snana_jobs.py plans for the four DECam-ELAsTiCC v1 products (pilot or production).

Products (brief §5; every GENVERSION name encodes its split_sim, see sims/snana/decam_v1/label_map.json):
  train          DV1[PILOT]_TRAIN_<MODEL>[_W2]-NNNN     class-balanced, DNDZ FLAT (flat-ish z), SEARCHEFF_SPEC ZERO
  val            DV1[PILOT]_VAL_<MODEL>[_W2]-NNNN       same recipe, disjoint seeds
  test_datalike  DV1[PILOT]_DATALIKE_<MODEL>[_W2]-000r  rate-realistic DES footprint, realization r (NGEN_SEASON)
  test_speclike  DV1[PILOT]_SPECLIKE_<MODEL>[_W2]-NNNN  rate-realistic with a loose SNANA spec-efficiency ENVELOPE
                                                        (APPLY_SEARCHEFF_OPT 3); exact §4.6 efficiency applied
                                                        post hoc by scripts/sims/speclike_acceptance.py
Observing windows (class-independent, v1b): W1 = GENRANGE_TOBS -60 +300 carries 82% of every product/model; four
previous-season windows _P230/_P270/_P310/_P350 = [-A, 385-A] (fixed 385-d length, like the real DES SMP light curves
whose first epoch lies in the previous season: span 349-392 d, never reaching the next season) carry 4.5% each.
AGN: one MJD window per job, [t_ref + lo, t_ref + hi] with t_ref placed inside observing seasons.

Seeds: RANSEED = 10_000_000 * product_code + 100_000 * model_code + 1000 * window_code + job, globally unique; pilot adds
5_000_000 so pilot and production never share a seed.

Usage:
  python scripts/sims/make_decam_v1_plans.py --mode pilot      [--config sims/snana/decam_v1/production_config.json]
  python scripts/sims/make_decam_v1_plans.py --mode production [--config ...] [--train-scale 1.0]
Writes sims/snana/decam_v1/plans/plan_<mode>.json (+ a summary of NGEN per job).
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
V1 = REPO / "sims" / "snana" / "decam_v1"

MODELS = ["IA", "IAX", "91BG", "II", "IBC", "SLSN", "TDE", "AGN"]
MODEL_CODE = {m: i + 1 for i, m in enumerate(MODELS)}
PRODUCT_CODE = {"TRAIN": 1, "VAL": 2, "DATALIKE": 3, "SPECLIKE": 4}
INPUT = {m: f"../sim_decam_v1_{m.lower()}.input" for m in MODELS}   # relative to plans/
# (name, lo, hi, share, code)
WINDOWS = [("W1", -60, 300, 0.82, 0), ("P230", -230, 155, 0.045, 1), ("P270", -270, 115, 0.045, 2),
           ("P310", -310, 75, 0.045, 3), ("P350", -350, 35, 0.045, 4)]
W2_FRAC = sum(w[3] for w in WINDOWS[1:])   # total non-W1 share (used by project_production.py)
# DES observing seasons (SIMLIB LIBID 1); AGN reference epochs are placed inside them (an AGN 'fmax' is in-season)
SEASONS = [(56534.3, 56694.0), (56890.3, 57049.1), (57248.4, 57428.1), (57615.3, 57782.1), (57986.3, 58134.1)]

DEFAULT_CONFIG = {
    "train_written_total": 3_000_000,
    "val_written_total": 150_000,
    # class-balanced recipe (fractions of written LCs): 50% Ia; non-Ia: II ~ Ibc+pec ~ contaminants
    "class_fractions": {"IA": 0.50, "II": 0.1667, "IBC": 0.10, "IAX": 0.0333, "91BG": 0.0333,
                        "AGN": 0.0667, "SLSN": 0.05, "TDE": 0.05},
    "train_z": {"IA": "0.02 1.3", "IAX": "0.02 0.9", "91BG": "0.02 0.9", "II": "0.02 0.9", "IBC": "0.02 0.9",
                "SLSN": "0.05 2.0", "TDE": "0.02 1.5", "AGN": "0.05 2.0"},
    # written / generated for the train recipe (measured on the pilot; these defaults are first guesses)
    "train_eff": {"IA": 0.25, "IAX": 0.15, "91BG": 0.2, "II": 0.15, "IBC": 0.15, "SLSN": 0.4, "TDE": 0.3, "AGN": 0.35},
    "max_written_per_job": 25_000,
    "datalike_nreal": 5,
    "datalike_agn_written_per_real": 470,    # calibrated on the pilot so spec-like AGN/Ia = real spec 49/353 (AGN_SCAN>=2 proxy of 1,642 gave 3x too many)
    "agn_eff_datalike": 0.35,
    "datalike_agn_jobs_per_real": 12,
    "speclike_target_accepted": 200_000,
    "speclike_accepted_per_season": 400.0,    # measured on the pilot
    "speclike_z": {"IA": "0.05 1.0", "IAX": "0.05 0.6", "91BG": "0.05 0.6", "II": "0.05 0.6", "IBC": "0.05 0.6",
                   "SLSN": "0.05 2.0", "TDE": "0.02 1.0", "AGN": "0.05 2.0"},
    "speclike_seasons_per_job": 10.0,
    "envelope_file": "../decam_v1/spec_eff/SEARCHEFF_SPEC_DECAM_V1_ENVELOPE_i.DAT",
    "pilot_fraction": 0.01,
}


def seed(product, model, wcode, job, pilot):
    return (5_000_000 if pilot else 0) + 10_000_000 * PRODUCT_CODE[product] + 100_000 * MODEL_CODE[model] \
        + 1000 * int(wcode) + job


def agn_windows(n, win):
    """n AGN jobs for window `win`: reference epochs at evenly spaced quantiles of the in-season time."""
    _, lo, hi, _, _ = win
    tot = sum(b - a for a, b in SEASONS)
    out = []
    for k in range(n):
        q = tot * (k + 0.5) / n
        tref = SEASONS[-1][1]
        for a, b in SEASONS:
            if q <= b - a:
                tref = a + q
                break
            q -= b - a
        out.append((f"{tref + lo:.1f} {tref + hi:.1f}", f"0 {hi - lo}"))
    return out


def group(name, product, model, win, njobs, ngen, overrides, pilot, prefix, job_offset=0):
    wname, lo, hi, _, wcode = win
    gv = f"{prefix}_{product}_{model}{'' if wname == 'W1' else '_' + wname}"
    ov = dict(overrides)
    if model != "AGN" and wname != "W1":
        ov["GENRANGE_TOBS"] = f"{lo} {hi}"
    return {"name": name, "input": INPUT[model], "genversion": gv, "njobs": njobs,
            "ranseed_base": seed(product, model, wcode, 1 + job_offset, pilot), "ngen": ngen, "overrides": ov,
            "labels": {"product": product, "model": model, "window": wname}}


def split_jobs(total_gen, eff, max_written):
    nj = max(1, math.ceil(total_gen * eff / max_written))
    return nj, max(1, math.ceil(total_gen / nj))


def balanced_groups(product, written_total, cfg, pilot, prefix):
    gs = []
    for m, frac in cfg["class_fractions"].items():
        want = written_total * frac
        eff = cfg["train_eff"][m]
        for win in WINDOWS:
            share = win[3]
            gen = want * share / eff
            if m == "AGN":
                nwin = max(2, min(24, math.ceil(gen * eff / cfg["max_written_per_job"]) * 2))
                if pilot:
                    nwin = 6 if win[0] == "W1" else 1
                per = max(1, math.ceil(gen / nwin))
                for k, (mjd, tobs) in enumerate(agn_windows(nwin, win)):
                    ov = {"GENRANGE_MJD": mjd, "GENRANGE_TOBS": tobs, "GENRANGE_REDSHIFT": cfg["train_z"][m]}
                    g = group(f"{product.lower()}_{m.lower()}_{win[0].lower()}_t{k}", product, m, win, 1,
                              {"NGENTOT_LC": str(per), "NGEN_SEASON": "0"}, ov, pilot, prefix, job_offset=k)
                    g["genversion"] += f"_T{k:02d}"
                    gs.append(g)
                continue
            nj, per = split_jobs(gen, eff, cfg["max_written_per_job"])
            ov = {"DNDZ": "FLAT", "GENRANGE_REDSHIFT": cfg["train_z"][m]}
            gs.append(group(f"{product.lower()}_{m.lower()}_{win[0].lower()}", product, m, win, nj,
                            {"NGENTOT_LC": str(per), "NGEN_SEASON": "0"}, ov, pilot, prefix))
    return gs


def datalike_groups(cfg, pilot, prefix):
    gs = []
    nreal = 1 if pilot else cfg["datalike_nreal"]
    season = cfg["pilot_fraction"] * cfg["datalike_nreal"] if pilot else 1.0
    for r in range(1, nreal + 1):
        for m in MODELS:
            for win in WINDOWS:
                share = win[3]
                if pilot and win[0] != "W1" and m in ("SLSN", "TDE", "IAX", "91BG"):
                    continue  # < 1 generated event at the pilot season fraction (SNANA aborts on NGENTOT_LC=0)
                if m == "AGN":
                    nwin = cfg["datalike_agn_jobs_per_real"] if win[0] == "W1" else 1
                    if pilot:
                        nwin = 3 if win[0] == "W1" else 1
                    gen = cfg["datalike_agn_written_per_real"] * season * share / cfg["agn_eff_datalike"]
                    per = max(1, math.ceil(gen / nwin))
                    for k, (mjd, tobs) in enumerate(agn_windows(nwin, win)):
                        g = group(f"datalike_r{r}_agn_{win[0].lower()}_t{k}", "DATALIKE", m, win, 1,
                                  {"NGENTOT_LC": str(per), "NGEN_SEASON": "0"},
                                  {"GENRANGE_MJD": mjd, "GENRANGE_TOBS": tobs}, pilot, prefix,
                                  job_offset=100 * r + k)
                        g["genversion"] += f"_R{r}_T{k:02d}"
                        g["njobs"] = 1
                        g["realization"] = r
                        gs.append(g)
                    continue
                g = group(f"datalike_r{r}_{m.lower()}_{win[0].lower()}", "DATALIKE", m, win, 1,
                          {"NGENTOT_LC": "0", "NGEN_SEASON": f"{season * share:.5f}"}, {}, pilot, prefix,
                          job_offset=r - 1)
                g["realization"] = r
                g["genversion_suffix_is_realization"] = True
                gs.append(g)
    return gs


def speclike_groups(cfg, pilot, prefix):
    gs = []
    target = cfg["speclike_target_accepted"] * (cfg["pilot_fraction"] if pilot else 1.0)
    seasons = target / cfg["speclike_accepted_per_season"]
    per_job = cfg["speclike_seasons_per_job"]
    for m in MODELS:
        for win in WINDOWS:
            share = win[3]
            s = seasons * share
            base = {"APPLY_SEARCHEFF_OPT": "3", "SEARCHEFF_SPEC_FILE": cfg["envelope_file"],
                    "GENRANGE_REDSHIFT": cfg["speclike_z"][m]}
            if m == "AGN":
                nmin = 4 if win[0] == "W1" else 1
                nwin = nmin if pilot else max(nmin, math.ceil(s / per_job))
                gen = cfg["datalike_agn_written_per_real"] * s / cfg["agn_eff_datalike"]
                per = max(1, math.ceil(gen / nwin))
                for k, (mjd, tobs) in enumerate(agn_windows(nwin, win)):
                    ov = dict(base, GENRANGE_MJD=mjd, GENRANGE_TOBS=tobs)
                    g = group(f"speclike_agn_{win[0].lower()}_t{k}", "SPECLIKE", m, win, 1,
                              {"NGENTOT_LC": str(per), "NGEN_SEASON": "0"}, ov, pilot, prefix, job_offset=k)
                    g["genversion"] += f"_T{k:02d}"
                    gs.append(g)
                continue
            nj = max(1, math.ceil(s / per_job))
            ov = dict(base)
            gs.append(group(f"speclike_{m.lower()}_{win[0].lower()}", "SPECLIKE", m, win, nj,
                            {"NGENTOT_LC": "0", "NGEN_SEASON": f"{s / nj:.5f}"}, ov, pilot, prefix))
    return gs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "production"], required=True)
    ap.add_argument("--config", default=str(V1 / "production_config.json"))
    ap.add_argument("--train-scale", type=float, default=None, help="override train/val size scale (disk budget)")
    ap.add_argument("--products", default="TRAIN,VAL,DATALIKE,SPECLIKE")
    ap.add_argument("--out", default=None)
    ap.add_argument("--prefix", default=None, help="GENVERSION prefix (default DV1PILOTB for pilot, DV1 for production)")
    ap.add_argument("--only-regex", default=None, help="keep only groups whose GENVERSION matches (e.g. a re-pilot)")
    a = ap.parse_args(argv)
    cfg = dict(DEFAULT_CONFIG)
    if Path(a.config).exists():
        cfg.update(json.loads(Path(a.config).read_text()))
    pilot = a.mode == "pilot"
    prefix = a.prefix or ("DV1PILOTB" if pilot else "DV1")
    scale = cfg["pilot_fraction"] if pilot else (a.train_scale if a.train_scale is not None else cfg.get("train_scale", 1.0))
    groups = []
    prods = a.products.split(",")
    if "TRAIN" in prods:
        groups += balanced_groups("TRAIN", cfg["train_written_total"] * scale, cfg, pilot, prefix)
    if "VAL" in prods:
        groups += balanced_groups("VAL", cfg["val_written_total"] * scale, cfg, pilot, prefix)
    if "DATALIKE" in prods:
        groups += datalike_groups(cfg, pilot, prefix)
    if "SPECLIKE" in prods:
        groups += speclike_groups(cfg, pilot, prefix)
    # data-like realizations: GENVERSION suffix must equal the realization number -> encode via ranseed/job index
    for g in groups:
        if g.get("genversion_suffix_is_realization"):
            r = g["realization"]
            g["genversion"] = g["genversion"] + f"_R{r}"
            g.pop("genversion_suffix_is_realization")
    if a.only_regex:
        groups = [g for g in groups if re.search(a.only_regex, g["genversion"])]
    seeds = set()
    for g in groups:
        for j in range(g["njobs"]):
            s = g["ranseed_base"] + j
            assert s not in seeds, (g["name"], s)
            seeds.add(s)
    plan = {"description": f"DECam-ELAsTiCC v1 {a.mode} (scale={scale}); generated by scripts/sims/make_decam_v1_plans.py",
            "config": cfg, "train_scale": scale, "groups": groups}
    out = Path(a.out) if a.out else V1 / "plans" / f"plan_{a.mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=1))
    njobs = sum(g["njobs"] for g in groups)
    print(f"wrote {out}: {len(groups)} groups, {njobs} jobs")


if __name__ == "__main__":
    main()
