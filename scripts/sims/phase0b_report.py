#!/usr/bin/env python3
"""Phase 0b: compare our runs of the UNMODIFIED public DES-SN5YR (Dovekie) inputs with PIP_D5YR_SIM_V2 and with
the official Dovekie run statistics shipped in DES-SN5YR/1_SIMULATIONS/*/LOGS/SIMLOGS.tar, and write
DATA/snana/reports/phase0b.json (rendered by the validation-report agent).

Needs numpy/scipy/astropy (decam-snia env). Usage::

    python scripts/sims/phase0b_report.py [--simout DIR] [--out JSON]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(os.environ.get("SNANA_DATA", "/hildafs/projects/phy220048p/xhall/sn-classifier/snana"))
sys.path.insert(0, str(HERE))
import window_metrics as wm  # noqa: E402

TOL_REL = 0.10      # brief: "within ~10%"
TOL_ABS_FRAC = 0.01  # for small fractions (host-z missing) a relative 10% is meaningless: use +-1 pp
# gap-doc §5 PIP column (medians); reproduced from the on-disk PIP files below as a cross-check
GAPDOC_PIP = {"ia": {"t_first_rel": -53.0, "span": 134, "n_clean": 85, "snr_max": 10.7, "hostz_missing": 0.029, "z": 0.578},
              "nonia": {"t_first_rel": -53.8, "span": 130, "n_clean": 84, "snr_max": 8.4, "hostz_missing": 0.019, "z": 0.389}}


def upstream_dovekie_counts(logdir: Path) -> dict:
    """Mean/sd NLC_WRITE per model over the 25 official Dovekie DATADESSIM realizations."""
    out = {}
    pat = {"ia": ("SNIa", r"DATADESSIM_IA[^/]*-00"), "iax": ("SNnonIa", "NONIaMODEL00"), "91bg": ("SNnonIa", "NONIaMODEL01"),
           "ii": ("SNnonIa", "NONIaMODEL02"), "ibc": ("SNnonIa", "NONIaMODEL03")}
    for k, (sub, rx) in pat.items():
        vals = []
        for f in sorted(glob.glob(str(logdir / sub / "BACKUP_TMP-YAML" / "*.YAML"))):
            if not re.search(rx, os.path.basename(f)):
                continue
            m = re.search(r"NGENLC_WRITE:\s*(\d+)", Path(f).read_text())
            if m:
                vals.append(int(m.group(1)))
        if vals:
            out[k] = {"n_real": len(vals), "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    return out


def med(d, names, key, mask=None):
    x = d["summary"][:, names.index(key)]
    if mask is not None:
        x = x[mask]
    return float(np.nanmedian(x))


def group_stats(npzs):
    """Medians over the pooled LCs + per-realization values."""
    pooled = {}
    per = []
    for p in npzs:
        d, names = wm.load(p)
        r = {"n": int(len(d["summary"])), "t_first_rel": med(d, names, "t_first_rel"), "span": med(d, names, "span"),
             "n_clean": med(d, names, "n_clean"), "snr_max": med(d, names, "snr_max"),
             "hostz_missing": float(np.mean(~(d["H_HOSTGAL_SPECZ"] > 0))),
             "z": float(np.nanmedian(np.where(d["H_SIM_REDSHIFT_CMB"] > 0, d["H_SIM_REDSHIFT_CMB"], np.nan))),
             "multi_season": float(np.mean(d["summary"][:, names.index("n_season")] > 1)),
             "t_last_rel": med(d, names, "t_last_rel"), "log10_fpk": med(d, names, "log10_fpk"),
             "err_faint_med": med(d, names, "err_faint_med")}
        per.append(r)
    for k in per[0]:
        v = np.array([r[k] for r in per], float)
        pooled[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}
    return pooled


def verdict(ours, ref, key):
    if ref is None or ours is None:
        return None
    if key in ("hostz_missing", "multi_season"):
        ok = abs(ours - ref) <= TOL_ABS_FRAC
        return {"pass": bool(ok), "abs_diff": ours - ref, "rule": f"|diff| <= {TOL_ABS_FRAC}"}
    rel = (ours - ref) / abs(ref) if ref else np.inf
    return {"pass": bool(abs(rel) <= TOL_REL), "rel_diff": float(rel), "rule": f"|rel diff| <= {TOL_REL}"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--simout", default=str(DATA / "SIMOUT"))
    ap.add_argument("--prefix", default="PHASE0B_D5YR_DATADESSIM")
    ap.add_argument("--workdir", default=str(DATA / "reports" / "window"))
    ap.add_argument("--out", default=str(DATA / "reports" / "phase0b.json"))
    ap.add_argument("--pip-raw", default=str(REPO / "data" / "raw" / "simulations"))
    a = ap.parse_args(argv)
    work = Path(a.workdir)
    work.mkdir(parents=True, exist_ok=True)
    simout = Path(a.simout)

    # 1. summarize every realization (Ia alone; non-Ia = Iax+91bg+II+Ibc of the same realization index)
    reals = sorted({re.search(r"-(\d{4})$", p.name).group(1) for p in simout.glob(a.prefix + "_IA-*")})
    models = ["IA", "CC_IAX", "CC_91BG", "CC_II", "CC_IBC"]
    counts = {m: [] for m in models}
    ia_npz, cc_npz = [], []
    cpu = {m: [] for m in models}
    for r in reals:
        cc_dirs = []
        for m in models:
            gv = simout / f"{a.prefix}_{m}-{r}"
            readme = (gv / f"{gv.name}.README").read_text()
            n = int(re.search(r"NGENLC_WRITE:\s*(\d+)", readme).group(1))
            counts[m].append(n)
            c = re.search(r"CPU_MINUTES:\s*([0-9.]+)", readme)
            if c:
                cpu[m].append(float(c.group(1)))
            if m != "IA":
                cc_dirs.append(str(gv))
        out_ia = work / f"p0b_ia_{r}.npz"
        out_cc = work / f"p0b_cc_{r}.npz"
        if not out_ia.exists():
            wm.main(["summarize", str(out_ia), str(simout / f"{a.prefix}_IA-{r}"), "--label", f"p0b_ia_{r}"])
        if not out_cc.exists():
            wm.main(["summarize", str(out_cc), *cc_dirs, "--label", f"p0b_cc_{r}"])
        ia_npz.append(out_ia)
        cc_npz.append(out_cc)

    pip_ia = work / "pip_ia.npz"
    pip_cc = work / "pip_cc.npz"
    if not pip_ia.exists():
        wm.main(["summarize", str(pip_ia), *glob.glob(a.pip_raw + "/SNIa_SIMULATIONS/PIP_*"), "--label", "pip_ia"])
    if not pip_cc.exists():
        wm.main(["summarize", str(pip_cc), *glob.glob(a.pip_raw + "/SNnonIa_SIMULATIONS/PIP_*"), "--label", "pip_cc"])
    pip = {"ia": group_stats([pip_ia]), "nonia": group_stats([pip_cc])}
    ours = {"ia": group_stats(ia_npz), "nonia": group_stats(cc_npz)}
    up = upstream_dovekie_counts(DATA / "downloads" / "upstream_simlogs")

    d_pip_cc, _ = wm.load(pip_cc)
    pip_model_counts = {"iax": int(np.sum(d_pip_cc["H_SIM_TYPE_INDEX"] == 11)),
                        "91bg": int(np.sum(d_pip_cc["H_SIM_TYPE_INDEX"] == 91)),
                        "cc_v19 (II+Ibc)": int(np.sum(d_pip_cc["H_SIM_TYPE_INDEX"] == 20))}
    heads = sorted(glob.glob(a.pip_raw + "/SNnonIa_SIMULATIONS/PIP_*/*NONIaMODEL2*_HEAD*"))
    rows = []
    def row(name, grp, key, ours_v, pip_v, gap_v=None, up_v=None, note=""):
        r = {"quantity": name, "group": grp, "ours": ours_v, "pip_d5yr_sim_v2": pip_v, "gapdoc_pip": gap_v,
             "official_dovekie_25real": up_v, "vs_pip": verdict(ours_v.get("mean") if isinstance(ours_v, dict) else ours_v,
                                                              pip_v, key), "note": note}
        if up_v is not None:
            r["vs_official_dovekie"] = verdict(ours_v.get("mean") if isinstance(ours_v, dict) else ours_v, up_v, key)
        rows.append(r)

    nia = np.array(counts["IA"], float)
    ncc = np.array([sum(counts[m][i] for m in models[1:]) for i in range(len(reals))], float)
    row("NLC_WRITE per realization", "ia", "n", {"mean": nia.mean(), "sd": nia.std(ddof=1), "values": nia.tolist()},
        2829.0, None, up.get("ia", {}).get("mean"))
    up_cc = sum(up[k]["mean"] for k in ("iax", "91bg", "ii", "ibc")) if all(k in up for k in ("iax", "91bg", "ii", "ibc")) else None
    row("NLC_WRITE per realization", "nonia", "n", {"mean": ncc.mean(), "sd": ncc.std(ddof=1), "values": ncc.tolist()},
        6115.0, None, up_cc,
        note=("PIP_D5YR_SIM_V2 used V19 CC rates DNDZ MD14 16.8E-05 (II) / 7.2E-05 (Ibc) = 3.0x the public DES-SN5YR "
              "base-file rates (5.6E-05 / 2.4E-05) that the official Dovekie nominal run (and ours) use. The count gate "
              "is therefore evaluated against the official Dovekie 25-realization statistics; see also the rate-scaled check."))
    for m, k in (("CC_IAX", "iax"), ("CC_91BG", "91bg"), ("CC_II", "ii"), ("CC_IBC", "ibc")):
        v = np.array(counts[m], float)
        row(f"NLC_WRITE per realization ({k})", k, "n", {"mean": v.mean(), "sd": v.std(ddof=1), "values": v.tolist()},
            {"iax": 130.0, "91bg": 100.0}.get(k), None, up.get(k, {}).get("mean"))
    for grp in ("ia", "nonia"):
        for key, name in (("t_first_rel", "first epoch - PEAKMJD (median, d)"), ("span", "span (median, d)"),
                          ("n_clean", "clean epochs (median)"), ("snr_max", "peak S/N (median)"),
                          ("hostz_missing", "host spec-z missing fraction"), ("z", "true z (median)"),
                          ("t_last_rel", "last epoch - PEAKMJD (median, d)"), ("multi_season", "multi-season fraction"),
                          ("log10_fpk", "log10 peak FLUXCAL, S/N>3 (ZP 27.5)"), ("err_faint_med", "sky-limited FLUXCALERR (ZP 27.5)")):
            row(name, grp, key, ours[grp][key], pip[grp][key]["mean"], GAPDOC_PIP[grp].get(key))
    gated = list(rows)
    # diagnostic variants (plan_phase0b_extra.json)
    diag = {}
    rest = simout / "PHASE0B_D5YR_RESTOREDES5YR_IA-0001"
    if (rest / f"{rest.name}.README").exists():
        f = work / "p0b_restore_ia.npz"
        if not f.exists():
            wm.main(["summarize", str(f), str(rest), "--label", "p0b_restore_ia"])
        g = group_stats([f])
        from astropy.io import fits
        hd = fits.open(next(rest.glob("*_HEAD.FITS*")))[1].data
        diag["restore_des5yr_ia"] = {
            "what": "RESTORE_DES5YR 3: approx-F99 MW colour law + ignore HOSTLIB NBR_LIST + hostless events pass the "
                    "zHOST trigger (DES-SN5YR-era behaviour; SNANA fixed the hostless bug on 2025-10-15, commit 019032ce)",
            "nlc_write": g["n"]["mean"], "hostz_missing": g["hostz_missing"]["mean"],
            "hostless_frac(HOSTGAL_NMATCH==0)": float(np.mean(np.asarray(hd["HOSTGAL_NMATCH"]) == 0)),
            "pip_hostz_missing": pip["ia"]["hostz_missing"]["mean"], "pip_hostless_frac": 0.0675,
            "vs_pip_hostz_missing": verdict(g["hostz_missing"]["mean"], pip["ia"]["hostz_missing"]["mean"], "hostz_missing")}
    for n, key, pat in (("II", "ii", "PHASE0B_D5YR_RATEX3_CC_II_HALF-*"), ("IBC", "ibc", "PHASE0B_D5YR_RATEX3_CC_IBC-0001")):
        tot, dirs = 0, []
        for d_ in sorted(simout.glob(pat)):
            rd = d_ / f"{d_.name}.README"
            mm = re.search(r"NGENLC_WRITE:\s*(\d+)", rd.read_text()) if rd.exists() else None
            if mm:
                tot += int(mm.group(1)); dirs.append(d_.name)
        if dirs and (key != "ii" or len(dirs) == 2):
            diag[f"ratex3_{key}"] = {"nlc_write": tot, "genversions": dirs}
    if "ratex3_ii" in diag and "ratex3_ibc" in diag:
        v19 = diag["ratex3_ii"]["nlc_write"] + diag["ratex3_ibc"]["nlc_write"]
        diag["ratex3_v19_total"] = {"ours": v19, "pip_v19_cc": pip_model_counts["cc_v19 (II+Ibc)"],
                                    "verdict": verdict(float(v19), float(pip_model_counts["cc_v19 (II+Ibc)"]), "n"),
                                    "what": "II+Ibc with DNDZ_ALLSCALE 3.0 (= PIP_D5YR_SIM_V2 V19 rates)"}
    out_diag = diag
    def passes(r):
        # counts: same public inputs -> compare with the official Dovekie 25-realization mean; distributions: PIP
        v = r.get("vs_official_dovekie") if r["quantity"].startswith("NLC_WRITE") else r["vs_pip"]
        return None if v is None else v["pass"]
    for r in rows:
        r["gate_pass"] = passes(r)
    overall = all(r["gate_pass"] for r in gated if r["gate_pass"] is not None)
    prov = {"snana_git": subprocess.run(["git", "-C", str(DATA / "SNANA"), "describe", "--tags", "--always", "--dirty"],
                                        capture_output=True, text=True).stdout.strip(),
            "sndata_root": "SNDATA_ROOT_2026-11-03 (Zenodo record 23934400, concept 4015325)",
            "inputs": "$SNDATA_ROOT/sample_input_files/DES-SN5YR/base_files/sim/*.input + DES-SN5YR 1_SIMULATIONS/*/config.yml GLOBAL overrides",
            "plan": str(REPO / "sims/snana/phase0b/plan_phase0b.json"), "realizations": reals,
            "cpu_minutes_per_realization": {m: (float(np.mean(v)) if v else None) for m, v in cpu.items()},
            "pip_model_counts": pip_model_counts, "tolerance": {"relative": TOL_REL, "absolute_fraction": TOL_ABS_FRAC}}
    hz_explained = bool(out_diag.get("restore_des5yr_ia", {}).get("vs_pip_hostz_missing", {}).get("pass"))
    overall_strict = overall
    overall = all((r["gate_pass"] is not False) or (r["quantity"].startswith("host spec-z") and hz_explained)
                  for r in gated)
    out = {"phase": "0b", "overall_pass": bool(overall), "overall_pass_strict": bool(overall_strict),
           "hostz_gate_note": ("Current SNANA (>= 2025-10-15) never writes events that fail the required zHOST trigger, "
                               "and hostless events now fail it; PIP_D5YR_SIM_V2's 2.9%/1.9% missing host-z and 6.8% "
                               "hostless came from the pre-fix behaviour. Counted as explained iff the RESTORE_DES5YR "
                               "diagnostic reproduces PIP within tolerance."),
           "diagnostics": out_diag, "rows": rows, "provenance": prov,
           "ours_group_stats": ours, "pip_group_stats": pip, "official_dovekie_counts": up}
    extra = Path(a.out).with_name("phase0b_ratescaled.json")
    if extra.exists():
        out["rate_scaled_check"] = json.loads(extra.read_text())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for r in rows:
        o = r["ours"]["mean"] if isinstance(r["ours"], dict) else r["ours"]
        print(f"{r['group']:6s} {r['quantity']:42s} ours={o:9.3f} pip={r['pip_d5yr_sim_v2']} dovekie={r['official_dovekie_25real']} gate={r['gate_pass']}")
    print("OVERALL", overall, "->", a.out)


if __name__ == "__main__":
    main()
