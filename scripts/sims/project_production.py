#!/usr/bin/env python3
"""Measure pilot throughput (bytes/LC, CPU/LC, written/generated per product x model) and project full production.

Reads the pilot manifest written by run_snana_jobs.py (+ SPECLIKE_ACCEPT.csv files), writes
  sims/snana/decam_v1/production_config.json   (measured efficiencies fed to make_decam_v1_plans.py)
  DATA/snana/reports/pilot_projection.json     (per-class throughput, projected disk / CPU / wall-clock)
and scales the train/val size down if the projected raw footprint exceeds the raw budget
(total 45 GB minus >= 12 GB reserved for processed arrays; coordinator: keep raw FITS <= ~30 GB).

Usage: python scripts/sims/project_production.py [--manifest M.json] [--cores 112] [--raw-budget-gb 30]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("SNANA_DATA", "/hildafs/projects/phy220048p/xhall/sn-classifier/snana"))
sys_path = str(Path(__file__).resolve().parent)
import sys  # noqa: E402
sys.path.insert(0, sys_path)
import make_decam_v1_plans as mk  # noqa: E402


def key_of(gv):
    m = re.match(r"DV1PILOTB?_(TRAIN|VAL|DATALIKE|SPECLIKE)_([A-Z0-9]+?)(_W2|_P\d{3})?(_R\d+)?(_T\d+)?-\d{4}$", gv)
    return (m.group(1), m.group(2), bool(m.group(3))) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DATA / "SIMOUT/manifests/plan_pilot.json"))
    ap.add_argument("--cores", type=int, default=112, help="concurrent cores assumed for wall-clock (e.g. 4 RM nodes)")
    ap.add_argument("--raw-budget-gb", type=float, default=30.0)
    ap.add_argument("--cpu-speedup", type=float, default=1.0, help="compute-node vs login-node CPU speed ratio")
    a = ap.parse_args(argv)
    m = json.loads(Path(a.manifest).read_text())
    agg = defaultdict(lambda: defaultdict(float))
    for j in m["jobs"]:
        if j.get("status") != "ok":
            continue
        k = key_of(j["genversion"])
        if not k:
            continue
        r = j.get("readme", {})
        A = agg[k]
        A["gen"] += r.get("NGENLC_TOT", 0)
        A["written"] += r.get("NGENLC_WRITE", 0)
        A["cpu_s"] += j["cpu_s"]
        A["bytes"] += j["out_bytes"]
        A["jobs"] += 1
        A["maxrss_mb"] = max(A["maxrss_mb"], j.get("maxrss_mb", 0))
        if k[0] == "SPECLIKE":
            acc = Path(j["out_dir"]) / f"{j['genversion']}.SPECLIKE_ACCEPT.csv"
            if acc.exists():
                with open(acc) as fh:
                    rows = list(csv.DictReader(fh))
                A["accept"] += sum(int(x["accept"]) for x in rows)
                A["sum_w"] += sum(float(x["weight"]) for x in rows)
                A["clipped"] += sum(int(x["clipped"]) for x in rows)
    per = {}
    for (prod, model, w2), A in sorted(agg.items()):
        w = max(A["written"], 1)
        per[f"{prod}/{model}/{'W2' if w2 else 'W1'}"] = {
            "jobs": int(A["jobs"]), "generated": int(A["gen"]), "written": int(A["written"]),
            "eff_written_per_gen": A["written"] / max(A["gen"], 1), "cpu_s_per_written": A["cpu_s"] / w,
            "cpu_s_per_gen": A["cpu_s"] / max(A["gen"], 1), "bytes_per_written": A["bytes"] / w,
            "cpu_s": A["cpu_s"], "bytes": A["bytes"], "maxrss_mb": A["maxrss_mb"],
            **({"accepted": int(A["accept"]), "sum_weight": A["sum_w"], "clip_frac": A["clipped"] / w}
               if prod == "SPECLIKE" else {})}

    prev_cfg = json.loads((REPO / "sims/snana/decam_v1/production_config.json").read_text()) \
        if (REPO / "sims/snana/decam_v1/production_config.json").exists() else mk.DEFAULT_CONFIG
    cfg = dict(mk.DEFAULT_CONFIG)
    for k in ("datalike_agn_written_per_real",):
        if k in prev_cfg:
            cfg[k] = prev_cfg[k]
    # measured train efficiencies (W1+W2 pooled, TRAIN+VAL pooled)
    eff = {}
    for model in mk.MODELS:
        g = sum(per[k]["generated"] for k in per if k.split("/")[0] in ("TRAIN", "VAL") and k.split("/")[1] == model)
        wr = sum(per[k]["written"] for k in per if k.split("/")[0] in ("TRAIN", "VAL") and k.split("/")[1] == model)
        if g:
            eff[model] = wr / g
    cfg["train_eff"] = {**cfg["train_eff"], **eff}
    # AGN data-like efficiency
    g = sum(per[k]["generated"] for k in per if k.startswith("DATALIKE/AGN"))
    wr = sum(per[k]["written"] for k in per if k.startswith("DATALIKE/AGN"))
    if g:
        cfg["agn_eff_datalike"] = wr / g
    # spec-like accepted per season (pilot: speclike seasons = target*pilot_fraction/accepted_per_season_guess)
    pilot_seasons = mk.DEFAULT_CONFIG["speclike_target_accepted"] * mk.DEFAULT_CONFIG["pilot_fraction"] \
        / prev_cfg.get("speclike_accepted_per_season", mk.DEFAULT_CONFIG["speclike_accepted_per_season"])
    acc = sum(per[k].get("accepted", 0) for k in per if k.startswith("SPECLIKE"))
    if acc:
        cfg["speclike_accepted_per_season"] = acc / pilot_seasons

    # projection per product with the measured per-written costs
    def cost(prefix, model, written, w2share=mk.W2_FRAC):
        c = b = 0.0
        for w2, sh in (("W1", 1 - w2share), ("W2", w2share)):
            k = f"{prefix}/{model}/{w2}"
            alt = f"{prefix}/{model}/W1"
            src = per.get(k) or per.get(alt)
            if src is None:
                return None
            c += written * sh * src["cpu_s_per_written"]
            b += written * sh * src["bytes_per_written"]
        return c, b

    def project(train_scale):
        out = {"train_scale": train_scale, "products": {}}
        tot_c = tot_b = tot_w = 0.0
        for prod, total in (("TRAIN", cfg["train_written_total"] * train_scale), ("VAL", cfg["val_written_total"] * train_scale)):
            pc = pb = pw = 0.0
            for model, frac in cfg["class_fractions"].items():
                r = cost("TRAIN" if prod == "TRAIN" else "VAL", model, total * frac) or cost("TRAIN", model, total * frac)
                pc += r[0]; pb += r[1]; pw += total * frac
            out["products"][prod] = {"written": pw, "cpu_h": pc / 3600 / a.cpu_speedup, "gb": pb / 1e9}
            tot_c += pc; tot_b += pb; tot_w += pw
        # data-like: pilot realization fraction -> scale to nreal
        frac_pilot = mk.DEFAULT_CONFIG["pilot_fraction"] * mk.DEFAULT_CONFIG["datalike_nreal"]
        dc = sum(per[k]["cpu_s"] for k in per if k.startswith("DATALIKE/") and not k.startswith("DATALIKE/AGN"))
        db = sum(per[k]["bytes"] for k in per if k.startswith("DATALIKE/") and not k.startswith("DATALIKE/AGN"))
        dw = sum(per[k]["written"] for k in per if k.startswith("DATALIKE/") and not k.startswith("DATALIKE/AGN"))
        scale_d = cfg["datalike_nreal"] / frac_pilot
        agn_w = cfg["datalike_agn_written_per_real"] * cfg["datalike_nreal"]
        agn = per.get("DATALIKE/AGN/W1")
        ac, ab = (agn_w * agn["cpu_s_per_written"], agn_w * agn["bytes_per_written"]) if agn else (0, 0)
        out["products"]["DATALIKE"] = {"written": dw * scale_d + agn_w, "written_per_realization": dw * scale_d / cfg["datalike_nreal"] + cfg["datalike_agn_written_per_real"],
                                       "cpu_h": (dc * scale_d + ac) / 3600 / a.cpu_speedup, "gb": (db * scale_d + ab) / 1e9}
        sc = sum(per[k]["cpu_s"] for k in per if k.startswith("SPECLIKE/"))
        sb = sum(per[k]["bytes"] for k in per if k.startswith("SPECLIKE/"))
        sw = sum(per[k]["written"] for k in per if k.startswith("SPECLIKE/"))
        s_scale = (cfg["speclike_target_accepted"] / acc) if acc else 1 / mk.DEFAULT_CONFIG["pilot_fraction"]
        out["products"]["SPECLIKE"] = {"written": sw * s_scale, "accepted": cfg["speclike_target_accepted"],
                                       "cpu_h": sc * s_scale / 3600 / a.cpu_speedup, "gb": sb * s_scale / 1e9}
        for p in ("DATALIKE", "SPECLIKE"):
            tot_c += out["products"][p]["cpu_h"] * 3600 * a.cpu_speedup
            tot_b += out["products"][p]["gb"] * 1e9
            tot_w += out["products"][p]["written"]
        out["total"] = {"written": tot_w, "cpu_h": tot_c / 3600 / a.cpu_speedup, "raw_gb": tot_b / 1e9,
                        "wall_h_at_cores": tot_c / 3600 / a.cpu_speedup / a.cores, "cores": a.cores}
        return out

    proj = project(1.0)
    scale = 1.0
    if proj["total"]["raw_gb"] > a.raw_budget_gb:
        fixed = sum(proj["products"][p]["gb"] for p in ("DATALIKE", "SPECLIKE"))
        tv = proj["products"]["TRAIN"]["gb"] + proj["products"]["VAL"]["gb"]
        scale = max(0.05, (a.raw_budget_gb * 0.97 - fixed) / tv)
        proj = project(scale)
    cfg["train_scale"] = scale
    (REPO / "sims/snana/decam_v1/production_config.json").write_text(json.dumps(cfg, indent=1))
    res = {"pilot_manifest": a.manifest, "per_class": per, "projection": proj, "raw_budget_gb": a.raw_budget_gb,
           "measured_config": {k: cfg[k] for k in ("train_eff", "agn_eff_datalike", "speclike_accepted_per_season", "train_scale")}}
    outp = DATA / "reports/pilot_projection.json"
    outp.write_text(json.dumps(res, indent=1))
    for k, v in per.items():
        print(f"{k:24s} gen={v['generated']:8d} wr={v['written']:7d} eff={v['eff_written_per_gen']:.3f} "
              f"cpu/LC={v['cpu_s_per_written']:.3f}s B/LC={v['bytes_per_written']:.0f} rss={v['maxrss_mb']:.0f}MB"
              + (f" acc={v.get('accepted')} clip={v.get('clip_frac', 0):.3f}" if 'accepted' in v else ""))
    print(json.dumps(proj, indent=1))


if __name__ == "__main__":
    main()
