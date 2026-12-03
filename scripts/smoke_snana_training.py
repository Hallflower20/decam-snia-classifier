#!/usr/bin/env python
"""Plumbing smoke test: run the UNCHANGED training entry points of scripts/train_zenodo_3265189.py for a few
optimizer steps on a processed SNANA sim directory through :class:`decam_snia.data.snana_loader.SnanaZData`.

Not training: tiny row subset, one short epoch, results discarded (``timing=True`` paths write nothing).

    python scripts/smoke_snana_training.py --proc-dir data/processed/snana_decam_v1
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_zenodo_3265189", ROOT / "scripts" / "train_zenodo_3265189.py")
    tz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tz)
    return tz


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proc-dir", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=3000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--entries", nargs="+", default=["gp", "tf", "tf_full", "snn", "gbdt"])
    args = ap.parse_args()
    import numpy as np
    import torch
    torch.set_num_threads(4)
    from decam_snia.data.snana_loader import SnanaZData

    tz = load_train_module()
    out = {"device": str(tz.DEV), "entries": {}}
    D = SnanaZData(args.proc_dir, max_rows=args.rows)
    out["rows"] = D.N
    out["n_real"] = D.n_real
    print(f"SnanaZData: {D.N} rows (train split), classes3={np.bincount(D.c3).tolist()}, real={D.n_real}, dev={tz.DEV}")

    def run(name, fn):
        t0 = time.time()
        try:
            hist = fn()
            steps = hist.get("step", [])
            out["entries"][name] = {"ok": True, "optimizer_steps": int(steps[-1]) if steps else None,
                                    "finite_loss": bool(np.all(np.isfinite(hist.get("loss", hist.get("train_loss", [0]))))),
                                    "seconds": round(time.time() - t0, 1)}
        except Exception as e:  # report and continue
            import traceback
            traceback.print_exc()
            out["entries"][name] = {"ok": False, "error": repr(e), "seconds": round(time.time() - t0, 1)}
        print(name, out["entries"][name], flush=True)

    if "gp" in args.entries:
        hp = copy.deepcopy(tz.HP["gp"]) | {"epochs": 1, "bs": args.bs, "bs_bigru": args.bs}
        run("gp:z32_gp_resnet21_phot", lambda: tz.run_gp(D, "z32_gp_resnet21_phot", 0, hp, timing=True))
        run("gp:z32_gp_patch_tfm_hostz", lambda: tz.run_gp(D, "z32_gp_patch_tfm_hostz", 0, hp, timing=True))
    if "tf" in args.entries:
        hp = copy.deepcopy(tz.HP["ft"]) | {"epochs": {"scratch": 1, "pretrained": 1}, "bs": args.bs}
        run("tf:z32_tfx_scratch (80-token crop on the fly)", lambda: tz.run_tf_finetune(D, "scratch", 0, hp, timing=True))
        hs = copy.deepcopy(tz.HP["ssl"]) | {"epochs": 1, "bs": args.bs, "subset_gobs": 2000}
        run("tf:ssl pretrain", lambda: tz.run_ssl(D, 0, hs, timing=True))
    if "tf_full" in args.entries:
        D2 = SnanaZData(args.proc_dir, max_rows=args.rows, tf_len=256)
        hp = copy.deepcopy(tz.HP["ft"]) | {"epochs": {"scratch": 1, "pretrained": 1}, "bs": args.bs}
        run("tf:z32_tfx_scratch (256-token multi-season crop)", lambda: tz.run_tf_finetune(D2, "scratch", 0, hp, timing=True))
    if "snn" in args.entries and hasattr(tz, "run_snn"):
        hp = copy.deepcopy(tz.HP["snn"]) | {"epochs": 1, "bs": args.bs}
        import inspect
        sig = inspect.signature(tz.run_snn)
        print("run_snn signature:", sig)
        try:
            run("snn:z32_snn_baseline_phot (snn_steps on the fly)",
                lambda: tz.run_snn(D, "z32_snn_baseline_phot", 0, hp, timing=True))
        except TypeError as e:
            out["entries"]["snn"] = {"ok": False, "error": repr(e)}
    if "gbdt" in args.entries:
        def gb():
            X, Xr = tz.load_tab(D)
            assert X.shape == (D.N, 101) and Xr.shape[1] == 101 and np.isfinite(X).mean() > 0.5
            return {"step": [0]}
        run("gbdt: load_tab (tab_feats on the fly)", gb)
    print(json.dumps(out, indent=1))
    return 0 if all(v.get("ok") for v in out["entries"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
