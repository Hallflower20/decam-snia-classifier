#!/usr/bin/env python
"""Same-data SuperNNova baseline on DECam-v1 sims (the existing ``run_snn`` model / featurization / loss, re-wired to
an output root and the v1 protocol). No real label is used for fitting, early stopping or calibration.

Variants (``--variant``):
* ``gru2x32``      – the Zenodo ``z32_snn_baseline_phot`` model (bidirectional GRU 2 x 32, cosmo_quantile, 64 steps).
* ``lstm4x64_randlen`` – upstream-like bidirectional LSTM 4 x 64 with random-length truncation during training
  (gap doc §7.4 ``G3_cq_lstm4x64_randlen``): each training sequence is cut to a random length U[3, len].

Fit rows = sim ``split_sim == train``; early stopping / selection / Platt calibration = sim ``val`` (identical rule
to the Transformer). Predictions: sim val, sim test_speclike (accepted rows), real Track A Train + Val (Locked Test
never loaded). Uses :class:`decam_snia.data.snana_loader.SnanaZData` (computes ``snn_steps`` from the token store if
the build skipped it).

    python scripts/train_snana_snn.py --proc-dir data/processed/snana_decam_v1 --variant lstm4x64_randlen
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

VARIANTS = {"gru2x32": dict(rnn_type="gru", hidden_dim=32, num_layers=2, randlen=False),
            "lstm4x64_randlen": dict(rnn_type="lstm", hidden_dim=64, num_layers=4, randlen=True)}


def randlen(L: np.ndarray, rng) -> np.ndarray:
    """Random-length truncation: each length L > 3 becomes U{3..L}; shorter sequences are unchanged."""
    L = np.asarray(L, np.int64)
    new = 3 + np.floor(rng.random(len(L)) * (L - 2)).astype(np.int64)
    return np.where(L > 3, np.minimum(new, L), L).astype(np.uint8)


def load_T():
    spec = importlib.util.spec_from_file_location("train_zenodo_3265189", ROOT / "scripts" / "train_zenodo_3265189.py")
    T = importlib.util.module_from_spec(spec)
    sys.modules["train_zenodo_3265189"] = T
    spec.loader.exec_module(T)
    return T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proc-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), default="lstm4x64_randlen")
    ap.add_argument("--run-name", default="snn")
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts" / "snana_decam_v1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F

    from decam_snia.config import RNNConfig
    from decam_snia.data.snana_loader import SnanaZData
    from decam_snia.features.zenodo_gpu import fit_platt
    from decam_snia.models import build_rnn
    T = load_T()
    out = a.out_root / a.run_name / f"snn_{a.variant}"
    out.mkdir(parents=True, exist_ok=True)
    v = VARIANTS[a.variant]
    D = SnanaZData(a.proc_dir, splits=("train", "val"))
    split = D.cat["split_sim"].astype(str).to_numpy()
    fit, es = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    if a.max_train_rows and len(fit) > a.max_train_rows:
        fit = np.sort(np.random.default_rng(a.seed).choice(fit, a.max_train_rows, replace=False))
    mu, sd = T._logdt_on(D, fit)
    cfg = RNNConfig(rnn_type=v["rnn_type"], hidden_dim=v["hidden_dim"], num_layers=v["num_layers"])
    torch.manual_seed(a.seed)
    model = build_rnn("baseline", 13, cfg).to(T.DEV)
    cw = T.class_weights(D.y[fit], 2)
    gen = np.random.default_rng(a.seed)
    S = D.sim(["snn_steps", "snn_lens"], {"y": D.y})

    def step(m, b, s, n):
        if v["randlen"]:
            L = b["snn_lens"].astype(np.int64)
            b = dict(b)
            b["snn_lens"] = randlen(L, gen)
        x, lens = T.snn_inputs(b, mu, sd, False, True)
        with torch.autocast(T.DEV.type, dtype=T.ADT, enabled=T.ADT is not None):
            logits = m(x, lens)
        return F.cross_entropy(logits.float(), T._t(b["y"]).long(), weight=cw)

    def pred(m, arrays, idx):
        return T.snn_predict(m, arrays, idx, mu, sd, False)["lo"]

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    t0 = time.time()
    model, hist = T.fit_neural(model, S, fit, es, D.y[es], step, pred, a.epochs, a.bs, opt, T.cosine_sched(),
                               a.evals_per_epoch, a.patience, seed=a.seed, tag=f"snn_{a.variant}",
                               max_steps=a.max_steps or None)
    hist["train_seconds"] = time.time() - t0
    hist["seq_per_s"] = (hist["step"][-1] * a.bs / hist["train_seconds"]) if hist["step"] else None
    lo_es = pred(model, S, es)
    pa, pb = fit_platt(lo_es, D.y[es])
    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg), "logdt": (mu, sd), "platt": (pa, pb),
                "variant": a.variant}, out / "model.pt")
    pdir = out / "preds"
    pdir.mkdir(exist_ok=True)

    def save(name, keys, lo):
        df = keys.reset_index(drop=True).copy()
        df["logit_raw"], df["logit"] = lo, pa * lo + pb
        df["prob"] = 1 / (1 + np.exp(-df["logit"]))
        df.to_parquet(pdir / f"{name}.parquet", index=False)

    save("sim_val", D.cat.iloc[es][["uid", "y", "class_name"]].rename(columns={"y": "binary_ia"}), lo_es)
    Dsp = SnanaZData(a.proc_dir, splits=("test_speclike",))
    if Dsp.N:
        acc = Dsp.cat["speclike_accept"].to_numpy() == 1 if "speclike_accept" in Dsp.cat else np.ones(Dsp.N, bool)
        idx = np.flatnonzero(acc)
        lo = pred(model, Dsp.sim(["snn_steps", "snn_lens"]), idx)
        save("sim_test_speclike", Dsp.cat.iloc[idx][["uid", "y", "class_name"]].rename(columns={"y": "binary_ia"}), lo)
    rc = D.rcat
    keep = np.flatnonzero((rc["is_track_a"] & rc["split"].isin(["train", "val"])).to_numpy())   # Locked Test dropped
    R = {"snn_steps": D.real["snn_steps"][keep], "snn_lens": D.real["snn_lens"][keep]}
    lo = pred(model, R, np.arange(len(keep)))
    save("real_trainval", rc.iloc[keep][["snid", "split", "y", "spec_subtype_group", "prob_snn_main"]], lo)
    hist["platt"] = [pa, pb]
    hist["selection_rule"] = "best sim-val ROC-AUC evaluation (fit_neural ES checkpoint); Platt on sim val"
    (out / "hist.json").write_text(json.dumps(hist, indent=1, default=float))
    print(json.dumps({k: hist[k] for k in ("best_es_auc", "train_seconds", "seq_per_s")}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
