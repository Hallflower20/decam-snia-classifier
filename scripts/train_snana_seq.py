#!/usr/bin/env python
"""Train / evaluate the full-light-curve token Transformer (SeqTransformerV1) on a processed DECam-v1 sim directory.

Stages (``--stage``): ``pretrain`` (masked-epoch SSL on sim train + real unlabeled light curves excluding the
Val / Locked-Test CIDs of ``splits.json``), ``finetune`` (multi-task: binary Ia + multi-class + sim-truth aux, class-
balanced sampling, §4.7 augmentation + window jitter + epoch dropout), ``predict`` (calibrated predictions for sim val,
sim test_speclike [accepted rows] and real Track A **Train + Val only**), or ``all``.

Evaluation protocol (written into ``<out>/config.json`` before training):
* model selection = the fine-tuning epoch with the highest **sim val** binary ROC-AUC (no augmentation); calibration =
  Platt on sim val logits. No real label is used for fitting, early stopping, selection or calibration.
* real Locked-Test objects (``split == "test"``) are dropped before any featurization and never scored.

Outputs only under ``--out-root`` (default ``artifacts/snana_decam_v1/<run-name>``).

    python scripts/train_snana_seq.py --proc-dir data/processed/snana_decam_v1 --run-name tfv1 --stage all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decam_snia.data.dataset import validate_feature_columns  # noqa: E402
from decam_snia.training.snana_seq import (  # noqa: E402
    GLOBAL_CHANNELS,
    INPUT_CHANNELS,
    REAL_AUG,
    BucketBatchSampler,
    SeqConfig,
    SeqDataset,
    TokenSource,
    balanced_weights,
    collate,
    ssl_mask,
)

SELECTION_RULE = ("Model selection: fine-tuning epoch with the highest ROC-AUC (binary Ia vs non-Ia) on sim split_sim=='val' "
                  "(eval mode, no augmentation). Calibration: Platt scaling fitted on the same sim val logits. Real DES "
                  "labels are never used for fitting, early stopping, selection or calibration; real split=='test' "
                  "(Locked Test) objects are removed before featurization and never scored. Real Track A Train+Val are "
                  "zero-shot evaluation sets only.")


def make_cfg(a, seed: int = 0) -> SeqConfig:
    return SeqConfig(max_len=a.max_len, seed=seed, bright_mask=a.bright_mask, **(REAL_AUG if a.real_aug else {}))


def concat_sources(a: TokenSource, b: TokenSource) -> TokenSource:
    off = np.concatenate([a.off, a.off[-1] + b.off[1:]])
    return TokenSource(off, np.concatenate([a.t, b.t]), np.concatenate([a.band, b.band]),
                       np.concatenate([a.flux, b.flux]), np.concatenate([a.err, b.err]), np.concatenate([a.det, b.det]))


def load_split_rows(cat: pd.DataFrame, split: str, accepted_only: bool = True) -> np.ndarray:
    m = (cat["split_sim"].astype(str) == split).to_numpy() & (cat["class_multi"].to_numpy() >= 0)
    if split == "test_speclike" and accepted_only and "speclike_accept" in cat:
        m &= (cat["speclike_accept"].to_numpy() == 1)
    return np.flatnonzero(m)


def make_loader(ds, sampler, workers):
    import torch
    return torch.utils.data.DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=workers,
                                       pin_memory=True, persistent_workers=workers > 0,
                                       prefetch_factor=4 if workers > 0 else None)


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def cosine(opt, total, warm=0.03, floor=0.02):
    import torch
    w = max(1, int(warm * total))
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / w if s < w else
                                             floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1, (s - w) / max(1, total - w)))))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


class Clock:
    def __init__(self, hours):
        self.t0, self.limit = time.time(), hours * 3600 if hours else None

    def out(self):
        return self.limit is not None and time.time() - self.t0 > self.limit


# --------------------------------------------------------------------------------------------- stages
def stage_pretrain(a, dev, log):
    import torch
    from decam_snia.models.seq_transformer_v1 import SeqTransformerV1
    cat = pd.read_parquet(a.proc_dir / "catalog.parquet", columns=["split_sim", "class_multi"])
    rows = load_split_rows(cat, "train")
    if a.max_train_rows and len(rows) > a.max_train_rows:
        rows = np.sort(np.random.default_rng(a.seed).choice(rows, a.max_train_rows, replace=False))
    src = TokenSource.from_processed(a.proc_dir, rows)
    n_sim = len(src)
    if a.real_lc.exists() and not a.no_real_ssl:
        sp = json.loads(a.splits.read_text())
        excl = [int(x) for k in a.ssl_exclude.split(",") if k for x in sp["snids"][k]]
        rsrc, _ = TokenSource.from_lightcurves_parquet(a.real_lc, excl)
        src = concat_sources(src, rsrc)
        log(f"SSL sources: {n_sim:,} sim train + {len(rsrc):,} real unlabeled (excluded splits: {a.ssl_exclude})")
    n_real = len(src) - n_sim
    is_sim = np.r_[np.ones(n_sim, bool), np.zeros(n_real, bool)]
    cfg = make_cfg(a, a.seed)
    ds = SeqDataset(src, cfg, train=True, is_sim=is_sim)
    lens = src.lengths()
    w = None
    if n_real and a.real_ssl_frac > 0:      # oversample the (few) real light curves to this share of every epoch
        w = np.where(is_sim, (1 - a.real_ssl_frac) / n_sim, a.real_ssl_frac / n_real)
        log(f"SSL sampling: {a.real_ssl_frac:.0%} of sequences are real ({n_real:,} light curves)")
    sampler = BucketBatchSampler(lens, a.bs, weights=w, epoch_size=a.epoch_size_pretrain or len(src), seed=a.seed,
                                 max_len=a.max_len)
    dl = make_loader(ds, sampler, a.workers)
    model = SeqTransformerV1(**json.loads(a.model_json)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr_pretrain, weight_decay=0.02)
    total = a.epochs_pretrain * len(sampler)
    sch = cosine(opt, total)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    clock, step, hist = Clock(a.hours_pretrain), 0, []
    for ep in range(a.epochs_pretrain):
        sampler.set_epoch(ep)
        ds.epoch = ep
        model.train()
        t0, run, nseq, nb = time.time(), 0.0, 0, 0
        for b in dl:
            b = to_dev(b, dev)
            m = ssl_mask(b["valid"], a.mask_ratio, gen)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                pred = model.reconstruct(b, m)
            target = b["u"][..., 0]
            loss = torch.nn.functional.smooth_l1_loss(pred.float()[m], target[m], beta=0.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            run += float(loss)
            step += 1
            nb += 1
            nseq += len(b["y"])
            if a.max_steps and step >= a.max_steps or clock.out():
                break
        rate = nseq / (time.time() - t0)
        hist.append({"epoch": ep, "loss": run / max(1, nb), "seq_per_s": rate, "seconds": time.time() - t0})
        log(f"pretrain ep {ep}: loss {hist[-1]['loss']:.4f}  {rate:.0f} seq/s")
        torch.save({"state_dict": model.state_dict(), "cfg": model.cfg, "epoch": ep}, a.out / "pretrain.pt")
        if a.max_steps and step >= a.max_steps or clock.out():
            break
    (a.out / "pretrain_hist.json").write_text(json.dumps(hist, indent=1))


def sim_labels(proc_dir, rows):
    cat = pd.read_parquet(proc_dir / "catalog.parquet", columns=["binary_ia", "class_multi"])
    aux = np.load(proc_dir / "aux_targets.npy", mmap_mode="r")[rows].astype(np.float32)
    return cat["binary_ia"].to_numpy()[rows], cat["class_multi"].to_numpy()[rows], aux


@np.errstate(all="ignore")
def predict(model, ds, dev, bs=512, workers=8):
    import torch
    sampler = BucketBatchSampler(ds.src.lengths(), bs, shuffle=False, max_len=ds.cfg.max_len)
    dl = make_loader(ds, sampler, workers)
    model.eval()
    out = {"idx": [], "bin": [], "cls": [], "aux": []}
    with torch.no_grad():
        for b in dl:
            idx = b["idx"].numpy()
            b = to_dev(b, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                o = model(b)
            out["idx"].append(idx)
            out["bin"].append(o["bin"].float().cpu().numpy())
            out["cls"].append(torch.softmax(o["cls"].float(), -1).cpu().numpy())
            out["aux"].append(o["aux"].float().cpu().numpy())
    order = np.argsort(np.concatenate(out["idx"]))
    return {k: np.concatenate(v)[order] for k, v in out.items() if k != "idx"}


def stage_finetune(a, dev, log):
    import torch
    import torch.nn.functional as F
    from decam_snia.models.seq_transformer_v1 import SeqTransformerV1
    cat = pd.read_parquet(a.proc_dir / "catalog.parquet", columns=["split_sim", "class_multi", "cv_fold"])
    tr, va = load_split_rows(cat, "train"), load_split_rows(cat, "val")
    if a.holdout_fold >= 0:   # K-fold member: drop one cv_fold of the training split (selection stays on sim val)
        tr = tr[cat["cv_fold"].to_numpy()[tr] != a.holdout_fold]
        log(f"holdout fold {a.holdout_fold}: {len(tr)} training rows")
    if a.max_train_rows and len(tr) > a.max_train_rows:
        tr = np.sort(np.random.default_rng(a.seed).choice(tr, a.max_train_rows, replace=False))
    ytr, ctr, atr = sim_labels(a.proc_dir, tr)
    yva, cva, ava = sim_labels(a.proc_dir, va)
    amu, asd = np.nanmean(atr, 0), np.nanstd(atr, 0) + 1e-6
    amu, asd = np.nan_to_num(amu), np.where(np.isfinite(asd), asd, 1.0)
    cfg = make_cfg(a, a.seed + 1)
    ds_tr = SeqDataset(TokenSource.from_processed(a.proc_dir, tr), cfg, True, ytr, ctr, (atr - amu) / asd)
    ds_va = SeqDataset(TokenSource.from_processed(a.proc_dir, va), cfg, False, yva, cva)
    w = balanced_weights(ytr, ctr)
    sampler = BucketBatchSampler(ds_tr.src.lengths(), a.bs, weights=w, epoch_size=a.epoch_size_ft or len(tr),
                                 seed=a.seed + 1, max_len=a.max_len)
    dl = make_loader(ds_tr, sampler, a.workers)
    model = SeqTransformerV1(**json.loads(a.model_json)).to(dev)
    pre = a.pretrain_from or (a.out / "pretrain.pt")
    if pre.exists() and not a.no_pretrain:
        sd = torch.load(pre, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(sd)
        log(f"fine-tuning from {pre}")
    head = set(id(p) for p in model.head_parameters())
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in head], "lr": a.lr_ft},
                             {"params": model.head_parameters(), "lr": a.lr_ft * 5}], weight_decay=0.02)
    total = a.epochs_ft * len(sampler)
    sch = cosine(opt, total)
    ncls = model.cfg["n_classes"]
    cnt = np.bincount(ctr, minlength=ncls).astype(float)
    cw = torch.tensor(np.where(cnt > 0, (cnt.sum() / np.maximum(cnt, 1)) ** 0.5, 0.0), dtype=torch.float32, device=dev)
    cw = cw / cw[cw > 0].mean()
    clock, step, hist, best = Clock(a.hours_ft), 0, [], -1.0
    for ep in range(a.epochs_ft):
        sampler.set_epoch(ep)
        ds_tr.epoch = ep
        model.train()
        t0, run, nseq, nb = time.time(), 0.0, 0, 0
        for b in dl:
            b = to_dev(b, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                o = model(b)
            lb = F.binary_cross_entropy_with_logits(o["bin"].float(), b["y"].float())
            lc = F.cross_entropy(o["cls"].float(), b["cls"], weight=cw)
            am = torch.isfinite(b["aux"])
            la = (F.smooth_l1_loss(o["aux"].float()[am], b["aux"][am]) if am.any() else torch.zeros((), device=dev))
            loss = lb + a.w_cls * lc + a.w_aux * la
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            run += float(loss)
            nb += 1
            step += 1
            nseq += len(b["y"])
            if a.max_steps and step >= a.max_steps or clock.out():
                break
        rate = nseq / (time.time() - t0)
        pv = predict(model, ds_va, dev, workers=a.workers)
        s = auc(yva, pv["bin"])
        hist.append({"epoch": ep, "loss": run / max(1, nb), "val_auc": s, "seq_per_s": rate, "seconds": time.time() - t0})
        log(f"finetune ep {ep}: loss {hist[-1]['loss']:.4f}  sim-val AUC {s:.5f}  {rate:.0f} seq/s")
        torch.save({"state_dict": model.state_dict(), "cfg": model.cfg, "epoch": ep, "aux_mu": amu, "aux_sd": asd},
                   a.out / "finetune_last.pt")
        if s > best:
            best = s
            torch.save({"state_dict": model.state_dict(), "cfg": model.cfg, "epoch": ep, "aux_mu": amu, "aux_sd": asd,
                        "val_auc": s}, a.out / "finetune_best.pt")
        if a.max_steps and step >= a.max_steps or clock.out():
            break
    (a.out / "finetune_hist.json").write_text(json.dumps(hist, indent=1))


def stage_predict(a, dev, log):
    import torch
    from decam_snia.models.seq_transformer_v1 import SeqTransformerV1
    sys.path.insert(0, str(ROOT / "scripts"))
    from decam_snia.features.zenodo_gpu import fit_platt
    ck = torch.load(a.out / "finetune_best.pt", map_location="cpu", weights_only=False)
    model = SeqTransformerV1(**ck["cfg"]).to(dev)
    model.load_state_dict(ck["state_dict"])
    cfg = SeqConfig(max_len=a.max_len)
    cat = pd.read_parquet(a.proc_dir / "catalog.parquet")
    pred_dir = a.out / "preds"
    pred_dir.mkdir(exist_ok=True)
    va = load_split_rows(cat, "val")
    pv = predict(model, SeqDataset(TokenSource.from_processed(a.proc_dir, va), cfg, False), dev, workers=a.workers)
    pa, pb = fit_platt(pv["bin"], cat["binary_ia"].to_numpy()[va])
    res = {"platt": [pa, pb], "selected_epoch": ck["epoch"], "sim_val_auc": ck.get("val_auc")}

    def save(name, keys: pd.DataFrame, p):
        df = keys.reset_index(drop=True).copy()
        df["logit_raw"] = p["bin"]
        df["logit"] = pa * p["bin"] + pb
        df["prob"] = 1 / (1 + np.exp(-df["logit"]))
        for j in range(p["cls"].shape[1]):
            df[f"p_cls{j}"] = p["cls"][:, j]
        df.to_parquet(pred_dir / f"{name}.parquet", index=False)
        res[name] = int(len(df))

    keycols = ["uid", "binary_ia", "class_name", "split_sim"]
    save("sim_val", cat.iloc[va][keycols], pv)
    sp = load_split_rows(cat, "test_speclike")
    if len(sp):
        ps = predict(model, SeqDataset(TokenSource.from_processed(a.proc_dir, sp), cfg, False), dev, workers=a.workers)
        save("sim_test_speclike", cat.iloc[sp][keycols + [c for c in ("speclike_weight",) if c in cat]], ps)
    if a.holdout_fold >= 0:   # out-of-fold predictions on the held-out part of the training split
        tr = load_split_rows(cat, "train")
        oof = tr[cat["cv_fold"].to_numpy()[tr] == a.holdout_fold]
        po = predict(model, SeqDataset(TokenSource.from_processed(a.proc_dir, oof), cfg, False), dev, workers=a.workers)
        save("sim_train_oof", cat.iloc[oof][keycols + ["cv_fold"]], po)
    rc = pd.read_parquet(a.proc_dir / "real_des" / "catalog.parquet")
    keep = np.flatnonzero((rc["is_track_a"] & rc["split"].isin(["train", "val"])).to_numpy())   # Locked Test dropped
    pr = predict(model, SeqDataset(TokenSource.from_processed(a.proc_dir / "real_des", keep), cfg, False), dev,
                 workers=min(a.workers, 4))
    save("real_trainval", rc.iloc[keep][["snid", "split", "y", "spec_subtype_group", "prob_snn_main"]], pr)
    (a.out / "predict_summary.json").write_text(json.dumps(res, indent=1))
    log(json.dumps(res))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--proc-dir", type=Path, required=True)
    ap.add_argument("--run-name", default="tfv1")
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts" / "snana_decam_v1")
    ap.add_argument("--stage", choices=["pretrain", "finetune", "predict", "all"], default="all")
    ap.add_argument("--real-lc", type=Path, default=ROOT / "data" / "processed" / "lightcurves.parquet")
    ap.add_argument("--splits", type=Path, default=ROOT / "data" / "processed" / "splits.json")
    ap.add_argument("--no-real-ssl", action="store_true")
    ap.add_argument("--no-pretrain", action="store_true")
    ap.add_argument("--model-json", default=json.dumps({"d_model": 128, "n_heads": 4, "n_layers": 6, "dim_ff": 512}))
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--epochs-pretrain", type=int, default=3)
    ap.add_argument("--epochs-ft", type=int, default=6)
    ap.add_argument("--epoch-size-pretrain", type=int, default=0, help="sequences per pretrain epoch (0 = all)")
    ap.add_argument("--epoch-size-ft", type=int, default=0, help="sequences per fine-tune epoch (0 = all)")
    ap.add_argument("--lr-pretrain", type=float, default=5e-4)
    ap.add_argument("--lr-ft", type=float, default=3e-4)
    ap.add_argument("--mask-ratio", type=float, default=0.3)
    ap.add_argument("--w-cls", type=float, default=0.5)
    ap.add_argument("--w-aux", type=float, default=0.1)
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop each stage after this many steps")
    ap.add_argument("--hours-pretrain", type=float, default=0)
    ap.add_argument("--hours-ft", type=float, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--real-aug", action="store_true",
                    help="real-data-motivated augmentations of simulated light curves (snana_seq.REAL_AUG)")
    ap.add_argument("--bright-mask", action="store_true",
                    help="brightness-dependent epoch rejection of simulated light curves (snana_seq.BRIGHT_MASK)")
    ap.add_argument("--real-ssl-frac", type=float, default=0.0,
                    help="pretraining: share of sequences drawn from real unlabeled light curves (0 = natural share)")
    ap.add_argument("--ssl-exclude", default="val,test", help="real splits excluded from SSL pretraining")
    ap.add_argument("--pretrain-from", type=Path, default=None, help="fine-tune from this pretrain.pt")
    ap.add_argument("--holdout-fold", type=int, default=-1,
                    help="K-fold member: exclude this cv_fold from the training split and write out-of-fold predictions")
    a = ap.parse_args()
    import torch
    a.out = a.out_root / a.run_name
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    validate_feature_columns([c for c in INPUT_CHANNELS + GLOBAL_CHANNELS if c != "band"], "lc_only")
    cfgp = a.out / "config.json"
    conf = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}
    conf.update({"selection_rule": SELECTION_RULE, "seq_config": make_cfg(a).to_json(),
                 "input_channels": INPUT_CHANNELS, "global_channels": GLOBAL_CHANNELS, "regime": "lc_only",
                 "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None})
    hist_conf = json.loads(cfgp.read_text()) if cfgp.exists() else {}
    hist_conf.setdefault("runs", []).append(conf | {"started": time.strftime("%Y-%m-%dT%H:%M:%S")})
    hist_conf["selection_rule"] = SELECTION_RULE
    cfgp.write_text(json.dumps(hist_conf, indent=1))
    logf = open(a.out / "train.log", "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"device {dev}; out {a.out}")
    if a.stage in ("pretrain", "all") and not a.no_pretrain and a.pretrain_from is None:
        stage_pretrain(a, dev, log)
    if a.stage in ("finetune", "all"):
        stage_finetune(a, dev, log)
    if a.stage in ("predict", "all"):
        stage_predict(a, dev, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
