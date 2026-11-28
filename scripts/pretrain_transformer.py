#!/usr/bin/env python
"""CLI: inductive 30% masked self-supervised pretraining of the Masked Light-Curve Transformer.

Reads **only** ``split == "train"`` valid light curves (~13.8k, labels ignored); a deterministic
~10% hash subset inside Train is the SSL holdout for checkpoint selection. Val/Test light curves
are never touched. Outputs ``artifacts/transformer_ssl/{pretrained_encoder.pt, history.json,
config.yaml, recon_error.parquet}``.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from decam_snia.config import Paths, SSLConfig, TransformerConfig, free_cuda, get_device, save_config, seed_everything
from decam_snia.io_utils import load_data, save_json, valid_catalog
from decam_snia.training.pretrain_transformer import (
    fit_gobs_scaler,
    pretrain,
    reconstruction_error,
    save_transformer,
    ssl_holdout_mask,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--mask-ratio", type=float, default=0.30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--loss", default="huber", choices=["huber", "gaussian_nll"])
    ap.add_argument("--out", default="artifacts/transformer_ssl/pretrained_encoder.pt")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    seed_everything(args.seed)
    P = Paths()
    dev = get_device()
    print(f"device: {dev}", flush=True)
    cat, store = load_data(P)
    vcat = valid_catalog(cat)
    train = vcat[vcat["split"] == "train"]
    assert set(train["split"]) == {"train"}
    ho = ssl_holdout_mask(train["snid"].to_numpy(), 0.10)
    lcs = store.get_many(train["snid"])
    tr_l = [l for l, h in zip(lcs, ho) if not h]
    ho_l = [l for l, h in zip(lcs, ho) if h]
    scaler = fit_gobs_scaler(tr_l)                       # g_obs scaler: SSL-train subset only
    print(f"SSL train {len(tr_l)} / SSL holdout {len(ho_l)} (all from split=='train')", flush=True)
    tcfg = TransformerConfig()
    scfg = SSLConfig(epochs=2 if args.fast else args.epochs, mask_ratio=args.mask_ratio, batch_size=args.batch_size,
                     loss_type=args.loss, warmup_epochs=1 if args.fast else 5)
    out = P.root / args.out
    save_config({"transformer": tcfg, "ssl": scfg}, out.parent / "config.yaml")
    t0 = time.time()
    model, hist = pretrain(tr_l, ho_l, scaler, tcfg, scfg, dev, args.seed)
    hist["minutes"] = (time.time() - t0) / 60
    hist["n_params"] = int(sum(p.numel() for p in model.parameters()))
    hist["n_ssl_train"], hist["n_ssl_holdout"] = len(tr_l), len(ho_l)
    # zero-predictor reference: loss of predicting flux_norm = 0 on the holdout masks
    from decam_snia.training.pretrain_transformer import TokenDataset, collate_tokens
    from decam_snia.models.transformer import ssl_loss
    import torch
    from torch.utils.data import DataLoader

    tot = n = 0.0
    for b in DataLoader(TokenDataset(ho_l, scaler, "ssl_eval", mask_ratio=scfg.mask_ratio, seed=args.seed),
                        batch_size=256, collate_fn=collate_tokens):
        z = torch.zeros_like(b["dt"])
        tot += float(ssl_loss(z, z, b["u"][..., 0], b["u"][..., 1], b["masked"] & b["valid"],
                              loss_type=scfg.loss_type, huber_delta=scfg.huber_delta)) * len(b["y"])
        n += len(b["y"])
    hist["holdout_loss_zero_predictor"] = tot / n
    save_transformer(model, scaler, tcfg, out, {"ssl_history": {k: hist[k] for k in ("best_holdout_loss",)}})
    save_json(hist, out.parent / "history.json")
    print(f"saved {out} | best holdout {hist['best_holdout_loss']:.4f} (zero-predictor {hist['holdout_loss_zero_predictor']:.4f})"
          f" | {hist['minutes']:.1f} min | peak VRAM {hist.get('peak_vram_mb', 0):.0f} MB", flush=True)

    # per-object SSL reconstruction error for every valid LC (zero-label anomaly score; used as a
    # feature in z_plus_gobs_unc and as an OOD score). Deterministic masks, no training.
    re = reconstruction_error(model, store.get_many(vcat["snid"]), scaler, dev, scfg.mask_ratio, seed=args.seed)
    pd.DataFrame({"snid": vcat["snid"].to_numpy(), "recon_err": re}).to_parquet(out.parent / "recon_error.parquet")
    free_cuda()
    return 0


if __name__ == "__main__":
    sys.exit(main())
