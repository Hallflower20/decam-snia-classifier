"""Supervised fine-tuning of the Masked LC Transformer + 5-fold OOF latent extraction (§4.2.6).

Protocol (Track A):

1. Five fold models ``f_0..f_4`` start from the **identical** pretrained checkpoint (or the identical
   random init for the *Scratch* control) and an identical seed for the new head.
2. ``f_k`` is fine-tuned on Track A Train rows with ``cv_fold != k`` (differential LR 1e-4 / 1e-3,
   wd 2e-2, head dropout 0.2, cosine decay). Early stopping uses the spectroscopic **Val** split
   (not fold ``k``) so the OOF fold stays completely untouched by model selection.
3. ``z_OOF(i) = f_k(X_i)`` for Train rows in fold ``k``; Val/Test latents are the fold average
   ``z̄ = mean_k f_k(X)`` (+ per-fold latents for the paired ensemble and the alignment audit).
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from decam_snia.config import FinetuneConfig, TransformerConfig, amp_dtype, get_device
from decam_snia.evaluation.metrics import pr_auc
from decam_snia.features.normalization import StandardScalerNP
from decam_snia.models.transformer import MaskedLightCurveTransformer
from decam_snia.training.pretrain_transformer import TokenDataset, collate_tokens, to_device


def init_model(tcfg: TransformerConfig, pretrained_state: dict | None, num_classes: int = 2, seed: int = 42,
               head_dropout: float = 0.2) -> MaskedLightCurveTransformer:
    torch.manual_seed(seed)
    kw = asdict(tcfg) | {"num_classes": num_classes, "head_dropout": head_dropout}
    model = MaskedLightCurveTransformer(**kw)
    if pretrained_state is not None:
        sd = {k: v for k, v in pretrained_state.items() if not k.startswith("cls_head")}
        model.load_state_dict(sd, strict=False)
    return model


@torch.no_grad()
def transformer_outputs(model, lcs, scaler: StandardScalerNP, device=None, mc_samples: int = 0,
                        batch_size: int = 256, max_len: int = 256) -> dict:
    """Latent ``z`` (+ MC ``σ_z``), linear-head probabilities and AttnPool weights for ``lcs``."""
    device = device or next(model.parameters()).device
    model.eval()
    ds = TokenDataset(lcs, scaler, "eval", max_len=max_len)
    zs, sz, ps, pmc = [], [], [], []
    for b in DataLoader(ds, batch_size=batch_size, collate_fn=collate_tokens):
        b = to_device(b, device)
        logits, z = model.forward_classify(b)
        zs.append(z.float().cpu().numpy())
        ps.append(F.softmax(logits.float(), -1).cpu().numpy())
        if mc_samples:
            _, s = model.encode_latent_mc(b, mc_samples)
            sz.append(s.cpu().numpy())
            pmc.append(model.predict_mc(b, mc_samples).cpu().numpy())
    out = {"z": np.concatenate(zs), "proba": np.concatenate(ps)}
    out["p_ia"] = out["proba"][:, 1:].sum(1) if out["proba"].shape[1] > 2 else out["proba"][:, 1]
    if mc_samples:
        out["sigma_z"] = np.concatenate(sz)
        samples = np.concatenate(pmc, axis=1)  # [T, N, C]
        out["mc_samples"] = samples
    return out


def finetune(model: MaskedLightCurveTransformer, train_lcs, y_tr, val_lcs, y_val, scaler: StandardScalerNP,
             cfg: FinetuneConfig | None = None, device=None, w_tr=None, seed: int = 42, max_len: int = 256,
             verbose: bool = False, y_val_bin=None) -> tuple[MaskedLightCurveTransformer, dict]:
    cfg = cfg or FinetuneConfig()
    device = device or get_device()
    torch.manual_seed(seed)
    model = model.to(device)
    y_tr = np.asarray(y_tr, np.int64)
    C = model.num_classes
    w_tr = np.ones(len(y_tr), np.float32) if w_tr is None else np.asarray(w_tr, np.float32)
    tot = np.array([w_tr[y_tr == c].sum() for c in range(C)])
    cw = torch.tensor(tot.sum() / (C * np.maximum(tot, 1e-6)), dtype=torch.float32, device=device)
    ds = TokenDataset(train_lcs, scaler, "sup_train", y=y_tr, w=w_tr, anchor_jitter=cfg.anchor_jitter_days,
                      max_len=max_len, seed=seed)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_tokens, generator=g)
    opt = torch.optim.AdamW([
        {"params": model.backbone_parameters(), "lr": cfg.backbone_lr},
        {"params": model.head_parameters(), "lr": cfg.head_lr},
    ], weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=1e-6)
    adt = amp_dtype(device)
    yv = np.asarray(y_val_bin if y_val_bin is not None else y_val)
    hist = {"epoch": [], "loss": [], "val_pr_auc": [], "time": []}
    best, best_state, bad = -1.0, copy.deepcopy(model.state_dict()), 0
    for ep in range(cfg.epochs):
        model.train()
        t0, tot_l, nb = time.time(), 0.0, 0
        for b in dl:
            b = to_device(b, device)
            with torch.autocast(device.type, dtype=adt, enabled=adt is not None):
                logits, _ = model.forward_classify(b)
            sw = b["w"] * cw[b["y"]]
            loss = (F.cross_entropy(logits.float(), b["y"], reduction="none") * sw).sum() / sw.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_l += float(loss)
            nb += 1
        sched.step()
        pv = transformer_outputs(model, val_lcs, scaler, device, max_len=max_len)["p_ia"]
        score = pr_auc(yv, pv)
        for k, v in zip(hist, (ep, tot_l / nb, score, time.time() - t0)):
            hist[k].append(v)
        if verbose:
            print(f"[ft] ep {ep:2d} loss {tot_l / nb:.4f} val PR-AUC {score:.4f}", flush=True)
        if score > best + 1e-4:
            best, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    hist["best_val_pr_auc"] = best
    return model.eval(), hist


def cosine_alignment(z_folds: list[np.ndarray]) -> dict:
    """Pairwise mean per-object cosine similarity of fold latents on the same (Val) objects."""
    K = len(z_folds)
    zn = [z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-8) for z in z_folds]
    mat = np.ones((K, K))
    for a in range(K):
        for b in range(K):
            mat[a, b] = float(np.mean(np.sum(zn[a] * zn[b], 1)))
    off = mat[~np.eye(K, dtype=bool)]
    return {"pairwise_mean_cosine": mat.tolist(), "mean_offdiag": float(off.mean()), "min_offdiag": float(off.min())}


def run_oof(train_lcs, y_tr, folds, val_lcs, y_val, eval_sets: dict, scaler: StandardScalerNP,
            tcfg: TransformerConfig, pretrained_state: dict | None, cfg: FinetuneConfig | None = None,
            device=None, seed: int = 42, mc_samples: int = 0, verbose: bool = False, keep_models: bool = True,
            mc_sets: tuple | None = None) -> dict:
    """5-fold OOF fine-tuning. ``eval_sets``: name → list of LCs (e.g. val/test/all) to embed.

    ``mc_samples`` MC-dropout passes are run for the OOF fold and for the eval sets in ``mc_sets``
    (default: all eval sets).
    """
    mc_sets = tuple(eval_sets) if mc_sets is None else tuple(mc_sets)
    cfg = cfg or FinetuneConfig()
    device = device or get_device()
    y_tr, folds = np.asarray(y_tr), np.asarray(folds)
    n, K = len(y_tr), len(np.unique(folds))
    z_oof = np.zeros((n, tcfg.d_latent), np.float32)
    sz_oof = np.zeros((n, tcfg.d_latent), np.float32)
    p_oof = np.zeros(n)
    per_fold = {name: [] for name in eval_sets}
    per_fold_train = []
    mc_oof = []
    models, hists = [], []
    for k in range(K):
        tr, te = folds != k, folds == k
        model = init_model(tcfg, pretrained_state, 2, seed, cfg.dropout)
        model, h = finetune(model, [train_lcs[i] for i in np.flatnonzero(tr)], y_tr[tr], val_lcs, y_val, scaler,
                            cfg, device, seed=seed + k, verbose=verbose)
        hists.append(h)
        o = transformer_outputs(model, [train_lcs[i] for i in np.flatnonzero(te)], scaler, device, mc_samples)
        z_oof[te], p_oof[te] = o["z"], o["p_ia"]
        if mc_samples:
            sz_oof[te] = o["sigma_z"]
        per_fold_train.append(transformer_outputs(model, train_lcs, scaler, device)["z"])  # in-sample (paired ens.)
        if mc_samples:
            out_mc = o.get("mc_samples")
            mc_oof.append((np.flatnonzero(te), out_mc))
        for name, lcs in eval_sets.items():
            per_fold[name].append(transformer_outputs(model, lcs, scaler, device, mc_samples if name in mc_sets else 0))
        if keep_models:
            models.append(model.cpu())
        else:
            del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if verbose:
            print(f"[oof] fold {k} best val PR-AUC {h['best_val_pr_auc']:.4f}", flush=True)
    out = {"mc_oof": mc_oof, "z_oof": z_oof, "p_oof": p_oof, "sigma_z_oof": sz_oof, "per_fold": per_fold,
           "per_fold_train_z": per_fold_train, "models": models, "hists": hists}
    for name in eval_sets:
        out[f"z_mean_{name}"] = np.mean([o["z"] for o in per_fold[name]], 0)
        out[f"p_mean_{name}"] = np.mean([o["p_ia"] for o in per_fold[name]], 0)
        if mc_samples and name in mc_sets:
            out[f"sigma_z_mean_{name}"] = np.mean([o["sigma_z"] for o in per_fold[name]], 0)
            out[f"mc_samples_{name}"] = np.concatenate([o["mc_samples"] for o in per_fold[name]], 0)
    if "val" in eval_sets:
        out["alignment"] = cosine_alignment([o["z"] for o in per_fold["val"]])
    return out
