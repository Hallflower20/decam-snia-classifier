#!/usr/bin/env python
"""Predictions on light curves truncated in time, for the paper's light-curve and early-classification figures.

* ``examples``: a few simulated (spec-like test set) and real DES (Track A Train+Val) light curves, predicted after
  every observing night with the Transformer ensemble (Platt-calibrated P(Ia) from the binary head, mean over the
  folds, and the mean multi-class softmax) and the retrained SuperNNova models.
* ``early``: a stratified subsample of the spec-like test set truncated at fixed days relative to the simulated peak.

Each truncated light curve is re-normalised from its own epochs only (no information from later epochs), exactly as
at inference on a complete light curve. The real Locked Test split is never loaded. Output: parquet tables in
artifacts/snana_decam_v1/paper/.

    python scripts/paper/truncated_predictions.py examples
    python scripts/paper/truncated_predictions.py early --n 10000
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from decam_snia.training.snana_seq import SeqConfig, TokenSource, collate, make_example  # noqa: E402

ART = ROOT / "artifacts" / "snana_decam_v1"
PROC = ROOT / "data" / "processed" / "snana_decam_v1"
OUT = ART / "paper"
NIGHT_SHIFT = 0.3
DELTAS = [-10, -5, 0, 5, 10, 20, 40, None]       # None = complete light curve


# --------------------------------------------------------------------------------------------- models
class TFEnsemble:
    def __init__(self, run_dirs):
        import torch
        from decam_snia.models.seq_transformer_v1 import SeqTransformerV1
        self.models, self.platt = [], []
        for d in run_dirs:
            ck = torch.load(d / "finetune_best.pt", map_location="cpu", weights_only=False)
            m = SeqTransformerV1(**ck["cfg"])
            m.load_state_dict(ck["state_dict"])
            self.models.append(m.eval())
            self.platt.append(json.loads((d / "predict_summary.json").read_text())["platt"])
        self.cfg = SeqConfig(max_len=256)

    def predict(self, lcs, bs=256):
        """``lcs``: list of (t, band, flux, err, det). Returns (P(Ia) [N], class probs [N, 10])."""
        import torch
        pia, pcls = np.zeros(len(lcs)), np.zeros((len(lcs), 10))
        order = np.argsort([len(x[0]) for x in lcs])
        with torch.inference_mode():
            for a in range(0, len(lcs), bs):
                idx = order[a:a + bs]
                items = []
                for i in idx:
                    dt, band, u, g, n = make_example(*lcs[i], self.cfg, False, None)
                    items.append({"dt": dt, "band": band, "u": u, "g": g, "n": n, "y": -1, "cls": -1,
                                  "aux": np.zeros(8, np.float32), "w": 1.0, "idx": int(i)})
                b = collate(items)
                for m, (pa, pb) in zip(self.models, self.platt):
                    o = m(b)
                    lo = o["bin"].float().numpy()
                    pia[idx] += 1 / (1 + np.exp(-(pa * lo + pb)))
                    pcls[idx] += torch.softmax(o["cls"].float(), -1).numpy()
        return pia / len(self.models), pcls / len(self.models)


class SNN:
    def __init__(self, path):
        import torch
        from decam_snia.config import RNNConfig
        from decam_snia.models import build_rnn
        spec = importlib.util.spec_from_file_location("train_zenodo_3265189", ROOT / "scripts" / "train_zenodo_3265189.py")
        T = importlib.util.module_from_spec(spec)
        sys.modules["train_zenodo_3265189"] = T
        spec.loader.exec_module(T)
        from decam_snia.data.zenodo_3265189 import LCArrays, snn_steps
        self.T, self.LC, self.steps = T, LCArrays, snn_steps
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = build_rnn("baseline", 13, RNNConfig(**ck["cfg"]))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.mu, self.sd = ck["logdt"]
        self.pa, self.pb = ck["platt"]

    def predict(self, lcs):
        X = np.zeros((len(lcs), 64, 13), np.float32)
        L = np.zeros(len(lcs), np.uint8)
        for i, (t, b, f, e, d) in enumerate(lcs):
            X[i], L[i] = self.steps(self.LC(np.asarray(t, np.float64), np.asarray(b), np.asarray(f, np.float64),
                                            np.asarray(e, np.float64), np.asarray(d, np.float32)))
        lo = self.T.snn_predict(self.model, {"snn_steps": X, "snn_lens": L}, np.arange(len(lcs)), self.mu, self.sd,
                                False)["lo"]
        return 1 / (1 + np.exp(-(self.pa * lo + self.pb)))


def load_models(tf_runs):
    tf = TFEnsemble([ART / r for r in tf_runs])
    snn = {"snn_gru": SNN(ART / "v1_full/snn_gru2x32/model.pt"),
           "snn_lstm": SNN(ART / "v1_full/snn_lstm4x64_randlen/model.pt")}
    return tf, snn


def nights(t):
    return np.floor(np.asarray(t) + NIGHT_SHIFT)


# --------------------------------------------------------------------------------------------- examples
def pick_examples(seed=3):
    rng = np.random.default_rng(seed)
    cat = pd.read_parquet(PROC / "catalog.parquet", columns=["uid", "split_sim", "speclike_accept", "class_name",
                                                              "sim_peakmjd", "sim_redshift_cmb", "snr_max",
                                                              "n_season", "n_clean", "t_first_rel", "t_last_rel",
                                                              "peakmjd", "subtype"])
    rows = np.flatnonzero(((cat.split_sim == "test_speclike") & (cat.speclike_accept == 1)).to_numpy())
    sp = cat.iloc[rows].assign(row=rows)
    pr = pd.read_parquet(ART / "v1_cv5_ensemble/preds/sim_test_speclike.parquet").set_index("uid")
    cls = ("Ia", "CC_II", "CC_Ibc", "Iax", "91bg", "SLSN", "TDE", "AGN", "Mdwarf", "Other")
    sp["pred"] = [cls[i] for i in pr.loc[sp.uid, [f"p_cls{j}" for j in range(10)]].to_numpy().argmax(1)]
    sim = []
    for c in ["Ia", "CC_II", "CC_Ibc", "SLSN", "TDE", "AGN"]:
        m = (sp.class_name == c) & (sp.pred == c) & sp.snr_max.between(15, 80) & sp.n_clean.between(40, 140)
        if c not in ("SLSN", "AGN", "TDE"):
            m &= (sp.n_season == 1) & (sp.t_last_rel >= 40)
        if c != "AGN":         # rise observed; t_*_rel are relative to the catalogue PEAKMJD, so require it near truth
            m &= (sp.t_first_rel <= -15) & ((sp.peakmjd - sp.sim_peakmjd).abs() < 10)
        if c == "CC_II":
            m &= sp.subtype == "II"                                 # a normal SN II (not IIb / IIn)
        sim.append(sp[m].iloc[int(rng.integers(m.sum()))])
    sim = pd.DataFrame(sim)
    rc = pd.read_parquet(PROC / "real_des" / "catalog.parquet")
    rc = rc.assign(row=np.arange(len(rc)))
    rc = rc[rc.is_track_a & rc.split.isin(["train", "val"])]
    rp = pd.read_parquet(ART / "v1_cv5_ensemble/preds/real_trainval.parquet").set_index("snid")
    rc = rc[rc.snid.isin(rp.index)]
    rc["pred"] = [cls[i] for i in rp.loc[rc.snid, [f"p_cls{j}" for j in range(10)]].to_numpy().argmax(1)]
    want = {"SNIa": "Ia", "CC_II": "CC_II", "CC_Ibc": "CC_Ibc", "SLSN": "SLSN", "AGN": "AGN"}
    real = []
    for g, c in want.items():
        m = (rc.spec_subtype_group == g) & (rc.pred == c) & rc.lc_snr_max.between(15, 120)
        if g in ("SNIa", "CC_II", "CC_Ibc"):
            m &= (rc.lc_n_season == 1) & (rc.lc_t_first_rel <= -10)
        x = rc[m]
        if len(x) == 0:
            x = rc[(rc.spec_subtype_group == g) & (rc.pred == c)]
        med = x.lc_n_clean.median()
        real.append(x.iloc[int(np.argmin(np.abs(x.lc_n_clean - med)))])
    real.append(rc[rc.snid == 1277971].iloc[0])                    # rejected by every model (see diagnosis)
    return sim, pd.DataFrame(real)


def run_examples(tf, snn):
    sim, real = pick_examples()
    srcs = {"sim": TokenSource.from_processed(PROC, sim.row.to_numpy()),
            "real": TokenSource.from_processed(PROC / "real_des", real.row.to_numpy())}
    rows, epochs = [], []
    for kind, tab in (("sim", sim), ("real", real)):
        for i, r in enumerate(tab.itertuples()):
            t, b, f, e, d = srcs[kind].get(i)
            obj = int(r.uid) if kind == "sim" else int(r.snid)
            truth = r.class_name if kind == "sim" else r.spec_subtype_group
            # reference time: simulated / catalogue peak; for AGN (no peak) the epoch of maximum flux
            peak = float(r.sim_peakmjd if kind == "sim" else r.peakmjd)
            if truth == "AGN":
                peak = float(t[int(np.argmax(f))])
            z = float(r.sim_redshift_cmb if kind == "sim" else r.hostgal_specz)
            for k in range(len(t)):
                epochs.append(dict(kind=kind, obj=obj, mjd=t[k], band=int(b[k]), flux=f[k], err=e[k]))
            nn = nights(t)
            un = np.unique(nn)
            lcs = [tuple(x[nn <= u] for x in (t, b, f, e, d)) for u in un]
            pia, pc = tf.predict(lcs)
            ps = {k: m.predict(lcs) for k, m in snn.items()}
            for j, u in enumerate(un):
                rows.append(dict(kind=kind, obj=obj, truth=truth, z=z, peak_mjd=peak, mjd_last=float(lcs[j][0].max()),
                                 n_epochs=len(lcs[j][0]), tf_pia=pia[j], snn_gru=ps["snn_gru"][j],
                                 snn_lstm=ps["snn_lstm"][j], **{f"tf_p{c}": pc[j, c] for c in range(10)}))
            print(kind, obj, truth, f"final P(Ia) TF {pia[-1]:.3f} GRU {ps['snn_gru'][-1]:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / "lc_examples_truncated.parquet", index=False)
    pd.DataFrame(epochs).to_parquet(OUT / "lc_examples_epochs.parquet", index=False)


# --------------------------------------------------------------------------------------------- early classification
def run_early(tf, snn, n: int, seed=0):
    cat = pd.read_parquet(PROC / "catalog.parquet", columns=["uid", "split_sim", "speclike_accept", "class_name",
                                                              "binary_ia", "sim_peakmjd"])
    rows = np.flatnonzero(((cat.split_sim == "test_speclike") & (cat.speclike_accept == 1)).to_numpy())
    rng = np.random.default_rng(seed)
    y = cat.binary_ia.to_numpy()[rows]
    take = np.sort(np.r_[rng.choice(rows[y == 1], n // 2, replace=False), rng.choice(rows[y == 0], n // 2, replace=False)])
    src = TokenSource.from_processed(PROC, take)
    sub = cat.iloc[take].reset_index(drop=True)
    out = []
    for dlt in DELTAS:
        t0 = time.time()
        lcs, keep = [], []
        for i in range(len(take)):
            t, b, f, e, d = src.get(i)
            m = np.ones(len(t), bool) if dlt is None else t <= sub.sim_peakmjd[i] + dlt
            if m.sum() >= 1:
                lcs.append((t[m], b[m], f[m], e[m], d[m]))
                keep.append(i)
        keep = np.array(keep)
        pia, pc = tf.predict(lcs)
        ps = {k: m.predict(lcs) for k, m in snn.items()}
        out.append(pd.DataFrame(dict(uid=sub.uid[keep].to_numpy(), binary_ia=sub.binary_ia[keep].to_numpy(),
                                     class_name=sub.class_name[keep].to_numpy(),
                                     delta=np.nan if dlt is None else dlt,
                                     n_epochs=[len(x[0]) for x in lcs],
                                     n_nights=[len(np.unique(nights(x[0]))) for x in lcs],
                                     tf=pia, snn_gru=ps["snn_gru"], snn_lstm=ps["snn_lstm"])))
        print(f"delta {dlt}: {len(keep)} light curves, {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(out).to_parquet(OUT / "early_classification.parquet", index=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["examples", "early", "both"])
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--tf-runs", default=",".join(f"v1_cv5_f{k}" for k in range(5)))
    a = ap.parse_args()
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    tf, snn = load_models(a.tf_runs.split(","))
    if a.what in ("examples", "both"):
        run_examples(tf, snn)
    if a.what in ("early", "both"):
        run_early(tf, snn, a.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
