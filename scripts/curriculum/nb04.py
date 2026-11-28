"""Notebook 04 — latent z + XGBoost, TreeSHAP and the full benchmark (Exercises 4.1–4.4)."""

from curriculum.builder import check, code, exercise, header, hint, md, setup_cell

STUDENT_NAME = "04_transformer_xgboost_and_benchmarks.ipynb"
SOLUTION_NAME = "04_transformer_xgboost_and_benchmarks_solution.ipynb"

INTRO = r'''
**Estimated time:** 4 h · **Compute:** ≈1 min GPU / a few min CPU. The five fold-wise fine-tunings of the pretrained
Transformer (`scripts/train_transformer_xgb.py`, ≈15 min GPU) are provided as checkpoints in
`artifacts/transformer_xgb/models/`; **you** extract the latents, assemble them out-of-fold, train XGBoost, implement
the cosmology metrics and build the final benchmark.

| Exercise | You implement | Key idea |
|---|---|---|
| **4.1** | `AttentionPooling`, the 64-D latent projection $\mathbf z(X)$, and $\mathbf g_{\rm obs}$ | The exact vector handed to XGBoost |
| **4.2** | Out-of-fold latent extraction + `xgboost.XGBClassifier` on `[z ‖ g_obs]` | Why in-sample embeddings overfit at $N=356$ |
| **4.3** | `purity_at_efficiency`, 10-bin ECE, Brier, stratified bootstrap CIs | Metrics a cosmologist actually needs |
| **4.4** | Exact TreeSHAP + the 7-model / DES benchmark table | Interpretability and the final comparison |

The final (provided) section puts your table next to the Round 1–4 strict-CV GP-Grid models **M8–M11**
from `artifacts/benchmarks/summary.csv`.
'''

CELLS = [
    header(
        "# 04 · Latent `z` + XGBoost, TreeSHAP and the Full Benchmark — *Student Assignment*\n\n" + INTRO,
        "# 04 · Latent `z` + XGBoost, TreeSHAP and the Full Benchmark — **Answer Key / Reference Solution**\n\n"
        "> **Answer Key / Reference Solution**, aligned 1-to-1 with `notebooks/04_transformer_xgboost_and_benchmarks.ipynb`. "
        "Students: attempt the assignment first.\n\n" + INTRO,
    ),
    setup_cell(r'''
        import xgboost as xgb
        from sklearn.metrics import roc_auc_score, average_precision_score
        # Provided glue for the Notebook-03 encoder (you already built it): checkpoint loading, tokenization, batching.
        from decam_snia.training.pretrain_transformer import load_transformer, make_item, collate_tokens, to_device
    '''),
    code(r'''
        # ---- Provided: Track A frames, CV folds and Stage-4 artifacts ----------------------------------------
        cat = pd.read_parquet(P.catalog)
        store = LightCurveStore.from_path(P.cache)
        spec = cat.has_valid_lc & (cat.is_spec_ia | cat.is_spec_non_ia)
        A = {s: cat[spec & (cat.split == s)].assign(y=lambda d: d.is_spec_ia.astype(int)).reset_index(drop=True)
             for s in ["train", "val", "test"]}
        y = {s: A[s].y.to_numpy() for s in A}
        folds = A["train"].cv_fold.to_numpy()                     # 5 stratified folds inside Track A Train
        TX = P.artifacts / "transformer_xgb"
        B = P.artifacts / "benchmarks"
        L_saved = np.load(TX / "oof_latents.npz")                  # Stage-4 OOF latents (for cross-checking yours)
        F_saved = np.load(TX / "latents_fulltrain.npz")            # in-sample latents (one full-Train fine-tune)
        pos_all = {int(s): i for i, s in enumerate(L_saved["snid_all"])}
        summary = pd.read_csv(B / "summary.csv").set_index("key")
        print({s: f"{y[s].sum()} Ia / {len(y[s])}" for s in y}, "| fold sizes:", np.bincount(folds).tolist())
    '''),

    # ------------------------------------------------------------------------------------- 4.1
    md(r'''
        ## Exercise 4.1 · `AttentionPooling`, the 64-D latent $\mathbf z(X)$ and $\mathbf g_{\rm obs}$

        The Transformer outputs a `[CLS]` state $\mathbf h_{\rm CLS} \in \mathbb R^{128}$ and token states
        $\mathbf H_{1:L} \in \mathbb R^{L\times128}$. XGBoost needs **one fixed-length vector** per light curve. We combine
        three complementary summaries:

        $$\alpha_i = \frac{\exp\!\big(\mathbf v^\top \tanh(W_a \mathbf h_i + \mathbf b_a)\big)\,\mathbb 1[i\ \text{valid}]}{\sum_{j\ \text{valid}} \exp\!\big(\mathbf v^\top \tanh(W_a \mathbf h_j + \mathbf b_a)\big)},\qquad
          \mathrm{AttnPool}(\mathbf H) = \sum_i \alpha_i \mathbf h_i,\qquad W_a\in\mathbb R^{64\times128},\ \mathbf v\in\mathbb R^{64}\ (\text{no bias}),$$
        $$\mathrm{MeanPool}(\mathbf H) = \frac{1}{L_{\rm valid}}\sum_{i\ \text{valid}} \mathbf h_i,\qquad
          \boxed{\mathbf z(X) = \mathrm{LayerNorm}\!\Big(W_{\rm lat}\big[\mathbf h_{\rm CLS}\,\|\,\mathrm{AttnPool}(\mathbf H)\,\|\,\mathrm{MeanPool}(\mathbf H)\big] + \mathbf b_{\rm lat}\Big) \in \mathbb R^{64}},\quad W_{\rm lat}\in\mathbb R^{64\times384}.$$

        `[CLS]` carries global context (conditioned on $\mathbf g_{\rm obs}$), AttnPool learns *which epochs matter*
        (e.g. near peak), MeanPool is a robust average. **Pitfall:** set padded scores to $-\infty$ *before* the softmax,
        then `nan_to_num` (an all-padding row would otherwise produce NaN).

        Because per-light-curve scaling erases absolute brightness, we hand XGBoost the 12-D **observable scale summary**
        $\mathbf g_{\rm obs}$ (computed on all clean epochs with the `cosmo_quantile` scale $s$ and $\tilde f = \mathrm{clip}(f/s, \pm50)$):

        | idx | feature | idx | feature |
        |---|---|---|---|
        | 0 | $\log_{10} s$ | 6–9 | $\max \tilde f$ in $g, r, i, z$ (0 if band absent) |
        | 1 | $\log_{10}(\mathrm{median}\,\sigma + 10^{-3})$ (raw `FLUXCALERR`) | 10 | $\ln(1 + n_{\rm epochs})$ |
        | 2–5 | fraction of epochs in $g, r, i, z$ | 11 | $\ln(1 + t_{\max} - t_{\min})$ |

        **Module names:** `attn_pool` (with `W`, `v`), `W_lat`, `lat_norm` — the fine-tuned checkpoint loads into your class.
        **Shapes:** `AttentionPooling(H (B,L,128), valid (B,L))` → `(pooled (B,128), alpha (B,L))`;
        `LatentProjection(h_cls, H, valid)` → `z (B, 64)`; `compute_gobs(lc)` → `float32 (12,)`.
    '''),
    exercise(
        r'''
        class AttentionPooling(nn.Module):
            def __init__(self, d_model: int = 128, d_attn: int = 64):
                super().__init__()
                # self.W = nn.Linear(d_model, d_attn); self.v = nn.Linear(d_attn, 1, bias=False)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement AttentionPooling.__init__")

            def forward(self, H: torch.Tensor, valid: torch.Tensor):
                # Step 1: scores a = v(tanh(W(H))).squeeze(-1)  -> (B, L); mask invalid with -inf
                # Step 2: alpha = softmax(a, -1), nan_to_num; pooled = (alpha[..., None] * H).sum(1)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement AttentionPooling.forward")


        class LatentProjection(nn.Module):
            def __init__(self, d_model: int = 128, d_latent: int = 64):
                super().__init__()
                # self.attn_pool, self.W_lat = nn.Linear(3 * d_model, d_latent), self.lat_norm = nn.LayerNorm(d_latent)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement LatentProjection.__init__")

            def forward(self, h_cls, H, valid, return_attn: bool = False):
                # z = lat_norm(W_lat(cat([h_cls, AttnPool(H), MeanPool(H)], -1)))
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement LatentProjection.forward")


        def compute_gobs(lc: LightCurve) -> np.ndarray:
            """12-D observable scale summary (see table) from ALL clean epochs of a light curve."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement compute_gobs")
        ''',
        r'''
        class AttentionPooling(nn.Module):
            def __init__(self, d_model: int = 128, d_attn: int = 64):
                super().__init__()
                self.W = nn.Linear(d_model, d_attn)
                self.v = nn.Linear(d_attn, 1, bias=False)

            def forward(self, H: torch.Tensor, valid: torch.Tensor):
                a = self.v(torch.tanh(self.W(H))).squeeze(-1).float().masked_fill(~valid, float("-inf"))
                alpha = torch.nan_to_num(torch.softmax(a, -1), nan=0.0)
                return (alpha.unsqueeze(-1).to(H.dtype) * H).sum(1), alpha


        class LatentProjection(nn.Module):
            def __init__(self, d_model: int = 128, d_latent: int = 64):
                super().__init__()
                self.attn_pool = AttentionPooling(d_model, 64)
                self.W_lat = nn.Linear(3 * d_model, d_latent)
                self.lat_norm = nn.LayerNorm(d_latent)

            def forward(self, h_cls, H, valid, return_attn: bool = False):
                h_attn, alpha = self.attn_pool(H, valid)
                m = valid.unsqueeze(-1).to(H.dtype)
                h_mean = (H * m).sum(1) / m.sum(1).clamp_min(1.0)
                z = self.lat_norm(self.W_lat(torch.cat([h_cls, h_attn, h_mean], -1))).float()
                return (z, alpha) if return_attn else z


        def compute_gobs(lc: LightCurve) -> np.ndarray:
            """12-D observable scale summary (see table) from ALL clean epochs of a light curve."""
            f, e = np.asarray(lc.flux, np.float64), np.asarray(lc.fluxerr, np.float64)
            mjd, band, n = np.asarray(lc.mjd, np.float64), np.asarray(lc.band), len(lc)
            s = max(float(np.quantile(np.concatenate([np.abs(f), e]), 0.99)), 1e-3)
            fn = np.clip(f / s, -50, 50).astype(np.float32)
            g = np.zeros(12, np.float32)
            g[0], g[1] = np.log10(s), np.log10(np.median(e) + 1e-3)
            for b in range(4):
                m = band == b
                g[2 + b] = m.sum() / n
                g[6 + b] = float(fn[m].max()) if m.any() else 0.0
            g[10], g[11] = np.log1p(n), np.log1p(mjd.max() - mjd.min())
            return g
        ''',
    ),
    hint("masked softmax and LayerNorm", r'''
        * `a.masked_fill(~valid, float("-inf"))` then `torch.softmax(a, -1)`; padded positions get exactly 0 weight.
        * MeanPool must divide by the number of **valid** tokens, not by `L`.
        * After `LayerNorm` (with its learned affine), each `z` has roughly zero mean / unit variance across its 64 dims.
        * `g_obs` uses the *raw* `fluxerr` for index 1 but the *normalised* flux for indices 6–9.
    '''),
    check(r'''
        # ---- Self-check 4.1 (do not edit) ----------------------------------------------------------------
        torch.manual_seed(0)
        ap = AttentionPooling()
        Hx = torch.randn(3, 5, 128); vx = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
        pooled, alpha = ap(Hx, vx)
        assert pooled.shape == (3, 128) and alpha.shape == (3, 5)
        assert torch.allclose(alpha.sum(1), torch.ones(3)) and torch.all(alpha[~vx] == 0) and torch.allclose(pooled[2], Hx[2, 0], atol=1e-6)
        # load the fine-tuned (full-Train) checkpoint: encoder = reference, latent head = YOURS
        ft, ft_scaler, _ = load_transformer(TX / "models" / "pretrained_fulltrain.pt", DEVICE)
        sd = torch.load(TX / "models" / "pretrained_fulltrain.pt", map_location="cpu", weights_only=False)["state_dict"]
        HEAD_KEYS = ("attn_pool.", "W_lat.", "lat_norm.")
        head = LatentProjection().to(DEVICE)
        head.load_state_dict({k: v for k, v in sd.items() if k.startswith(HEAD_KEYS)})          # strict: names must match
        head.eval()
        lcs = store.get_many(A["val"].snid.iloc[:16])
        batch = to_device(collate_tokens([make_item(lc, ft_scaler) for lc in lcs]), DEVICE)
        with torch.no_grad():
            h_cls, H = ft.encode(batch)
            z_mine, a_mine = head(h_cls, H, batch["valid"], return_attn=True)
            z_ref = ft.encode_latent(batch)
        assert z_mine.shape == (16, 64) and torch.allclose(z_mine, z_ref, atol=1e-5), "your z(X) differs from the reference"
        z_file = F_saved["z"][[pos_all[int(s)] for s in A["val"].snid.iloc[:16]]]
        assert np.allclose(z_mine.cpu().numpy(), z_file, atol=1e-4), "...and from the Stage-4 saved latents"
        from decam_snia.features.tabular_features import gobs_features as reference_gobs
        for lc in lcs:
            g = compute_gobs(lc)
            assert g.shape == (12,) and g.dtype == np.float32 and np.allclose(g, reference_gobs(lc), atol=1e-5)
        print("✓ Exercise 4.1 passed!")
    '''),
    code(r'''
        # ---- Where does AttnPool look? (fine-tuned model, a well-sampled Val SN Ia) ------------------------
        k = int(np.argmax([len(lc) for lc in lcs[:8]]))
        it = make_item(lcs[k], ft_scaler)
        al = a_mine[k, : len(it["dt"])].cpu().numpy()
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for b in range(4):
            sel = it["band"] == b
            ax.scatter(it["dt"][sel], it["u"][sel, 0], s=15 + 3000 * al[sel], color=PL.BAND_COLORS[b], alpha=0.7, label="griz"[b])
        ax.set(xlim=(-80, 150), xlabel="Δt [d]", ylabel="flux / s_lc", title=f"AttnPool weight α_i (marker size) — SNID {lcs[k].snid}")
        ax.legend(); plt.show()
        print(f"max-α epoch at Δt = {it['dt'][np.argmax(al)]:.1f} d from the anchor")
    '''),

    # ------------------------------------------------------------------------------------- 4.2
    md(r'''
        ## Exercise 4.2 · Out-of-fold latents + XGBoost on `[z ‖ g_obs]`

        **The trap.** If we fine-tune the Transformer on all 356 Train objects and then train XGBoost on *their* latents,
        the latents are **memorised**: the network has already pushed each Train object to the correct side. XGBoost sees
        artificially separable data, grows sharp, over-confident trees, and its apparent Train ROC-AUC is ≈1.0 — a
        number that says nothing about unseen objects.

        **The OOF protocol.** Five copies of the SSL-pretrained Transformer were fine-tuned, copy $k$ on Train folds
        $\neq k$ (checkpoints `pretrained_fold{k}.pt`). Each Train object's latent comes from the copy that **never saw
        it**, while Val/Test objects (never seen by any copy) use the fold average:
        $$\mathbf z^{\rm OOF}_i = \mathbf z^{(k(i))}(X_i)\ \ (i \in \text{Train}),\qquad \bar{\mathbf z}(X) = \tfrac15\textstyle\sum_{k=0}^{4} \mathbf z^{(k)}(X)\ \ (X\in\text{Val/Test}).$$

        **XGBoost for small $N$** (`xgboost.XGBClassifier`): `max_depth=4, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.7, min_child_weight=5, reg_alpha=1, reg_lambda=5, n_estimators=1000, tree_method="hist",
        scale_pos_weight = N_neg/N_pos, random_state=seed, n_jobs=4`, early stopping (50 rounds) on the Val set with
        `eval_metric=["aucpr", "logloss"]`. **Pitfall:** XGBoost early-stops on the *last* metric; on 76 Val objects
        `aucpr` saturates after a handful of trees, so `logloss` must be last.

        **Shapes:** `extract_latents(...)` → `(N, 64)`; `assemble_oof_latents(fold_Z (5, N_tr, 64), folds (N_tr,))` →
        `(N_tr, 64)`; `oof_predictions(...)` → `(N_tr,)`, each entry predicted by a booster that did not train on it.
    '''),
    exercise(
        r'''
        @torch.no_grad()
        def extract_latents(encoder, head, lcs, scaler, batch_size: int = 128) -> np.ndarray:
            """z(X) for every light curve: encoder.encode(batch) -> your LatentProjection head. Returns (N, 64) numpy."""
            # for each chunk: batch = to_device(collate_tokens([make_item(lc, scaler) for lc in chunk]), DEVICE)
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement extract_latents")


        def assemble_oof_latents(fold_Z: np.ndarray, train_folds: np.ndarray) -> np.ndarray:
            """fold_Z[k, i] = latent of Train object i from fold model k -> z_oof[i] = fold_Z[train_folds[i], i]."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement assemble_oof_latents")


        def fit_xgb_head(X_tr, y_tr, X_val, y_val, seed: int = 42) -> xgb.XGBClassifier:
            """Small-N regularised XGBoost with early stopping on Val (eval_metric ends with logloss)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement fit_xgb_head")


        def oof_predictions(X_tr, y_tr, train_folds, X_val, y_val, seed: int = 42) -> np.ndarray:
            """5-fold OOF P(Ia) on Train: booster k is trained on folds != k (early-stopped on Val), predicts fold k."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement oof_predictions")
        ''',
        r'''
        @torch.no_grad()
        def extract_latents(encoder, head, lcs, scaler, batch_size: int = 128) -> np.ndarray:
            """z(X) for every light curve: encoder.encode(batch) -> your LatentProjection head. Returns (N, 64) numpy."""
            encoder.eval(); head.eval()
            out = []
            for a in range(0, len(lcs), batch_size):
                b = to_device(collate_tokens([make_item(lc, scaler) for lc in lcs[a:a + batch_size]]), DEVICE)
                h_cls, H = encoder.encode(b)
                out.append(head(h_cls, H, b["valid"]).cpu().numpy())
            return np.concatenate(out)


        def assemble_oof_latents(fold_Z: np.ndarray, train_folds: np.ndarray) -> np.ndarray:
            """fold_Z[k, i] = latent of Train object i from fold model k -> z_oof[i] = fold_Z[train_folds[i], i]."""
            return fold_Z[np.asarray(train_folds), np.arange(fold_Z.shape[1])]


        def fit_xgb_head(X_tr, y_tr, X_val, y_val, seed: int = 42) -> xgb.XGBClassifier:
            """Small-N regularised XGBoost with early stopping on Val (eval_metric ends with logloss)."""
            spw = float((np.asarray(y_tr) == 0).sum()) / max(int(np.sum(y_tr)), 1)
            m = xgb.XGBClassifier(n_estimators=1000, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                                  min_child_weight=5, reg_alpha=1.0, reg_lambda=5.0, tree_method="hist",
                                  objective="binary:logistic", eval_metric=["aucpr", "logloss"], early_stopping_rounds=50,
                                  scale_pos_weight=spw, random_state=seed, n_jobs=4)
            m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            return m


        def oof_predictions(X_tr, y_tr, train_folds, X_val, y_val, seed: int = 42) -> np.ndarray:
            """5-fold OOF P(Ia) on Train: booster k is trained on folds != k (early-stopped on Val), predicts fold k."""
            out = np.full(len(y_tr), np.nan)
            for k in np.unique(train_folds):
                tr, te = train_folds != k, train_folds == k
                out[te] = fit_xgb_head(X_tr[tr], y_tr[tr], X_val, y_val, seed).predict_proba(X_tr[te])[:, 1]
            return out
        ''',
    ),
    hint("fancy indexing and the sklearn XGBoost API", r'''
        * `fold_Z[train_folds, np.arange(N_tr)]` picks one row per object in a single NumPy expression.
        * In xgboost ≥ 2, `early_stopping_rounds` and `eval_metric` go in the **constructor**; pass
          `eval_set=[(X_val, y_val)]` to `.fit`. `predict_proba` then automatically uses the best iteration.
        * The OOF loop is 5 lines: boolean masks `train_folds != k` / `== k`.
    '''),
    check(r'''
        # ---- Self-check 4.2 (do not edit) ----------------------------------------------------------------
        K, Ntr = 5, len(folds)
        toy = np.broadcast_to(np.arange(K, dtype=float)[:, None, None], (K, Ntr, 3)).copy()
        zo = assemble_oof_latents(toy, folds)
        assert zo.shape == (Ntr, 3) and np.array_equal(zo[:, 0], folds), "each object must take the latent of the model that did NOT see it"
        # real OOF latent extraction with the five fold checkpoints + YOUR head
        lcs_by = {s: store.get_many(A[s].snid) for s in A}
        fold_Z = {s: [] for s in A}
        for k in range(K):
            path = TX / "models" / f"pretrained_fold{k}.pt"
            enc_k, sc_k, _ = load_transformer(path, DEVICE)
            sd_k = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
            head_k = LatentProjection().to(DEVICE); head_k.load_state_dict({a: b for a, b in sd_k.items() if a.startswith(HEAD_KEYS)})
            for s in A:
                fold_Z[s].append(extract_latents(enc_k, head_k, lcs_by[s], sc_k))
        fold_Z = {s: np.stack(v) for s, v in fold_Z.items()}
        Z = {"train": assemble_oof_latents(fold_Z["train"], folds), "val": fold_Z["val"].mean(0), "test": fold_Z["test"].mean(0)}
        assert Z["train"].shape == (356, 64) and np.allclose(Z["train"], L_saved["pretrained_z_oof"], atol=1e-4), "OOF latents differ from Stage 4"
        G = {s: np.stack([compute_gobs(lc) for lc in lcs_by[s]]) for s in A}
        X = {s: np.concatenate([Z[s], G[s]], 1) for s in A}
        m6 = fit_xgb_head(X["train"], y["train"], X["val"], y["val"])
        assert isinstance(m6, xgb.XGBClassifier) and m6.best_iteration >= 0
        p_oof = oof_predictions(X["train"], y["train"], folds, X["val"], y["val"])
        assert p_oof.shape == (356,) and np.isfinite(p_oof).all() and roc_auc_score(y["train"], p_oof) > 0.85
        print(f"OOF Train ROC-AUC {roc_auc_score(y['train'], p_oof):.3f} | Test ROC-AUC {roc_auc_score(y['test'], m6.predict_proba(X['test'])[:, 1]):.3f} "
              f"| trees {m6.best_iteration + 1}")
        print("✓ Exercise 4.2 passed!")
    '''),
    code(r'''
        # ---- Quantify the trap: in-sample (memorised) vs out-of-fold latents -----------------------------
        RUN_OOF_FINETUNE = False   # True re-runs scripts/train_transformer_xgb.py (~15 min GPU) and OVERWRITES artifacts/transformer_xgb
        if RUN_OOF_FINETUNE:
            import subprocess
            subprocess.run([sys.executable, str(REPO / "scripts" / "train_transformer_xgb.py")], check=True, cwd=REPO)

        Z_in = {s: F_saved["z"][[pos_all[int(i)] for i in A[s].snid]] for s in A}      # one fine-tune on ALL Train
        X_in = {s: np.concatenate([Z_in[s], G[s]], 1) for s in A}
        rows = []
        for name, XX in [("in-sample z (full-Train fine-tune)", X_in), ("OOF z (5-fold protocol)", X)]:
            mm = fit_xgb_head(XX["train"], y["train"], XX["val"], y["val"])
            po = oof_predictions(XX["train"], y["train"], folds, XX["val"], y["val"])
            sep = np.max(np.abs(XX["train"][y["train"] == 1, :64].mean(0) - XX["train"][y["train"] == 0, :64].mean(0)) / XX["train"][:, :64].std(0))
            rows.append({"latents": name, "apparent Train ROC-AUC": roc_auc_score(y["train"], mm.predict_proba(XX["train"])[:, 1]),
                         "XGB-CV on Train ROC-AUC": roc_auc_score(y["train"], po), "max |Δmean|/σ of z (Train)": sep,
                         "Test ROC-AUC": roc_auc_score(y["test"], mm.predict_proba(XX["test"])[:, 1]),
                         "Test PR-AUC": average_precision_score(y["test"], mm.predict_proba(XX["test"])[:, 1]), "trees": mm.best_iteration + 1})
        display(pd.DataFrame(rows).set_index("latents").round(3))
        al = json.loads((TX / "latent_alignment.json").read_text())["alignment"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        im = axes[0].imshow(np.array(al["pairwise_mean_cosine"]), vmin=0, vmax=1, cmap="viridis"); plt.colorbar(im, ax=axes[0])
        axes[0].set(title=f"fold-latent cosine similarity (Val)\nmean {al['mean_offdiag']:.2f}, min {al['min_offdiag']:.2f}", xlabel="fold", ylabel="fold")
        for name, XX, c in [("in-sample", X_in, "#e63946"), ("OOF", X, "#2a9d8f")]:
            axes[1].hist(XX["train"][:, int(np.argmax(np.abs(XX["train"][y["train"] == 1, :64].mean(0) - XX["train"][y["train"] == 0, :64].mean(0))))],
                         bins=30, alpha=0.5, color=c, label=name)
        axes[1].set(title="most class-separating latent dim (Train)", xlabel="z value"); axes[1].legend()
        plt.tight_layout(); plt.show()
    '''),

    # ------------------------------------------------------------------------------------- 4.3
    md(r'''
        ## Exercise 4.3 · Cosmology metrics from scratch: purity @ efficiency, ECE, Brier, bootstrap CIs

        A Hubble diagram tolerates only a few % contamination, so the operating point matters more than ROC-AUC.
        With threshold $\tau$: efficiency $\varepsilon(\tau) = \mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$ (recall) and
        purity $\mathcal P(\tau) = \mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$ (precision). We report the **interpolated** purity
        $$\mathcal P@\varepsilon^\star = \max_{\tau:\ \varepsilon(\tau)\ \ge\ \varepsilon^\star} \mathcal P(\tau)\qquad(\varepsilon^\star = 0.90),$$
        scanning every distinct predicted probability as a threshold (`p >= τ` ⇒ predicted Ia).

        **Calibration.** Brier $= \frac1N\sum_i (p_i - y_i)^2$. The 10-bin expected calibration error uses bins
        $(b/10, (b+1)/10]$ (with $p = 0$ in the first bin):
        $$\mathrm{ECE} = \sum_{b=0}^{9} \frac{n_b}{N}\,\big|\,\bar y_b - \bar p_b\,\big| .$$

        **Uncertainty on $N=76$.** Stratified percentile bootstrap: resample positives and negatives *separately*
        (with replacement, keeping their counts), recompute the metric, take the 2.5 / 97.5 percentiles of 1,000 draws
        (`np.random.default_rng(seed)`; skip `NaN` draws with `np.nanpercentile`).
        **Pitfall:** drop non-finite probabilities first (DES `PROB_SNN` is missing for 1 Test object).
    '''),
    exercise(
        r'''
        def _finite(y_true, y_prob):
            y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, np.float64)
            k = np.isfinite(y_prob)
            return y_true[k], y_prob[k]


        def purity_at_efficiency(y_true, y_prob, target_eff: float = 0.90) -> float:
            """max purity over thresholds whose efficiency >= target_eff (NaN if there are no positives)."""
            # Step 1: drop non-finite; for each distinct threshold tau (np.unique(y_prob)): pred = y_prob >= tau
            # Step 2: eff = TP / P, pur = TP / (TP + FP); keep pur where eff >= target_eff - 1e-12; return the max
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement purity_at_efficiency")


        def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
            """10-bin ECE with (lo, hi] bins: idx = clip(searchsorted(edges, p, 'left') - 1, 0, n_bins - 1)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement expected_calibration_error")


        def brier_score(y_true, y_prob) -> float:
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement brier_score")


        def bootstrap_ci(metric_fn, y_true, y_prob, n_boot: int = 1000, ci: float = 0.95, seed: int = 42):
            """Stratified percentile bootstrap -> (lo, hi)."""
            # rng = default_rng(seed); pos/neg index arrays; each draw: concatenate(rng.choice(pos, len(pos)), rng.choice(neg, len(neg)))
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement bootstrap_ci")
        ''',
        r'''
        def _finite(y_true, y_prob):
            y_true, y_prob = np.asarray(y_true).astype(int), np.asarray(y_prob, np.float64)
            k = np.isfinite(y_prob)
            return y_true[k], y_prob[k]


        def purity_at_efficiency(y_true, y_prob, target_eff: float = 0.90) -> float:
            """max purity over thresholds whose efficiency >= target_eff (NaN if there are no positives)."""
            y, p = _finite(y_true, y_prob)
            P = y.sum()
            if P == 0:
                return float("nan")
            taus = np.unique(p)                                       # ascending
            pred = p[None, :] >= taus[:, None]                        # (T, N)
            tp = (pred & (y == 1)).sum(1)
            fp = (pred & (y == 0)).sum(1)
            eff, pur = tp / P, tp / np.maximum(tp + fp, 1)
            ok = eff >= target_eff - 1e-12
            return float(pur[ok].max()) if ok.any() else float("nan")


        def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
            y, p = _finite(y_true, y_prob)
            edges = np.linspace(0, 1, n_bins + 1)
            idx = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, n_bins - 1)
            ece = 0.0
            for b in range(n_bins):
                m = idx == b
                if m.any():
                    ece += m.sum() / len(p) * abs(y[m].mean() - p[m].mean())
            return float(ece)


        def brier_score(y_true, y_prob) -> float:
            y, p = _finite(y_true, y_prob)
            return float(np.mean((p - y) ** 2))


        def bootstrap_ci(metric_fn, y_true, y_prob, n_boot: int = 1000, ci: float = 0.95, seed: int = 42):
            """Stratified percentile bootstrap -> (lo, hi)."""
            y, p = _finite(y_true, y_prob)
            rng = np.random.default_rng(seed)
            pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            vals = []
            for _ in range(n_boot):
                idx = np.concatenate([rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True)])
                vals.append(metric_fn(y[idx], p[idx]))
            lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100
            return float(np.nanpercentile(vals, lo)), float(np.nanpercentile(vals, hi))
        ''',
    ),
    hint("vectorised thresholds and binning", r'''
        * A `(n_thresholds, N)` boolean matrix `p[None, :] >= taus[:, None]` gives TP/FP for all thresholds at once.
        * Purity is undefined when nothing is selected — but then efficiency is 0, so those thresholds never qualify.
        * `np.searchsorted(edges, p, side="left") - 1` implements the `(lo, hi]` convention; clip to `[0, n_bins-1]`.
        * The self-check compares against `decam_snia.evaluation.metrics` (the project's reference) to 1e-9.
    '''),
    check(r'''
        # ---- Self-check 4.3 (do not edit) ----------------------------------------------------------------
        from decam_snia.evaluation import metrics as REF
        yt = np.array([0, 0, 1, 1, 1, 1, 0, 1, 1, 1]); pt = np.array([0.1, 0.4, 0.35, 0.8, 0.9, 0.65, 0.7, 0.2, 0.95, 0.5])
        assert purity_at_efficiency(yt, yt.astype(float)) == 1.0 and np.isnan(purity_at_efficiency(np.zeros(4), np.ones(4)))
        assert np.isclose(purity_at_efficiency(yt, np.full(10, 0.5)), yt.mean()), "a constant score selects everything"
        assert expected_calibration_error(np.array([0, 1, 1, 1]), np.array([0.75, 0.75, 0.75, 0.75])) == 0.0
        preds = {k: pd.read_parquet(P.artifacts / "predictions" / f"{k}.parquet").set_index("snid").reindex(A["test"].snid).p_ia.to_numpy()
                 for k in ["snn_baseline_trackA", "tfx_pretrained_xgb", "tab_xgb"]}
        preds["DES PROB_SNN"] = A["test"].prob_snn_main.to_numpy(np.float64)
        preds["toy"] = None
        for name, p in preds.items():
            yy, pp = (yt, pt) if p is None else (y["test"], p)
            for eff in (0.90, 0.95):
                assert np.isclose(purity_at_efficiency(yy, pp, eff), REF.purity_at_efficiency(yy, pp, eff), atol=1e-9), (name, eff)
            assert np.isclose(expected_calibration_error(yy, pp), REF.ece(yy, pp), atol=1e-9), name
            assert np.isclose(brier_score(yy, pp), REF.brier(yy, pp), atol=1e-12), name
        auc = lambda a, b: roc_auc_score(a, b)
        lo, hi = bootstrap_ci(auc, y["test"], preds["tfx_pretrained_xgb"])
        rlo, rhi = REF.bootstrap_ci(y["test"], preds["tfx_pretrained_xgb"], metrics=("roc_auc",))["roc_auc"]
        assert lo < roc_auc_score(y["test"], preds["tfx_pretrained_xgb"]) <= hi and abs(lo - rlo) < 0.03 and abs(hi - rhi) < 0.03
        print(f"M6 Test ROC-AUC 95% CI: yours [{lo:.3f}, {hi:.3f}] vs reference [{rlo:.3f}, {rhi:.3f}]")
        print("✓ Exercise 4.3 passed!")
    '''),

    # ------------------------------------------------------------------------------------- 4.4
    md(r'''
        ## Exercise 4.4 · Exact TreeSHAP and the full benchmark

        **TreeSHAP** (Lundberg et al. 2020) gives *exact* Shapley values for tree ensembles: for each object,
        $\phi_{ij}$ is feature $j$'s contribution to the log-odds margin, and the attributions are **additive**:
        $$\sum_{j=1}^{D} \phi_{ij} + \phi_{i,0} = \mathrm{margin}_i = \log\frac{P(\mathrm{Ia}\mid X_i)}{1 - P(\mathrm{Ia}\mid X_i)} .$$
        XGBoost computes it natively: `booster.predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, best_iteration + 1))`
        → `(N, D + 1)`, last column = bias $\phi_0$. **Pitfall:** use the same `iteration_range` as `predict_proba`
        (the early-stopped number of trees), otherwise additivity fails.

        **Benchmark.** `benchmark_table` takes `{model name: (p_test, p_oof_or_None)}` and returns one row per model with
        `n, roc_auc, roc_auc_lo, roc_auc_hi, pr_auc, purity_at_eff90, purity_at_eff95, brier, ece, oof_roc_auc` —
        computed with **your** 4.3 functions (ROC/PR-AUC via `sklearn`, bootstrap CI on ROC-AUC). You will then compare
        the 7 controlled models with DES's official `PROB_SNN` on the locked Test set, on shallow vs deep fields, and as
        a function of light-curve completeness (causal early-epoch truncation, from `artifacts/benchmarks/early_epoch.csv`).
    '''),
    exercise(
        r'''
        def treeshap_attributions(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
            """Exact TreeSHAP (N, D+1) in log-odds space using the early-stopped number of trees."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement treeshap_attributions")


        def benchmark_table(preds: dict, y_test: np.ndarray, y_oof: np.ndarray, n_boot: int = 1000) -> pd.DataFrame:
            """preds = {name: (p_test, p_oof or None)} -> DataFrame indexed by name (columns listed above)."""
            # for each model: drop non-finite p_test, compute every metric; oof_roc_auc = NaN when p_oof is None
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement benchmark_table")
        ''',
        r'''
        def treeshap_attributions(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
            """Exact TreeSHAP (N, D+1) in log-odds space using the early-stopped number of trees."""
            return model.get_booster().predict(xgb.DMatrix(np.asarray(X, np.float32)), pred_contribs=True,
                                               iteration_range=(0, model.best_iteration + 1))


        def benchmark_table(preds: dict, y_test: np.ndarray, y_oof: np.ndarray, n_boot: int = 1000) -> pd.DataFrame:
            """preds = {name: (p_test, p_oof or None)} -> DataFrame indexed by name (columns listed above)."""
            rows = {}
            for name, (pt, po) in preds.items():
                yy, pp = _finite(y_test, pt)
                lo, hi = bootstrap_ci(roc_auc_score, yy, pp, n_boot=n_boot)
                rows[name] = {"n": len(yy), "roc_auc": roc_auc_score(yy, pp), "roc_auc_lo": lo, "roc_auc_hi": hi,
                              "pr_auc": average_precision_score(yy, pp),
                              "purity_at_eff90": purity_at_efficiency(yy, pp, 0.90), "purity_at_eff95": purity_at_efficiency(yy, pp, 0.95),
                              "brier": brier_score(yy, pp), "ece": expected_calibration_error(yy, pp),
                              "oof_roc_auc": roc_auc_score(y_oof, po) if po is not None else np.nan}
            return pd.DataFrame(rows).T
        ''',
    ),
    hint("booster access and DataFrame assembly", r'''
        * `model.get_booster()` returns the underlying `xgb.Booster`; `model.best_iteration` is 0-based.
        * Verify additivity yourself: `np.abs(sv.sum(1) - model.predict(X, output_margin=True)).max()` should be ~1e-6.
        * Build a dict of dicts and `pd.DataFrame(rows).T` — one row per model.
    '''),
    check(r'''
        # ---- Self-check 4.4 (do not edit) ----------------------------------------------------------------
        sv = treeshap_attributions(m6, X["test"])
        margin = m6.predict(X["test"], output_margin=True)
        assert sv.shape == (76, 64 + 12 + 1) and np.abs(sv.sum(1) - margin).max() < 1e-3, "TreeSHAP must be additive"
        MODELS = {"M1 SNN Baseline": "snn_baseline_trackA", "M2 SNN MC-Dropout": "snn_mcdropout_trackA", "M3 SNN BBB": "snn_bbb_trackA",
                  "M4 Scratch TF + XGB": "tfx_scratch_xgb", "M5 Pretrained TF + Linear": "tfx_pretrained_linear",
                  "M6 Pretrained TF + XGB": "tfx_pretrained_xgb", "M7 Tabular XGB": "tab_xgb"}
        bench_preds = {}
        for name, key in MODELS.items():
            d = pd.read_parquet(P.artifacts / "predictions" / f"{key}.parquet").set_index("snid")
            bench_preds[name] = (d.reindex(A["test"].snid).p_ia.to_numpy(), d.reindex(A["train"].snid).p_oof.to_numpy())
        bench_preds["M6 (YOUR XGBoost, this notebook)"] = (m6.predict_proba(X["test"])[:, 1], p_oof)
        bench_preds["DES SuperNNova PROB_SNN (host-z)"] = (A["test"].prob_snn_main.to_numpy(np.float64), None)
        bench = benchmark_table(bench_preds, y["test"], y["train"])
        assert len(bench) == 9 and {"roc_auc", "roc_auc_lo", "purity_at_eff90", "ece", "oof_roc_auc"} <= set(bench.columns)
        for name, key in MODELS.items():
            for col in ("roc_auc", "pr_auc", "purity_at_eff90", "brier", "ece"):
                assert np.isclose(bench.loc[name, col], summary.loc[key, f"test_{col}"], atol=1e-6), (name, col)
            assert np.isclose(bench.loc[name, "oof_roc_auc"], summary.loc[key, "oof_roc_auc"], atol=1e-6), name
        assert bench.loc["DES SuperNNova PROB_SNN (host-z)", "n"] == 75
        print("✓ Exercise 4.4 passed!")
    '''),
    code(r'''
        # ---- TreeSHAP: what does XGBoost rely on? ----------------------------------------------------------
        names = [f"z_{i}" for i in range(64)] + ["log10_scale", "log10_med_err", "frac_obs_g", "frac_obs_r", "frac_obs_i", "frac_obs_z",
                                                 "peak_fnorm_g", "peak_fnorm_r", "peak_fnorm_i", "peak_fnorm_z", "log1p_nobs", "log1p_baseline_days"]
        imp = np.abs(sv[:, :-1]).mean(0)
        print(f"SHAP additivity max |Σφ - margin| = {np.abs(sv.sum(1) - margin).max():.2e} | share of |SHAP| in z: "
              f"{imp[:64].sum() / imp.sum():.2f}, in g_obs: {imp[64:].sum() / imp.sum():.2f}")
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        PL.plot_shap_bar(sv, names, 20, ax=axes[0]); PL.plot_shap_beeswarm(sv, X["test"], names, 15, ax=axes[1])
        plt.tight_layout(); plt.show()
        display(bench.drop(columns="n").astype(float).round(3))
    '''),
    code(r'''
        # ---- The full comparison: ROC / PR, forest plot with YOUR bootstrap CIs, reliability -------------
        show = {k: v[0] for k, v in bench_preds.items() if "YOUR" not in k}
        PL.plot_roc_pr(y["test"], show, title_suffix=" — Track A Test (n=76)"); plt.show()
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
        bt = bench.drop("M6 (YOUR XGBoost, this notebook)").astype(float).sort_values("roc_auc")
        axes[0].errorbar(bt.roc_auc, range(len(bt)), xerr=[bt.roc_auc - bt.roc_auc_lo, bt.roc_auc_hi - bt.roc_auc], fmt="o", capsize=3)
        axes[0].set_yticks(range(len(bt))); axes[0].set_yticklabels(bt.index, fontsize=8)
        axes[0].set(xlabel="Test ROC-AUC [95% stratified bootstrap CI]", title="7 models + DES on 76 Test objects (marginal CIs)")
        PL.plot_reliability(y["test"], {k: show[k] for k in ["M1 SNN Baseline", "M3 SNN BBB", "M6 Pretrained TF + XGB",
                                                              "M7 Tabular XGB", "DES SuperNNova PROB_SNN (host-z)"]}, ax=axes[1])
        plt.tight_layout(); plt.show()

        # Paired stratified bootstrap ΔROC-AUC on common SNIDs (the right test for comparing models on the same sample!)
        from decam_snia.evaluation.metrics import paired_bootstrap_delta_auc
        p_paired = pd.read_parquet(P.artifacts / "predictions" / "tfx_pretrained_xgb_paired.parquet").set_index("snid")
        pair_map = dict(bench_preds)
        pair_map["M6_paired (strictly decoupled)"] = (
            p_paired.reindex(A["test"].snid).p_ia.to_numpy(),
            p_paired.reindex(A["train"].snid).p_oof.to_numpy(),
        )
        pairs = [("M6 Pretrained TF + XGB", "M1 SNN Baseline"), ("M6_paired (strictly decoupled)", "M1 SNN Baseline"),
                 ("M6 Pretrained TF + XGB", "M4 Scratch TF + XGB"), ("M6 Pretrained TF + XGB", "M5 Pretrained TF + Linear"),
                 ("M6 Pretrained TF + XGB", "M7 Tabular XGB"), ("M6 Pretrained TF + XGB", "DES SuperNNova PROB_SNN (host-z)")]
        delta_rows = []
        for a, b in pairs:
            pa_t, pa_o = pair_map[a]
            pb_t, pb_o = pair_map[b]
            dt = paired_bootstrap_delta_auc(y["test"], pa_t, pb_t, n_boot=2000, seed=42)
            do = paired_bootstrap_delta_auc(y["train"], pa_o, pb_o, n_boot=2000, seed=42) if (pa_o is not None and pb_o is not None) else None
            delta_rows.append({
                "comparison": f"{a} - {b}",
                "Test n": dt["n"], "Test ΔAUC": dt["delta"], "Test 95% CI": f"[{dt['lo']:+.3f}, {dt['hi']:+.3f}]",
                "OOF ΔAUC": np.nan if do is None else do["delta"],
                "OOF 95% CI": "—" if do is None else f"[{do['lo']:+.3f}, {do['hi']:+.3f}]",
            })
        print("Paired stratified bootstrap ΔROC-AUC (CI > 0 => statistically significant gain):")
        display(pd.DataFrame(delta_rows).set_index("comparison").round(3))
    '''),
    code(r'''
        # ---- Shallow vs deep fields, causal early-epoch curves, and the 59 SNIa? objects ------------------
        tier = A["test"].field_tier.to_numpy()
        strat = pd.DataFrame({name: {t: roc_auc_score(*_finite(y["test"][tier == t], p[tier == t])) for t in ["shallow", "deep"]}
                              for name, (p, _) in bench_preds.items() if "YOUR" not in name}).T
        ee = pd.read_csv(B / "early_epoch.csv")
        fig, axes = plt.subplots(1, 3, figsize=(19, 4.4), gridspec_kw={"width_ratios": [1.3, 1, 1]})
        strat.plot.barh(ax=axes[0], color=["#e76f51", "#264653"])
        axes[0].set(xlim=(0.5, 1.0), xlabel="Test ROC-AUC", title=f"shallow (n={(tier == 'shallow').sum()}) vs deep (n={(tier == 'deep').sum()}) fields")
        axes[0].legend(loc="lower right", fontsize=8, framealpha=0.92)
        for ax, mode, xl in [(axes[1], "anchor", "days after first detection (causal)"), (axes[2], "peak", "days relative to peak")]:
            for mname, g in ee[ee["mode"] == mode].groupby("model", sort=False):
                ax.plot(g.delta_days, g.roc_auc, "o-", label=mname)
            ax.set(xlabel=xl, ylabel="Test ROC-AUC", title=f"early-epoch truncation ({mode})", ylim=(0.6, 1.0))
        axes[2].legend(fontsize=7)
        plt.tight_layout(); plt.show()
        display(strat.round(3))
        amb = cat[(cat.sntype == 101) & cat.has_valid_lc]
        p6_amb = pd.read_parquet(P.artifacts / "predictions" / "tfx_pretrained_xgb.parquet").set_index("snid").reindex(amb.snid).p_ia
        print(f"59 'SNIa?' objects (excluded from truth, Ex 1.3): M6 says P(Ia)>0.5 for {np.mean(p6_amb > 0.5):.0%}, "
              f"DES PROB_SNN for {np.mean(amb.prob_snn_main.dropna() > 0.5):.0%}")
    '''),
    md(r'''
        ## Beyond M1–M7: the Round 1–4 GP-Grid models (M8–M11) in `artifacts/benchmarks/summary.csv`

        After this course's seven controlled models, four rounds of strict fold-decoupled CV
        (`scripts/run_round1.py` … `run_round4.py`, log in `docs/ITERATION_LOG.md`) produced the flagship models
        **M8–M11**. Every fit is audited by `FitAudit` (zero Val/Test/held-out-fold SNIDs in any fit), and the
        Track A Val/Test split never changes. The new ingredients are a 2-D Matérn-3/2 Gaussian process
        in (time, wavelength). It is cached on a `[10, 65]` grid (−34 to +94 d), cropped to a `[10, 61]` window (−30 to +90 d), and expanded to 21 channels
        (μ, σ, colours, dμ/dt, certainty). Three neural architectures read that grid (`GPResNet1D_21ch`,
        `GPPatchTransformer`, `GPBiGRUAttn`). Each is pre-trained on SNANA sims with 8 sim-truth auxiliary
        targets (redshift, 4 absolute peak magnitudes, $A_V$, SALT $x_1$, $c$) and then fine-tuned on the
        356 real Train objects. These are blended with sim-informed
        5-class GBDTs.

        Read the selection provenance before comparing numbers. **M8, M9, M11** are the *pre-registered* winners
        of `argmax S = (356·OOF + 76·Val)/432` in their round and regime, frozen before that round's single Test
        evaluation. **M10** is the R4 `phot_all` ensemble with the highest **Val** AUC (the pure 3-architecture
        GP-neural blend). It is *not* an S-winner, and it was promoted to a headline slot after R4 Test had
        been seen. Treat its Test number as optimistic. Only the paired ΔAUC against DES `PROB_SNN` on the
        same objects tells you whether a gap is significant.
    '''),
    code(r'''
        # ---- Provided: M1–M11 + DES from the benchmark table (no new training) ----------------------------
        S11 = pd.read_csv(B / "summary.csv")
        h11 = S11[S11.model_num.notna()].sort_values("model_num").copy()
        h11.index = [f"M{int(n)} {m}" for n, m in zip(h11.model_num, h11.model)]
        assert h11.model_num.astype(int).tolist() == list(range(1, 12)), "run scripts/run_benchmarks.py first"
        for name, key in MODELS.items():                          # M1–M7 rows = what YOUR benchmark_table reproduced
            assert np.isclose(bench.loc[name, "roc_auc"], h11.set_index("key").loc[key, "test_roc_auc"], atol=1e-6)
        des = S11[S11.key == "prob_snn_main"].iloc[0]
        cols = ["oof_roc_auc", "val_roc_auc", "test_roc_auc", "test_roc_auc_lo", "test_roc_auc_hi", "test_pr_auc",
                "test_dauc_vs_snn_main", "test_dauc_vs_snn_main_lo", "test_dauc_vs_snn_main_hi"]
        with pd.option_context("display.precision", 4):
            display(h11[cols].round(4))
        print(f"DES PROB_SNN (sim-trained, host-z): Val {des.val_roc_auc:.4f} | Test {des.test_roc_auc:.4f} "
              f"(coverage {des.test_coverage})")

        fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))
        yy = np.arange(len(h11))[::-1]
        colors = ["#8d99ae" if n <= 7 else "#e76f51" for n in h11.model_num]
        for ax, (c, lo, hi, xl) in zip(axes, [("test_roc_auc", "test_roc_auc_lo", "test_roc_auc_hi", "Test ROC-AUC [95% bootstrap CI]"),
                                              ("test_dauc_vs_snn_main", "test_dauc_vs_snn_main_lo", "test_dauc_vs_snn_main_hi",
                                               "paired ΔROC-AUC vs DES PROB_SNN on n=75 [95% CI]")]):
            ax.errorbar(h11[c], yy, xerr=[h11[c] - h11[lo], h11[hi] - h11[c]], fmt="none", ecolor="#adb5bd", capsize=3)
            ax.scatter(h11[c], yy, c=colors, zorder=3, s=40)
            ax.set_yticks(yy); ax.set_yticklabels(h11.index, fontsize=8); ax.set_xlabel(xl)
        axes[0].axvline(des.test_roc_auc, color="#264653", ls="--", lw=1, label=f"DES PROB_SNN {des.test_roc_auc:.3f}")
        axes[0].axvline(0.99, color="#e76f51", ls=":", lw=1, label="0.99"); axes[0].legend(fontsize=8, loc="lower left")
        axes[0].set_title("M1–M7 (grey, this course) vs M8–M11 (orange, Rounds 3–4)")
        axes[1].axvline(0, color="k", lw=0.8); axes[1].set_title("CI excludes 0 ⇒ significant difference from DES")
        plt.tight_layout(); plt.show()
        gp = h11[h11.model_num >= 8]
        print(f"M8–M11 Test ROC-AUC: {gp.test_roc_auc.min():.4f}–{gp.test_roc_auc.max():.4f}; > 0.99: "
              f"{gp.index[gp.test_roc_auc > 0.99].tolist()}; best of M1–M7: {h11[h11.model_num <= 7].test_roc_auc.max():.4f}")
        print("CI of ΔAUC vs DES includes 0 for:", [m for m, r in gp.iterrows() if r.test_dauc_vs_snn_main_lo <= 0])
    '''),
    md(r'''
        ## Reflection — the four instructor feedback items (answer each in 3–5 sentences, citing numbers from above)

        1. **Observed vs simulated data.** Where exactly were observed and simulated light curves used for pretraining,
           training, validation and testing across Notebooks 01–04?
        2. **Why masked-Transformer pretraining + XGBoost extends SuperNNova.** Use the OOF numbers: SSL-pretrained vs
           scratch Transformer, vs the SuperNNova recreation, and XGBoost vs the linear head.
        3. **What exactly is the latent vector $\mathbf z(X)$?** Write its definition and explain why the Train latents
           fed to XGBoost must be out-of-fold (use your in-sample vs OOF table).
        4. **Benchmarks and metrics.** Which models are statistically distinguishable on 76 Test objects? What do
           purity@90% efficiency, ECE, the deep-field breakdown and the early-epoch curves add beyond ROC-AUC?
    ''', solution=r'''
        ## Reflection — model answers (numbers from this notebook / `artifacts/benchmarks/summary.csv`)

        1. **Observed vs simulated.** Everything headline is *observed* DES-SN5YR data: SSL pretraining on 12,373 real
           Train light curves (labels ignored; 1,417 held out for SSL early stopping), supervised Track A on 356 real
           spectroscopic Train objects, model selection/threshold/calibration on 76 Val, and final evaluation on the
           locked 76-object Test set. The 8,944 SNANA *simulations* appear only in the sim→real experiment of NB02
           (sim-trained SNN scored on real Test) and the sim-vs-real plots of NB01 — never in real Val/Test.
        2. **Extension of SuperNNova.** With identical fine-tuning and the same XGBoost head, starting from the SSL
           checkpoint lifts OOF ROC-AUC from 0.896 (scratch) to 0.956 (0.949 for the strictly fold-decoupled paired
           ensemble); the SuperNNova BiGRU trained on the same 356 objects reaches 0.851 OOF. SSL is the dominant
           ingredient. XGBoost vs the linear head is a tie (0.956 vs 0.954 OOF); its value is TreeSHAP
           interpretability, native NaN handling and easy fusion of `g_obs`.
        3. **Latent.** $\mathbf z(X) = \mathrm{LN}(W_{\rm lat}[\mathbf h_{\rm CLS} \| \mathrm{AttnPool}(\mathbf H) \| \mathrm{MeanPool}(\mathbf H)] + \mathbf b)\in\mathbb R^{64}$
           (your `LatentProjection`, reproducing the saved latents to 1e-4). In-sample latents from a model fine-tuned
           on all Train objects give apparent Train ROC-AUC ≈ 1.0 and an inflated XGB-CV score, whereas OOF latents
           avoid memorizing per-object representations and produce less over-fit trees. Note a subtle second-order
           coupling: in the aligned `oof_xgb` (0.956 OOF), other folds' embeddings come from Transformers trained with
           fold $k$, whereas the paired 5-fold ensemble (`tfx_pretrained_xgb_paired`, 0.949 OOF, 0.976 Test, Brier 0.049)
           holds fold $k$ out from *both* stages end-to-end (and frozen SSL + XGB scores 0.944 OOF with zero drift).
        4. **Benchmarks.** Never judge differences by marginal CI overlap alone—use **paired bootstrap ΔROC-AUC** on the
           same Test objects (`n=76`): M6 beats SuperNNova M1 by **+0.061 [+0.018, +0.117]** on Test (**+0.105 [+0.058,
           +0.152]** OOF; paired ensemble **+0.057 [+0.006, +0.116]** Test), and beats Scratch M4 significantly on OOF
           (**+0.060 [+0.032, +0.092]**). Meanwhile M6 is statistically indistinguishable from M5 (Δ=0.000), Tabular M7
           (Test Δ=+0.017 [−0.010, +0.050], OOF −0.007), and DES `PROB_SNN` (Test Δ=−0.004 [−0.039, +0.029] on n=75), so
           we claim parity with M7/DES. Purity@90% efficiency (0.980) tracks cosmology contamination; ECE/Brier reveal
           BBB under-confidence; deep fields (n=18) show where RNNs drop sharply; early-epoch curves track performance
           as light accumulates after trigger (and M6 retains 0.979 on the `n=72` strict non-`?` spectroscopic subset).
           **M8–M11** (Rounds 3–4; GP-grid neural + sim-informed GBDTs) reach Test ROC-AUC 0.989–0.993 with
           OOF ≥ 0.993. That is a clear gain over M1–M7, which reach ≤ 0.980 Test and ≤ 0.963 OOF. Against DES
           `PROB_SNN` (0.984 Test, host-z, trained on far more simulations), every paired ΔAUC is positive. Every
           95% CI still includes 0, so on 75 objects the honest claim is *parity-or-better with DES*, not
           superiority. M10 was promoted after its Test score was seen, so its number is optimistic.
    '''),
]
