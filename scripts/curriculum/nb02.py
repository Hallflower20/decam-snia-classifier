"""Notebook 02 — SuperNNova recreation (Exercises 2.1–2.4)."""

from curriculum.builder import check, code, exercise, header, hint, md, setup_cell

STUDENT_NAME = "02_supernnova_recreation.ipynb"
SOLUTION_NAME = "02_supernnova_recreation_solution.ipynb"

INTRO = r'''
**Estimated time:** 3–4 h · **Compute:** every training run here takes < 1 min on a GPU and a few minutes on a
CPU laptop (only 356 labelled light curves!). Pretrained checkpoints in `artifacts/supernnova/models/` are provided
as a bridge.

SuperNNova (Möller & de Boissière 2020) is the recurrent classifier DES used to build its photometric SN Ia
cosmology sample. You will rebuild its three flavours **from scratch in `torch.nn`** and train them on *real*
spectroscopically-typed DES light curves (Track A: 356 Train / 76 Val / 76 Test):

| Exercise | You implement | Key idea |
|---|---|---|
| **2.1** | Nightly multi-band pivoting → 13-D step tensor | Irregular `griz` epochs → regular RNN steps |
| **2.2** | `SuperNNovaBaselineRNN` + training / prediction loop | 2-layer BiGRU → masked mean-pool → linear |
| **2.3** | `LockedDropout` + `predict_mc_dropout` (T = 50) | Variational dropout ⇒ predictive entropy & BALD MI |
| **2.4** | `BayesLinear` + tempered ELBO + calibration | Bayes-by-Backprop weight posteriors; ECE / Brier vs DES `PROB_SNN` |

Fill in every `# === YOUR CODE HERE ===`, run the self-check until it prints `✓ Exercise X.Y passed!`.
'''

CELLS = [
    header(
        "# 02 · Reproducing SuperNNova on Real DES Light Curves — *Student Assignment*\n\n" + INTRO,
        "# 02 · Reproducing SuperNNova on Real DES Light Curves — **Answer Key / Reference Solution**\n\n"
        "> **Answer Key / Reference Solution**, aligned 1-to-1 with `notebooks/02_supernnova_recreation.ipynb`. "
        "Students: attempt the assignment first.\n\n" + INTRO,
    ),
    setup_cell(r'''
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
        from decam_snia.evaluation.metrics import binary_metrics   # provided metric helper (you write your own in NB04)
    '''),
    code(r'''
        # ---- Provided: Track A frames (pure spectroscopic truth) -------------------------------------------
        cat = pd.read_parquet(P.catalog)
        store = LightCurveStore.from_path(P.cache)
        spec = cat.has_valid_lc & (cat.is_spec_ia | cat.is_spec_non_ia)
        A = {s: cat[spec & (cat.split == s)].assign(y=lambda d: d.is_spec_ia.astype(int)).reset_index(drop=True)
             for s in ["train", "val", "test"]}
        y = {s: A[s].y.to_numpy() for s in A}
        print({s: f"{y[s].sum()} Ia / {len(y[s])}" for s in y})
        CKPT = P.artifacts / "supernnova" / "models"
        OFFICIAL_DT = torch.load(CKPT / "snn_baseline_trackA.pt", map_location="cpu", weights_only=False)["featurizer"]["dt"]
        print("official Train-fit log(Δt) scaler:", {k: round(v, 4) for k, v in OFFICIAL_DT.items() if k != "fitted"})
    '''),

    # ------------------------------------------------------------------------------------- 2.1
    md(r'''
        ## Exercise 2.1 · Nightly multi-band pivoting → the 13-D step tensor

        DECam observes `g, r, i, z` within minutes of each other on a given night. SuperNNova groups chronologically
        sorted epochs into **steps**: an epoch starts a new step when it is more than $\Delta t = 0.1$ d after the
        *first* epoch of the current step. Within a step each band keeps at most one measurement — if a band was
        observed twice, keep the one with the **smallest `FLUXCALERR`** (tie-break). The step time is the mean MJD of
        all epochs in the step. Each step $k$ becomes

        $$\mathbf x_k = \big[\,\tilde f_g, \tilde f_r, \tilde f_i, \tilde f_z,\;\tilde\sigma_g, \tilde\sigma_r, \tilde\sigma_i, \tilde\sigma_z,\;\ell_k,\;o_g, o_r, o_i, o_z\,\big] \in \mathbb R^{13},$$

        * $\tilde f, \tilde\sigma$: `cosmo_quantile` scaling (Exercise 1.2) with $s_{\rm lc}$ computed over the
          **observed** step values only: $s = \max(Q_{0.99}(|F_{o=1}| \cup E_{o=1}), 10^{-3})$, then
          $\tilde f = \mathrm{clip}(F/s, \pm 50)$, $\tilde\sigma = \mathrm{clip}(E/s, 10^{-6}, 50)$, and both set to $0$
          where the band is unobserved (**no forward-carry** across gaps — the mask $o_b$ tells the RNN).
        * $\ell_k = \big(\ln(\Delta t_k + 10^{-5}) - \mu\big)/\sigma$ with $\Delta t_1 = 0$, $\Delta t_k = t_k - t_{k-1}$,
          and $(\mu, \sigma)$ fit on **Train only** (no Val/Test statistics may leak into preprocessing).
        * If $S >$ `max_steps = 128` (rare for DES — longest is 83 — but common for LSST), keep a window of 128 steps centred on the step containing the brightest
          observed flux: start $a = \mathrm{clip}(k^\star - 64,\, 0,\, S - 128)$. Crop **before** scaling.

        **Shapes:** `pivot_nightly` → `t (S,)`, `F, E, O (S, 4)`; `featurize_lc` → `float32 (min(S,128), 13)`.
        **Pitfall:** negative fluxes are valid — your features must be finite for every light curve.
    '''),
    exercise(
        r'''
        N_BANDS, D_STEP = 4, 13


        def pivot_nightly(mjd, band, flux, fluxerr, window: float = 0.1):
            """Group epochs into visits of width <= window days -> (t [S], F [S,4], E [S,4], O [S,4])."""
            # Step 1: sort by mjd (np.argsort(..., kind="mergesort")) and reorder all four arrays.
            # Step 2: walk through the epochs; start a new step when mjd[j] - mjd_of_step_start > window.
            # Step 3: for each (step, band) keep the epoch with the smallest fluxerr -> F, E, and O = 1.
            # Step 4: t[k] = mean MJD of ALL epochs in step k.
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement pivot_nightly")


        def featurize_lc(lc: LightCurve, dt_mu: float, dt_sigma: float, max_steps: int = 128) -> np.ndarray:
            """LightCurve -> float32 [S, 13] = [f_griz, err_griz, log_dt, obs_griz]."""
            # Step 1: t, F, E, O = pivot_nightly(...)
            # Step 2: crop to max_steps around the brightest observed step (see markdown).
            # Step 3: s = cosmo_quantile scale over observed (O > 0) values of |F| and E; scale + clip; zero where O == 0.
            # Step 4: dt = [0, diff(t)]; log_dt = (ln(dt + 1e-5) - dt_mu) / dt_sigma
            # Step 5: concatenate -> [S, 13] float32; assert np.isfinite(...).all()
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement featurize_lc")
        ''',
        r'''
        N_BANDS, D_STEP = 4, 13


        def pivot_nightly(mjd, band, flux, fluxerr, window: float = 0.1):
            """Group epochs into visits of width <= window days -> (t [S], F [S,4], E [S,4], O [S,4])."""
            order = np.argsort(np.asarray(mjd, np.float64), kind="mergesort")
            mjd = np.asarray(mjd, np.float64)[order]
            band = np.asarray(band, np.int64)[order]
            flux = np.asarray(flux, np.float64)[order]
            fluxerr = np.asarray(fluxerr, np.float64)[order]
            n = len(mjd)
            step = np.zeros(n, np.int64)
            s, start = 0, (mjd[0] if n else 0.0)
            for j in range(1, n):
                if mjd[j] - start > window:
                    s, start = s + 1, mjd[j]
                step[j] = s
            S = s + 1 if n else 0
            F, E, O = np.zeros((S, N_BANDS)), np.zeros((S, N_BANDS)), np.zeros((S, N_BANDS))
            best = np.full((S, N_BANDS), np.inf)
            for j in range(n):
                k, b = step[j], band[j]
                if fluxerr[j] < best[k, b]:                       # min-FLUXCALERR tie-break
                    best[k, b] = fluxerr[j]
                    F[k, b], E[k, b], O[k, b] = flux[j], fluxerr[j], 1.0
            t = np.bincount(step, weights=mjd, minlength=S) / np.maximum(np.bincount(step, minlength=S), 1)
            return t, F, E, O


        def featurize_lc(lc: LightCurve, dt_mu: float, dt_sigma: float, max_steps: int = 128) -> np.ndarray:
            """LightCurve -> float32 [S, 13] = [f_griz, err_griz, log_dt, obs_griz]."""
            t, F, E, O = pivot_nightly(lc.mjd, lc.band, lc.flux, lc.fluxerr)
            S = len(t)
            if S > max_steps:
                k = int(np.argmax(np.where(O > 0, F, -np.inf).max(axis=1)))
                a = int(np.clip(k - max_steps // 2, 0, S - max_steps))
                t, F, E, O = t[a:a + max_steps], F[a:a + max_steps], E[a:a + max_steps], O[a:a + max_steps]
            m = O > 0
            vals = np.concatenate([np.abs(F[m]), E[m]])
            s = max(float(np.quantile(vals, 0.99)), 1e-3) if vals.size else 1.0
            fn = np.where(m, np.clip(F / s, -50, 50), 0.0)
            en = np.where(m, np.clip(E / s, 1e-6, 50), 0.0)
            dt = np.concatenate([[0.0], np.diff(t)])
            ldt = (np.log(dt + 1e-5) - dt_mu) / dt_sigma
            X = np.concatenate([fn, en, ldt[:, None], O], axis=1).astype(np.float32)
            assert np.isfinite(X).all()
            return X
        ''',
    ),
    hint("grouping loop and vectorised scaling", r'''
        * Keep a running `start` = MJD of the first epoch in the current step; compare `mjd[j] - start > window`.
        * A `best = np.full((S, 4), np.inf)` array of the best error seen so far makes the tie-break a one-liner.
        * `np.bincount(step, weights=mjd) / np.bincount(step)` gives per-step mean times without a second loop.
        * The brightest step: `np.where(O > 0, F, -np.inf).max(axis=1).argmax()`.
    '''),
    check(r'''
        # ---- Self-check 2.1 (do not edit) ----------------------------------------------------------------
        toy = LightCurve(1, np.array([100.00, 100.02, 100.05, 100.03, 103.0, 103.01]), np.array([0, 1, 1, 3, 2, 0]),
                         np.array([5.0, -2.0, 7.0, 1.0, -4.0, 3.0], np.float32), np.array([1.0, 2.0, 0.5, 1.0, 1.0, 1.0], np.float32),
                         np.ones(6, np.float32), np.zeros(6, bool))
        t, Fm, Em, Om = pivot_nightly(toy.mjd, toy.band, toy.flux, toy.fluxerr)
        assert Fm.shape == (2, 4) and np.allclose(t, [np.mean([100.0, 100.02, 100.05, 100.03]), 103.005])
        assert Fm[0, 1] == 7.0 and Em[0, 1] == 0.5, "duplicate r-band: keep the min-FLUXCALERR epoch"
        assert Om.tolist() == [[1, 1, 0, 1], [1, 0, 1, 0]] and Fm[0, 2] == 0.0, "unobserved bands must be zero + o=0"
        Xt = featurize_lc(toy, 0.0, 1.0)
        assert Xt.shape == (2, D_STEP) and Xt.dtype == np.float32 and np.isfinite(Xt).all()
        assert np.isclose(Xt[0, 8], np.log(1e-5)) and np.all(Xt[:, 9:] == Om)

        # Cross-check against the project's reference featurizer on real light curves (same Δt scaler).
        from decam_snia.features.supernnova_features import SuperNNovaFeaturizer
        from decam_snia.features.normalization import LogDtScaler
        ref = SuperNNovaFeaturizer("cosmo_quantile", dt_scaler=LogDtScaler(OFFICIAL_DT["mu"], OFFICIAL_DT["sigma"], True))
        ref.fitted = True
        n_long = 300                                       # synthetic 300-night LC (real DES LCs have <= 83 steps)
        long_lc = LightCurve(2, np.arange(n_long, dtype=float), np.zeros(n_long, int),
                             np.exp(-0.5 * ((np.arange(n_long) - 250) / 10.0) ** 2).astype(np.float32) * 100,
                             np.ones(n_long, np.float32), np.ones(n_long, np.float32), np.zeros(n_long, bool))
        X_long = featurize_lc(long_lc, 0.0, 1.0)
        assert X_long.shape == (128, 13) and X_long[-1, 0] == X_long[:, 0][-1] and np.argmax(X_long[:, 0]) == 250 - 172, \
            "crop must keep steps [172, 300) for a peak at step 250"
        for s in list(A["train"].snid.iloc[:25]) + [None]:
            lc = store.get(s) if s is not None else long_lc
            mine, theirs = featurize_lc(lc, OFFICIAL_DT["mu"], OFFICIAL_DT["sigma"]), ref.transform(lc)
            assert mine.shape == theirs.shape and np.allclose(mine, theirs, atol=1e-5), f"SNID {s} differs"
        print("✓ Exercise 2.1 passed!")
    '''),
    code(r'''
        # ---- Provided: fit the Δt scaler on TRAIN only (your pivot), featurize Track A, and visualise ------
        rng = np.random.default_rng(0)
        fit_ids = rng.choice(cat.loc[(cat.split == "train") & cat.has_valid_lc, "snid"].to_numpy(), 3000, replace=False)
        dts = []
        for s in fit_ids:                                    # Δt between consecutive nightly steps, Train LCs only
            l = store.get(s)
            t_steps = pivot_nightly(l.mjd, l.band, l.flux, l.fluxerr)[0]
            dts.append(np.concatenate([[0.0], np.diff(t_steps)]))
        dts = np.concatenate(dts)
        my_mu, my_sigma = float(np.log(dts + 1e-5).mean()), float(np.log(dts + 1e-5).std())
        print(f"your Train-fit scaler: mu={my_mu:.3f} sigma={my_sigma:.3f}  (official, all 13.8k Train LCs: "
              f"mu={OFFICIAL_DT['mu']:.3f} sigma={OFFICIAL_DT['sigma']:.3f})")
        DT_MU, DT_SIGMA = OFFICIAL_DT["mu"], OFFICIAL_DT["sigma"]     # use the official values so checkpoints are compatible
        Xs = {s: [featurize_lc(store.get(sn), DT_MU, DT_SIGMA) for sn in A[s].snid] for s in A}
        print({s: len(v) for s, v in Xs.items()}, "| median steps:", int(np.median([len(x) for x in Xs["train"]])))

        snid = A["train"].query("y == 1 and nobs_clean > 60").snid.iloc[0]
        cols = ["f_g", "f_r", "f_i", "f_z", "σ_g", "σ_r", "σ_i", "σ_z", "logΔt", "o_g", "o_r", "o_i", "o_z"]
        fig, axes = plt.subplots(1, 2, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
        lc = store.get(snid)
        for k in range(4):
            m = lc.band == k
            axes[0].errorbar(lc.mjd[m] - lc.mjd.min(), lc.flux[m], lc.fluxerr[m], fmt="o", ms=3, color=PL.BAND_COLORS[k], label="griz"[k])
        axes[0].set(title=f"SNID {snid} (spec Ia): {len(lc)} epochs", xlabel="days"); axes[0].legend(ncol=4)
        im = axes[1].imshow(featurize_lc(lc, DT_MU, DT_SIGMA).T, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
        axes[1].set_yticks(range(13)); axes[1].set_yticklabels(cols, fontsize=7)
        axes[1].set(xlabel="step", title=f"→ {len(featurize_lc(lc, DT_MU, DT_SIGMA))} nightly steps × 13 features")
        plt.colorbar(im, ax=axes[1]); plt.tight_layout(); plt.show()
    '''),

    # ------------------------------------------------------------------------------------- 2.2
    md(r'''
        ## Exercise 2.2 · `SuperNNovaBaselineRNN` and the training loop

        Architecture (SuperNNova defaults, $D=13$, $H=32$):

        $$\mathbf H = \mathrm{BiGRU}_{2\ \rm layers}(\mathbf x_{1:S}) \in \mathbb R^{S\times 2H},\qquad
          \bar{\mathbf h} = \frac{\sum_{k\le S} \mathbf H_k}{S}\ \ (\text{masked mean: padding excluded}),\qquad
          \text{logits} = W\bar{\mathbf h} + b \in \mathbb R^{2}.$$

        Use `nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.05)` and
        **`pack_padded_sequence`** so the backward direction starts at each sequence's *true* last step (not at the
        zero padding). Name the sub-modules exactly `self.rnn` and `self.head` so the provided checkpoint loads.

        Training: class-weighted cross-entropy (weights $N/(2N_c)$ — only 108 of 356 Train objects are Non-Ia), Adam
        (lr $10^{-3}$), mini-batches of 32 with a fresh shuffle each epoch, gradient clipping at 1.0. The provided
        `fit_classifier` driver calls *your* `train_one_epoch` and `predict_proba` and early-stops on Val PR-AUC.

        **Shapes:** `x (B, L, 13)` float, `lengths (B,)` long → `logits (B, 2)`; `predict_proba` → `np.ndarray (N,)` = P(Ia).
        Expected parameter count: **27,970**.
    '''),
    code(r'''
        # ---- Provided: padding + the early-stopping driver that calls YOUR functions -----------------------
        def pad_batch(X_list, device=DEVICE):
            L = max(len(x) for x in X_list)
            x = torch.zeros(len(X_list), L, X_list[0].shape[1])
            for i, xi in enumerate(X_list):
                x[i, :len(xi)] = torch.from_numpy(xi)
            return x.to(device), torch.tensor([len(xi) for xi in X_list], dtype=torch.long, device=device)

        def class_weights(y):
            n1 = int(np.sum(y)); n0 = len(y) - n1
            return torch.tensor([len(y) / (2 * n0), len(y) / (2 * n1)], dtype=torch.float32, device=DEVICE)

        def fit_classifier(model, Xtr, ytr, Xva, yva, epochs=60, lr=1e-3, patience=15, step_fn=None, predict_fn=None,
                           verbose=False, **step_kw):
            """Early stopping on Val PR-AUC; returns (best model, history)."""
            import copy
            step_fn = step_fn or train_one_epoch
            predict_fn = predict_fn or predict_proba
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            rng = np.random.default_rng(42)
            hist, best, best_state, bad = {"epoch": [], "loss": [], "val_roc_auc": [], "val_pr_auc": []}, -1, None, 0
            for ep in range(epochs):
                loss = step_fn(model, Xtr, ytr, opt, rng=rng, class_weight=class_weights(ytr), **step_kw)
                m = binary_metrics(yva, predict_fn(model, Xva))
                for k, v in zip(hist, (ep, loss, m["roc_auc"], m["pr_auc"])):
                    hist[k].append(v)
                if m["pr_auc"] > best:
                    best, best_state, bad = m["pr_auc"], copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                if verbose and ep % 10 == 0:
                    print(f"ep {ep:3d} loss {loss:.4f} val ROC {m['roc_auc']:.3f} PR {m['pr_auc']:.3f}")
                if bad >= patience:
                    break
            model.load_state_dict(best_state)
            return model, hist
    '''),
    exercise(
        r'''
        class SuperNNovaBaselineRNN(nn.Module):
            """2-layer bidirectional GRU -> masked mean pooling -> linear head."""

            def __init__(self, input_dim: int = 13, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 2,
                         dropout: float = 0.05):
                super().__init__()
                # Step 1: self.rnn = nn.GRU(..., batch_first=True, bidirectional=True, dropout=dropout)
                # Step 2: self.head = nn.Linear(2 * hidden_dim, num_classes)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement SuperNNovaBaselineRNN.__init__")

            def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
                """(B, L, D), (B,) -> masked mean of the BiGRU outputs, (B, 2H)."""
                # Step 1: packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
                # Step 2: out, _ = self.rnn(packed); H, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
                # Step 3: mask = arange(L)[None] < lengths[:, None]; return (H * mask).sum(1) / mask.sum(1)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement SuperNNovaBaselineRNN.encode")

            def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement SuperNNovaBaselineRNN.forward")


        def train_one_epoch(model, X_list, y, optimizer, batch_size: int = 32, class_weight=None, rng=None) -> float:
            """One shuffled pass over the training set; returns the mean (per-sample) training loss."""
            # Step 1: model.train(); idx = rng.permutation(len(X_list))
            # Step 2: for each mini-batch: x, lengths = pad_batch([...]); logits = model(x, lengths)
            #         loss = F.cross_entropy(logits, yb, weight=class_weight); zero_grad / backward /
            #         clip_grad_norm_(model.parameters(), 1.0) / step
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement train_one_epoch")


        @torch.no_grad()
        def predict_proba(model, X_list, batch_size: int = 256) -> np.ndarray:
            """Deterministic P(Ia) for every light curve (model.eval(), softmax[:, 1])."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement predict_proba")
        ''',
        r'''
        class SuperNNovaBaselineRNN(nn.Module):
            """2-layer bidirectional GRU -> masked mean pooling -> linear head."""

            def __init__(self, input_dim: int = 13, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 2,
                         dropout: float = 0.05):
                super().__init__()
                self.rnn = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, batch_first=True, bidirectional=True,
                                  dropout=dropout if num_layers > 1 else 0.0)
                self.head = nn.Linear(2 * hidden_dim, num_classes)

            def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
                L = x.shape[1]
                packed = pack_padded_sequence(x, lengths.clamp_min(1).cpu(), batch_first=True, enforce_sorted=False)
                out, _ = self.rnn(packed)
                H, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
                mask = (torch.arange(L, device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1).to(H.dtype)
                return (H * mask).sum(1) / mask.sum(1).clamp_min(1.0)

            def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
                return self.head(self.encode(x, lengths))


        def train_one_epoch(model, X_list, y, optimizer, batch_size: int = 32, class_weight=None, rng=None) -> float:
            """One shuffled pass over the training set; returns the mean (per-sample) training loss."""
            model.train()
            rng = rng or np.random.default_rng()
            idx = rng.permutation(len(X_list))
            tot = 0.0
            for a in range(0, len(idx), batch_size):
                b = idx[a:a + batch_size]
                x, lengths = pad_batch([X_list[i] for i in b])
                yb = torch.as_tensor(np.asarray(y)[b], dtype=torch.long, device=x.device)
                loss = F.cross_entropy(model(x, lengths), yb, weight=class_weight)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tot += float(loss) * len(b)
            return tot / len(idx)


        @torch.no_grad()
        def predict_proba(model, X_list, batch_size: int = 256) -> np.ndarray:
            """Deterministic P(Ia) for every light curve (model.eval(), softmax[:, 1])."""
            model.eval()
            out = []
            for a in range(0, len(X_list), batch_size):
                x, lengths = pad_batch(X_list[a:a + batch_size])
                out.append(F.softmax(model(x, lengths).float(), -1)[:, 1].cpu().numpy())
            return np.concatenate(out)
        ''',
    ),
    hint("packing, masking and the loop", r'''
        * `pack_padded_sequence` wants `lengths` **on the CPU**; `pad_packed_sequence(..., total_length=L)` restores the
          original padded length so your mask lines up.
        * Masked mean: `mask = (torch.arange(L)[None, :] < lengths[:, None]).unsqueeze(-1).float()`.
        * In `predict_proba` call `model.eval()` and wrap in `torch.no_grad()` (already decorated).
        * Return the loss weighted by batch size: `tot += loss.item() * len(batch)` then divide by `N`.
    '''),
    check(r'''
        # ---- Self-check 2.2 (do not edit) ----------------------------------------------------------------
        torch.manual_seed(0)
        m = SuperNNovaBaselineRNN().to(DEVICE)
        assert sum(p.numel() for p in m.parameters()) == 27970, "expected 27,970 parameters (2-layer BiGRU H=32 + head)"
        x = torch.randn(3, 9, 13, device=DEVICE); lens = torch.tensor([9, 5, 2], device=DEVICE)
        out = m(x, lens); assert out.shape == (3, 2)
        x2 = x.clone(); x2[1, 5:] = 100.0; x2[2, 2:] = -50.0            # garbage in the padding
        m.eval(); assert torch.allclose(m(x, lens), m(x2, lens), atol=1e-6), "padding must not influence the output"
        m.train(); m(x, lens).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()), "gradients must reach every parameter"
        opt = torch.optim.Adam(m.parameters(), 1e-3)
        l1 = train_one_epoch(m, Xs["train"], y["train"], opt, rng=np.random.default_rng(0), class_weight=class_weights(y["train"]))
        p = predict_proba(m, Xs["val"])
        assert isinstance(l1, float) and p.shape == (len(Xs["val"]),) and ((p >= 0) & (p <= 1)).all()
        print("✓ Exercise 2.2 passed!")
    '''),
    code(r'''
        # ---- Train the baseline on Track A (≈20 s GPU / ≈2 min CPU) ----------------------------------------
        torch.manual_seed(42)
        baseline, hist_base = fit_classifier(SuperNNovaBaselineRNN().to(DEVICE), Xs["train"], y["train"], Xs["val"], y["val"],
                                             epochs=100, patience=15, verbose=True)
        print(f"trained {len(hist_base['epoch'])} epochs | best Val PR-AUC {max(hist_base['val_pr_auc']):.3f}")
        assert hist_base["loss"][-1] < hist_base["loss"][0], "training loss should decrease"
        print("YOUR baseline on Test:", {k: round(v, 3) for k, v in binary_metrics(y["test"], predict_proba(baseline, Xs["test"])).items()
                                         if k in ("roc_auc", "pr_auc", "brier", "ece")})
    '''),
    md(r'''
        ### Checkpoint bridge

        Your network has *exactly* the same module names as the project's reference implementation, so you can load
        the fully trained Stage-4 weights (`scripts/train_supernnova.py`, early-stopped on Val PR-AUC) into **your own
        class** and use them for the downstream analysis. Set the flag to `False` to keep analysing your own weights.
    '''),
    code(r'''
        LOAD_PRETRAINED_CHECKPOINT = True     # <- set False to use the model you just trained

        if LOAD_PRETRAINED_CHECKPOINT:
            sd = torch.load(CKPT / "snn_baseline_trackA.pt", map_location="cpu", weights_only=False)["state_dict"]
            baseline = SuperNNovaBaselineRNN().to(DEVICE)
            print("load_state_dict:", baseline.load_state_dict(sd))
        p_base = {s: predict_proba(baseline, Xs[s]) for s in A}
        print("M1 Baseline Test:", {k: round(v, 3) for k, v in binary_metrics(y["test"], p_base["test"]).items()
                                    if k in ("roc_auc", "pr_auc", "purity_at_eff90", "brier", "ece")})
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
        axes[0].plot(hist_base["loss"]); axes[0].set(title="your baseline: training loss", xlabel="epoch")
        axes[1].plot(hist_base["val_roc_auc"], label="ROC-AUC"); axes[1].plot(hist_base["val_pr_auc"], label="PR-AUC")
        axes[1].set(title="Val metrics (early stopping on PR-AUC)", xlabel="epoch"); axes[1].legend()
        plt.tight_layout(); plt.show()
    '''),

    # ------------------------------------------------------------------------------------- 2.3
    md(r'''
        ## Exercise 2.3 · `LockedDropout` and MC-Dropout uncertainty

        Gal & Ghahramani (2016) showed that dropout at **test time** approximates Bayesian inference — but for RNNs the
        mask must be **locked across time**: draw *one* Bernoulli mask per sequence and feature,
        $\mathbf m \in \{0, 1\}^{B\times 1\times D}$, $m \sim \mathrm{Bernoulli}(1-p)$, and apply
        $\tilde{\mathbf x}_{b,t,:} = \mathbf x_{b,t,:}\odot \mathbf m_{b,1,:}/(1-p)$ for **every** $t = 1\dots L$.
        (Resampling per step would inject white noise into the recurrence and destroy temporal coherence.) The layer
        is active when `self.training` **or** `self.mc` is true.

        `SuperNNovaMCDropoutRNN` = `LockedDropout` on the input → BiGRU layer 1 → `LockedDropout` → BiGRU layer 2 →
        `LockedDropout` → masked mean → linear (`p = 0.15`). Module names: `drop_in`, `layers` (`nn.ModuleList` of
        single-layer bidirectional `nn.GRU`s), `drops` (`nn.ModuleList` of `LockedDropout`), `head`.

        With $T$ stochastic passes $\mathbf p^{(t)} \in \Delta^{C-1}$:

        $$\bar{\mathbf p} = \tfrac1T\textstyle\sum_t \mathbf p^{(t)},\quad \sigma_p = \mathrm{std}_t\big(p^{(t)}_{\rm Ia}\big),\quad
          H(\bar{\mathbf p}) = -\textstyle\sum_c \bar p_c\ln\bar p_c,\quad
          \mathrm{MI}_{\rm BALD} = H(\bar{\mathbf p}) - \tfrac1T\textstyle\sum_t H(\mathbf p^{(t)}) \ \ge 0 .$$

        $H$ is the *total* uncertainty; MI is the *epistemic* part (how much the passes disagree) — the quantity that
        should flag out-of-distribution transients. **Shapes:** `predict_mc_dropout` returns a dict of `np.ndarray (N,)`:
        `p_mean` (= $\bar p_{\rm Ia}$), `p_std`, `entropy`, `mi`.
    '''),
    exercise(
        r'''
        class LockedDropout(nn.Module):
            """Time-locked (variational) dropout: one (B, 1, D) mask reused at every step."""

            def __init__(self, p: float = 0.15):
                super().__init__()
                self.p, self.mc = p, False

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Step 1: if not (self.training or self.mc) or p == 0: return x unchanged
                # Step 2: mask = x.new_empty(B, 1, D).bernoulli_(1 - p) / (1 - p); return x * mask
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement LockedDropout.forward")


        class SuperNNovaMCDropoutRNN(nn.Module):
            def __init__(self, input_dim: int = 13, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 2,
                         p: float = 0.15):
                super().__init__()
                # self.drop_in, self.layers (ModuleList of 1-layer BiGRUs), self.drops (ModuleList), self.head
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement SuperNNovaMCDropoutRNN.__init__")

            def set_mc(self, flag: bool) -> None:
                """Switch MC sampling on/off in every LockedDropout."""
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement set_mc")

            def encode(self, x, lengths):
                # drop_in -> for (rnn, drop): pack -> rnn -> unpack -> drop -> masked mean
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement SuperNNovaMCDropoutRNN.encode")

            def forward(self, x, lengths):
                return self.head(self.encode(x, lengths))


        @torch.no_grad()
        def predict_mc_dropout(model, X_list, T: int = 50, batch_size: int = 256) -> dict:
            """T stochastic passes -> dict(p_mean, p_std, entropy, mi), each np.ndarray (N,)."""
            # Step 1: model.eval(); model.set_mc(True) (use try/finally to switch it back off!)
            # Step 2: probs = stack of T softmax outputs -> (T, N, C)
            # Step 3: compute p̄, σ_p of class 1, H(p̄), E_t[H(p_t)], MI = H(p̄) - E_t[H(p_t)] (clamp at 0); eps=1e-12 in logs
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement predict_mc_dropout")
        ''',
        r'''
        class LockedDropout(nn.Module):
            """Time-locked (variational) dropout: one (B, 1, D) mask reused at every step."""

            def __init__(self, p: float = 0.15):
                super().__init__()
                self.p, self.mc = p, False

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                if not (self.training or self.mc) or self.p <= 0:
                    return x
                mask = x.new_empty(x.shape[0], 1, x.shape[2]).bernoulli_(1 - self.p) / (1 - self.p)
                return x * mask


        class SuperNNovaMCDropoutRNN(nn.Module):
            def __init__(self, input_dim: int = 13, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 2,
                         p: float = 0.15):
                super().__init__()
                self.drop_in = LockedDropout(p)
                self.layers, self.drops = nn.ModuleList(), nn.ModuleList()
                d = input_dim
                for _ in range(num_layers):
                    self.layers.append(nn.GRU(d, hidden_dim, batch_first=True, bidirectional=True))
                    self.drops.append(LockedDropout(p))
                    d = 2 * hidden_dim
                self.head = nn.Linear(2 * hidden_dim, num_classes)

            def set_mc(self, flag: bool) -> None:
                for mod in self.modules():
                    if isinstance(mod, LockedDropout):
                        mod.mc = flag

            def encode(self, x, lengths):
                L = x.shape[1]
                h, lens = self.drop_in(x), lengths.clamp_min(1).cpu()
                for rnn, drop in zip(self.layers, self.drops):
                    out, _ = rnn(pack_padded_sequence(h, lens, batch_first=True, enforce_sorted=False))
                    h, _ = pad_packed_sequence(out, batch_first=True, total_length=L)
                    h = drop(h)
                mask = (torch.arange(L, device=x.device)[None, :] < lengths[:, None]).unsqueeze(-1).to(h.dtype)
                return (h * mask).sum(1) / mask.sum(1).clamp_min(1.0)

            def forward(self, x, lengths):
                return self.head(self.encode(x, lengths))


        @torch.no_grad()
        def predict_mc_dropout(model, X_list, T: int = 50, batch_size: int = 256) -> dict:
            """T stochastic passes -> dict(p_mean, p_std, entropy, mi), each np.ndarray (N,)."""
            model.eval()
            model.set_mc(True)
            try:
                chunks = []
                for a in range(0, len(X_list), batch_size):
                    x, lengths = pad_batch(X_list[a:a + batch_size])
                    chunks.append(torch.stack([F.softmax(model(x, lengths).float(), -1) for _ in range(T)]))
                probs = torch.cat(chunks, 1)                                      # (T, N, C)
            finally:
                model.set_mc(False)
            eps = 1e-12
            mean = probs.mean(0)
            ent = -(mean * (mean + eps).log()).sum(-1)
            exp_ent = -(probs * (probs + eps).log()).sum(-1).mean(0)
            return {"p_mean": mean[:, 1].cpu().numpy(), "p_std": probs[..., 1].std(0, unbiased=False).cpu().numpy(),
                    "entropy": ent.cpu().numpy(), "mi": (ent - exp_ent).clamp_min(0).cpu().numpy()}
        ''',
    ),
    hint("one mask per sequence, and entropies", r'''
        * `x.new_empty(B, 1, D).bernoulli_(1 - p)` broadcasts over the time axis automatically when you multiply.
        * Divide by `(1 - p)` (inverted dropout) so the expected activation is unchanged.
        * Entropy of a `(…, C)` probability tensor: `-(p * (p + 1e-12).log()).sum(-1)`.
        * Always restore `set_mc(False)` in a `finally:` block — otherwise later "deterministic" predictions are random!
    '''),
    check(r'''
        # ---- Self-check 2.3 (do not edit) ----------------------------------------------------------------
        ld = LockedDropout(0.3); ld.eval()
        x = torch.ones(4, 40, 13)
        assert torch.equal(ld(x), x), "inactive in eval mode when mc=False"
        ld.mc = True
        a, b = ld(x), ld(x)
        assert torch.equal(a, a[:, :1, :].expand_as(a)), "mask must be identical at every time step"
        assert not torch.equal(a, b), "each MC call must draw a fresh mask"
        assert all(np.isclose(v, 0.0) or np.isclose(v, 1 / 0.7, rtol=1e-5) for v in torch.unique(a).tolist()), "values in {0, 1/(1-p)}"
        assert abs(float(ld(torch.ones(64, 5, 2048)).mean()) - 1) < 0.03, "inverted dropout must preserve the mean"
        torch.manual_seed(0)
        mc = SuperNNovaMCDropoutRNN().to(DEVICE)
        assert sum(p.numel() for p in mc.parameters()) == 27970
        r = predict_mc_dropout(mc, Xs["val"][:40], T=20)
        assert set(r) >= {"p_mean", "p_std", "entropy", "mi"} and r["mi"].shape == (40,)
        assert (r["mi"] >= -1e-7).all() and (r["mi"] <= r["entropy"] + 1e-6).all() and (r["entropy"] <= np.log(2) + 1e-6).all()
        assert r["p_std"].mean() > 0 and not any(d.mc for d in mc.modules() if isinstance(d, LockedDropout)), "restore mc=False"
        for d in mc.modules():
            if isinstance(d, LockedDropout):
                d.p = 0.0
        r0 = predict_mc_dropout(mc, Xs["val"][:40], T=5)
        assert np.allclose(r0["mi"], 0, atol=1e-6) and np.allclose(r0["p_std"], 0, atol=1e-6), "no dropout => no epistemic spread"
        print("✓ Exercise 2.3 passed!")
    '''),
    code(r'''
        # ---- Train MC-Dropout (or load the checkpoint) and study its uncertainty --------------------------
        torch.manual_seed(42)
        mcd, hist_mc = fit_classifier(SuperNNovaMCDropoutRNN().to(DEVICE), Xs["train"], y["train"], Xs["val"], y["val"],
                                      epochs=100, patience=15)
        print(f"your MC-Dropout model: {len(hist_mc['epoch'])} epochs, best Val PR-AUC {max(hist_mc['val_pr_auc']):.3f}")
        if LOAD_PRETRAINED_CHECKPOINT:
            mcd = SuperNNovaMCDropoutRNN().to(DEVICE)
            print("load_state_dict:", mcd.load_state_dict(torch.load(CKPT / "snn_mcdropout_trackA.pt", map_location="cpu",
                                                                       weights_only=False)["state_dict"]))
        torch.manual_seed(42)
        mc_test = predict_mc_dropout(mcd, Xs["test"], T=50)
        print("M2 MC-Dropout Test (p̄):", {k: round(v, 3) for k, v in binary_metrics(y["test"], mc_test["p_mean"]).items()
                                          if k in ("roc_auc", "pr_auc", "brier", "ece")})
        print("Note: T=50 stochastic passes on n=76 Test vary by ~0.005–0.01 AUC across seeds; upstream SuperNNova VariationalRNN also adds recurrent WeightDrop on weight_hh_l*.")

        fig, ax = plt.subplots(1, 3, figsize=(15, 2.8))
        ldv = LockedDropout(0.3); ldv.mc = True
        for k in range(3):
            ax[k].imshow(ldv(torch.ones(1, 40, 13))[0].T.numpy(), aspect="auto", cmap="Greys_r")
            ax[k].set(title=f"LockedDropout mask, MC call {k}", xlabel="time step", ylabel="feature")
        plt.tight_layout(); plt.show()

        sub = [Xs["test"][i] for i in range(6)]
        conv = {f"T={T}": predict_mc_dropout(mcd, sub, T=T)["p_std"] for T in [5, 20, 50, 200]}
        display(pd.DataFrame(conv, index=A["test"].snid.iloc[:6]).round(4))
    '''),
    code(r'''
        # ---- OOD: do AGN / SLSN / TDE get higher epistemic uncertainty than SNe? (Val + Test) -------------
        pool = cat[cat.split.isin(["val", "test"]) & cat.has_valid_lc]
        pool = pd.concat([pool[pool.spec_subtype_group != "Untyped"],
                          pool[pool.spec_subtype_group == "Untyped"].sample(300, random_state=0)])
        X_pool = [featurize_lc(store.get(s), DT_MU, DT_SIGMA) for s in pool.snid]
        torch.manual_seed(0)
        u_mc = predict_mc_dropout(mcd, X_pool, T=50)
        dfu = pool[["snid", "spec_subtype_group"]].assign(entropy=u_mc["entropy"], mi=u_mc["mi"]).rename(columns={"spec_subtype_group": "group"})
        fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
        for ax, v in zip(axes, ["entropy", "mi"]):
            PL.plot_uncertainty_by_group(dfu, v, ax=ax); ax.set_title(f"MC-Dropout {v} by spectroscopic class")
        plt.tight_layout(); plt.show()
        from sklearn.metrics import roc_auc_score
        idm = dfu.group.isin(["SNIa", "SNIa-pec", "CC_II", "CC_Ibc"]); rare = dfu.group.isin(["AGN", "SLSN", "TDE", "M-Star"])
        for v in ["entropy", "mi"]:
            print(f"OOD AUROC (rare vs SNe) using {v}: {roc_auc_score(rare[idm | rare], dfu[v][idm | rare]):.3f}")
        print("Caveat: Track A trains on ALL spectroscopic non-Ia, so Train AGN are seen as 'Non-Ia' -> not truly OOD.")
    '''),

    # ------------------------------------------------------------------------------------- 2.4
    md(r'''
        ## Exercise 2.4 · Bayes-by-Backprop: `BayesLinear`, the tempered ELBO, and calibration

        Bayes-by-Backprop (Blundell et al. 2015) puts a Gaussian posterior on **every weight**:
        $q(w\mid\theta) = \mathcal N(\mu, \sigma^2)$ with $\sigma = \mathrm{softplus}(\rho) + 10^{-5}$ (so $\sigma>0$ for any real
        $\rho$). Each forward pass draws $w = \mu + \sigma\,\varepsilon$, $\varepsilon\sim\mathcal N(0, 1)$ (the
        reparameterisation trick: gradients flow to $\mu$ and $\rho$). The SuperNNova prior is a **scale mixture**

        $$\log P(w) = \sum_j \log\!\Big[\pi\,\mathcal N(w_j\mid 0, \sigma_1^2) + (1-\pi)\,\mathcal N(w_j\mid 0, \sigma_2^2)\Big],
          \qquad \pi = 0.75,\ \ln\sigma_1 = -1,\ \ln\sigma_2 = -7,$$

        (compute it with `torch.logaddexp` for numerical stability). The single-sample KL estimate is
        $\mathrm{KL} \approx \log q(w\mid\theta) - \log P(w)$ at the sampled $w$, and the minibatch loss is the **ELBO**

        $$\mathcal L = \mathcal L_{\rm CE} + \beta\,\frac{\mathrm{KL}}{M\cdot B},\qquad M = \#\text{minibatches per epoch},\ B = \text{batch size}\ \ (M B\approx N).$$

        **Pitfall — the KL scaling on small N.** With $N = 356$ the KL term is huge relative to the CE; the exact ELBO
        ($\beta = 1$) collapses towards the prior (Stage-4 full BBB-GRU: Test ROC-AUC 0.79). We use a **tempered** ELBO
        with $\beta = 0.1$ ("cold posterior"). To keep training fast, your `BayesianSNNClassifier` uses a deterministic
        BiGRU encoder with a **two-layer Bayesian head** (`BayesLinear(64, 32) → ReLU → BayesLinear(32, 2)`); the fully
        Bayesian GRU from `scripts/train_supernnova.py` is loaded from `artifacts/` for comparison.

        Finally you will evaluate **calibration**: Brier $=\frac1N\sum (p_i - y_i)^2$ and the 10-bin ECE (you will
        implement ECE yourself in NB04; here use the provided `binary_metrics`) against DES's official `PROB_SNN`.
    '''),
    exercise(
        r'''
        LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


        def log_gaussian(w, mu, sigma) -> torch.Tensor:
            """sum_j log N(w_j | mu_j, sigma_j^2) (scalar)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement log_gaussian")


        def log_scale_mixture_prior(w, pi: float = 0.75, log_sigma1: float = -1.0, log_sigma2: float = -7.0) -> torch.Tensor:
            """sum_j log[pi N(w_j|0,s1^2) + (1-pi) N(w_j|0,s2^2)] via torch.logaddexp (scalar)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement log_scale_mixture_prior")


        class BayesLinear(nn.Module):
            """Linear layer with factorised Gaussian weight/bias posteriors. After forward(), self.kl holds log q - log P."""

            def __init__(self, in_f: int, out_f: int, rho_init: float = -3.0):
                super().__init__()
                # Step 1: weight_mu (out_f, in_f) ~ U(-1/sqrt(in_f), 1/sqrt(in_f)); weight_rho filled with rho_init
                # Step 2: bias_mu (out_f,), bias_rho (out_f,) likewise; self.stochastic = True; self.kl = torch.tensor(0.)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement BayesLinear.__init__")

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Step 1: sigma = softplus(rho) + 1e-5 for weight and bias
                # Step 2: w = mu + sigma * randn_like(mu) if self.stochastic else mu (same for b)
                # Step 3: self.kl = [log_gaussian(w, mu, sigma) - log_scale_mixture_prior(w)] summed for weight and bias
                # Step 4: return F.linear(x, w, b)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement BayesLinear.forward")


        def elbo_loss(logits, y, kl, n_batches: int, batch_size: int, beta: float = 0.1, class_weight=None):
            """Return (loss, ce, scaled_kl) with loss = CE + beta * KL / (n_batches * batch_size)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement elbo_loss")


        class BayesianSNNClassifier(nn.Module):
            """Deterministic 2-layer BiGRU encoder + Bayesian head BayesLinear(2H, 32) -> ReLU -> BayesLinear(32, 2)."""

            def __init__(self, input_dim: int = 13, hidden_dim: int = 32):
                super().__init__()
                # self.encoder = SuperNNovaBaselineRNN(input_dim, hidden_dim)  (reuse ONLY its .encode)
                # self.fc1, self.fc2 = BayesLinear(...), BayesLinear(...)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement BayesianSNNClassifier.__init__")

            def forward(self, x, lengths):
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement BayesianSNNClassifier.forward")

            def kl(self) -> torch.Tensor:
                """Sum of the .kl of every BayesLinear (from the last forward pass)."""
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement BayesianSNNClassifier.kl")

            def set_mc(self, flag: bool) -> None:
                """MC sampling on (flag=True) / posterior-mean weights off (flag=False) in every BayesLinear."""
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement BayesianSNNClassifier.set_mc")


        def train_one_epoch_elbo(model, X_list, y, optimizer, batch_size: int = 32, class_weight=None, rng=None,
                                 beta: float = 0.1) -> float:
            """Like train_one_epoch, but minimise elbo_loss (weights sampled: call model.set_mc(True) first)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement train_one_epoch_elbo")
        ''',
        r'''
        LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


        def log_gaussian(w, mu, sigma) -> torch.Tensor:
            """sum_j log N(w_j | mu_j, sigma_j^2) (scalar)."""
            return (-LOG_SQRT_2PI - torch.log(sigma) - 0.5 * ((w - mu) / sigma) ** 2).sum()


        def log_scale_mixture_prior(w, pi: float = 0.75, log_sigma1: float = -1.0, log_sigma2: float = -7.0) -> torch.Tensor:
            """sum_j log[pi N(w_j|0,s1^2) + (1-pi) N(w_j|0,s2^2)] via torch.logaddexp (scalar)."""
            def lognorm(ls):
                return -LOG_SQRT_2PI - ls - 0.5 * w ** 2 * math.exp(-2 * ls)
            return torch.logaddexp(math.log(pi) + lognorm(log_sigma1), math.log(1 - pi) + lognorm(log_sigma2)).sum()


        class BayesLinear(nn.Module):
            """Linear layer with factorised Gaussian weight/bias posteriors. After forward(), self.kl holds log q - log P."""

            def __init__(self, in_f: int, out_f: int, rho_init: float = -3.0):
                super().__init__()
                r = 1.0 / math.sqrt(in_f)
                self.weight_mu = nn.Parameter(torch.empty(out_f, in_f).uniform_(-r, r))
                self.weight_rho = nn.Parameter(torch.full((out_f, in_f), float(rho_init)))
                self.bias_mu = nn.Parameter(torch.empty(out_f).uniform_(-r, r))
                self.bias_rho = nn.Parameter(torch.full((out_f,), float(rho_init)))
                self.stochastic = True
                self.kl = torch.tensor(0.0)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                ws, bs = F.softplus(self.weight_rho) + 1e-5, F.softplus(self.bias_rho) + 1e-5
                if self.stochastic:
                    w = self.weight_mu + ws * torch.randn_like(ws)
                    b = self.bias_mu + bs * torch.randn_like(bs)
                else:
                    w, b = self.weight_mu, self.bias_mu
                self.kl = (log_gaussian(w, self.weight_mu, ws) - log_scale_mixture_prior(w)
                           + log_gaussian(b, self.bias_mu, bs) - log_scale_mixture_prior(b))
                return F.linear(x, w, b)


        def elbo_loss(logits, y, kl, n_batches: int, batch_size: int, beta: float = 0.1, class_weight=None):
            """Return (loss, ce, scaled_kl) with loss = CE + beta * KL / (n_batches * batch_size)."""
            ce = F.cross_entropy(logits.float(), y, weight=class_weight)
            scaled = kl / float(n_batches * batch_size)
            return ce + beta * scaled, ce, scaled


        class BayesianSNNClassifier(nn.Module):
            """Deterministic 2-layer BiGRU encoder + Bayesian head BayesLinear(2H, 32) -> ReLU -> BayesLinear(32, 2)."""

            def __init__(self, input_dim: int = 13, hidden_dim: int = 32):
                super().__init__()
                self.encoder = SuperNNovaBaselineRNN(input_dim, hidden_dim)
                self.fc1 = BayesLinear(2 * hidden_dim, 32)
                self.fc2 = BayesLinear(32, 2)

            def forward(self, x, lengths):
                return self.fc2(F.relu(self.fc1(self.encoder.encode(x, lengths))))

            def kl(self) -> torch.Tensor:
                return sum(m.kl for m in self.modules() if isinstance(m, BayesLinear))

            def set_mc(self, flag: bool) -> None:
                for m in self.modules():
                    if isinstance(m, BayesLinear):
                        m.stochastic = flag


        def train_one_epoch_elbo(model, X_list, y, optimizer, batch_size: int = 32, class_weight=None, rng=None,
                                 beta: float = 0.1) -> float:
            """Like train_one_epoch, but minimise elbo_loss (weights sampled: call model.set_mc(True) first)."""
            model.train()
            model.set_mc(True)
            rng = rng or np.random.default_rng()
            idx = rng.permutation(len(X_list))
            n_batches = int(math.ceil(len(idx) / batch_size))
            tot = 0.0
            for a in range(0, len(idx), batch_size):
                b = idx[a:a + batch_size]
                x, lengths = pad_batch([X_list[i] for i in b])
                yb = torch.as_tensor(np.asarray(y)[b], dtype=torch.long, device=x.device)
                logits = model(x, lengths)
                loss, ce, _ = elbo_loss(logits, yb, model.kl(), n_batches, batch_size, beta, class_weight)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tot += float(loss) * len(b)
            model.set_mc(False)
            return tot / len(idx)
        ''',
    ),
    hint("softplus, logaddexp and the 1/(M·B) factor", r'''
        * `F.softplus(rho) + 1e-5` keeps $\sigma > 0$; `torch.randn_like(sigma)` draws $\varepsilon$.
        * Mixture in log space: `torch.logaddexp(log(pi) + log N1, log(1 - pi) + log N2)` avoids underflow of the
          $e^{-7}$ spike component.
        * $\log\mathcal N(w\mid0,s^2) = -\tfrac12\ln 2\pi - \ln s - \tfrac{w^2}{2 s^2}$ with $\ln s$ = `log_sigma`.
        * `n_batches = ceil(N / batch_size)`; with $\beta=1$ the KL per sample is ≈ (#weights · nats)/N — try it!
    '''),
    check(r'''
        # ---- Self-check 2.4 (do not edit) ----------------------------------------------------------------
        w = torch.tensor([0.0, 0.1, -0.5, 2.0])
        s1, s2 = math.exp(-1), math.exp(-7)
        npdf = lambda x, s: np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2 * np.pi))
        manual = np.sum(np.log(0.75 * npdf(w.numpy(), s1) + 0.25 * npdf(w.numpy(), s2)))
        assert np.isclose(float(log_scale_mixture_prior(w)), manual, rtol=1e-5)
        assert np.isclose(float(log_gaussian(w, torch.zeros(4), torch.ones(4))), np.sum(np.log(npdf(w.numpy(), 1.0))), rtol=1e-5)
        torch.manual_seed(0)
        bl = BayesLinear(64, 32)
        assert sum(p.numel() for p in bl.parameters()) == 2 * (64 * 32 + 32)
        xb = torch.randn(5, 64)
        assert not torch.allclose(bl(xb), bl(xb)), "stochastic forward passes must differ"
        bl.stochastic = False
        assert torch.allclose(bl(xb), F.linear(xb, bl.weight_mu, bl.bias_mu)), "deterministic mode uses the posterior means"
        bl.stochastic = True
        out = bl(xb); (out.sum() + bl.kl).backward()
        assert bl.kl.ndim == 0 and torch.isfinite(bl.kl) and bl.weight_rho.grad is not None and bl.weight_mu.grad is not None
        def _kl_sample():
            bl(xb)
            return float(bl.kl)
        kl_mc = np.mean([_kl_sample() for _ in range(300)])
        assert kl_mc > 0, f"Monte-Carlo average of log q - log P estimates KL(q||P) >= 0, got {kl_mc:.1f}"
        lg, yy = torch.randn(8, 2), torch.randint(0, 2, (8,))
        loss, ce, sk = elbo_loss(lg, yy, torch.tensor(500.0), n_batches=12, batch_size=32, beta=0.1)
        assert torch.isclose(loss, F.cross_entropy(lg, yy) + 0.1 * 500.0 / (12 * 32)) and torch.isclose(sk, torch.tensor(500.0 / 384))
        bm = BayesianSNNClassifier().to(DEVICE)
        xx, ll = pad_batch(Xs["val"][:4]); assert bm(xx, ll).shape == (4, 2) and torch.isfinite(bm.kl())
        print(f"KL(q||P) Monte-Carlo estimate for BayesLinear(64, 32) at init: {kl_mc:.1f} nats")
        print("✓ Exercise 2.4 passed!")
    '''),
    code(r'''
        # ---- Train your Bayesian classifier with the tempered ELBO (beta = 0.1) and evaluate calibration --
        torch.manual_seed(42)
        bayes, hist_bayes = fit_classifier(BayesianSNNClassifier().to(DEVICE), Xs["train"], y["train"], Xs["val"], y["val"],
                                           epochs=120, patience=20, step_fn=train_one_epoch_elbo, beta=0.1)
        print(f"Bayesian classifier: {len(hist_bayes['epoch'])} epochs, best Val PR-AUC {max(hist_bayes['val_pr_auc']):.3f}")
        torch.manual_seed(0)
        bay_test = predict_mc_dropout(bayes, Xs["test"], T=50)             # set_mc(True) -> weight sampling
        bbb_full = pd.read_parquet(P.artifacts / "predictions" / "snn_bbb_trackA.parquet").set_index("snid")
        cand = {
            "M1 Baseline (yours/ckpt)": p_base["test"],
            "M2 MC-Dropout p̄ (T=50)": mc_test["p_mean"],
            "Your Bayesian-head SNN (β=0.1)": bay_test["p_mean"],
            "M3 full BBB-GRU (artifacts, β=0.1)": bbb_full.reindex(A["test"].snid).p_ia.to_numpy(),
            "DES PROB_SNN (sim-trained, host-z)": A["test"].prob_snn_main.to_numpy(np.float64),
        }
        rows = {k: {m: binary_metrics(y["test"], v)[m] for m in ("n", "roc_auc", "pr_auc", "brier", "ece")} for k, v in cand.items()}
        display(pd.DataFrame(rows).T.round(3))
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        PL.plot_reliability(y["test"], cand, ax=axes[0])
        axes[0].set_title("Reliability — Track A Test (n=76)")
        axes[1].plot(hist_bayes["loss"], label="ELBO loss"); axes[1].set(xlabel="epoch", title="Your Bayesian classifier: tempered ELBO")
        axes[1].legend(); plt.tight_layout(); plt.show()
    '''),
    code(r'''
        # ---- OOD with the Bayesian head vs MC-Dropout vs DES confidence ------------------------------------
        torch.manual_seed(0)
        u_b = predict_mc_dropout(bayes, X_pool, T=50)
        des_p = pool.prob_snn_main.to_numpy(np.float64)
        dfo = dfu.assign(mi_bayes=u_b["mi"], des_conf=np.abs(des_p - 0.5))
        fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
        PL.plot_uncertainty_by_group(dfo, "mi_bayes", ax=axes[0]); axes[0].set_title("Your Bayesian head: BALD MI")
        PL.plot_uncertainty_by_group(dfo.dropna(subset=["des_conf"]), "des_conf", ax=axes[1])
        axes[1].set_title("DES PROB_SNN confidence |p - 0.5| (no uncertainty estimate!)")
        plt.tight_layout(); plt.show()
        sim = json.loads((P.artifacts / "supernnova" / "sim_transfer.json").read_text())
        print("Context — sim→real (Stage 4): sim-trained baseline on the SIM holdout ROC-AUC",
              round(sim["baseline_sim_holdout"]["roc_auc"], 3), "| REAL-trained baseline on the SIM holdout",
              round(sim["real_trackA_baseline_on_sim_holdout"]["roc_auc"], 3))
    '''),
    md(r'''
        ## Reflection (answer below in 2–4 sentences each)

        1. Why does SuperNNova need nightly pivoting, and what information does the zero-fill + mask $o_b$ preserve that
           forward-filling would destroy?
        2. Compare the calibration (ECE, Brier) of M1, M2, your Bayesian head and the full BBB-GRU. Which is over- or
           under-confident, and why might a *tempered* ELBO help on $N=356$?
        3. Did MI separate rare classes (AGN/SLSN/TDE) from SNe? Explain the Track A caveat in your own words.
        4. *(Instructor feedback item 2)* What weaknesses of a SuperNNova trained on 356 real light curves motivate the
           masked-Transformer pretraining of Notebook 03?
    ''', solution=r'''
        ## Reflection — model answers

        1. An RNN needs one input vector per step, but DECam epochs are irregular and the four bands arrive minutes
           apart. Pivoting bundles a night into one step. Zero-fill + $o_b$ tells the network *which bands were really
           observed*; forward-filling would fabricate measurements across seasonal gaps and hide the cadence pattern.
        2. On this Test set the baseline is somewhat over-confident (ECE ≈ 0.15), MC-Dropout's averaged $\bar p$ is
           pulled towards 0.5 (higher ECE, better Brier), and BBB models are **under-confident** (ECE ≈ 0.3) because the
           KL term keeps the posterior broad. With $N=356$ the exact KL/N term dominates the data term; $\beta=0.1$
           down-weights the prior so the likelihood can shape the posterior (Platt scaling on Val fixes the rest).
        3. Only weakly (MI AUROC ≈ 0.6–0.65 for MC-Dropout). Track A trains on *all* spectroscopic non-Ia, including ~30
           Train AGN, so AGN are in-distribution "Non-Ia" for these models — high-confidence Non-Ia, not unknowns.
        4. Only 356 labels: deep RNNs overfit, OOF ROC-AUC ≈ 0.85 and deep-field performance collapses (n=18). Training
           on simulations instead suffers sim→real shift (the real-trained model scores 0.67 on sims and vice versa).
           SSL on ~12k *unlabelled real* light curves addresses both: it learns real DECam cadence/noise without labels.
    '''),
]
