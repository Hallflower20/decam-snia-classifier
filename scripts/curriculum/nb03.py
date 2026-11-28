"""Notebook 03 — masked light-curve Transformer pretraining (Exercises 3.1–3.4)."""

from curriculum.builder import check, code, exercise, header, hint, md, setup_cell

STUDENT_NAME = "03_masked_transformer_pretraining.ipynb"
SOLUTION_NAME = "03_masked_transformer_pretraining_solution.ipynb"

INTRO = r'''
**Estimated time:** 4–5 h · **Compute:** you will run a *2-epoch smoke test* (≈30 s GPU / a few min CPU). The full
60-epoch pretraining on 12,373 light curves (≈6 min on an RTX 3080, hours on a CPU) was run by
`scripts/pretrain_transformer.py`; its checkpoint `artifacts/transformer_ssl/pretrained_encoder.pt` loads straight
into **your** model class for the analysis at the end.

Only **356** Train transients have spectroscopic types, but **13,790** real DES light curves sit in the Train split.
Masked pretraining (à la BERT / Masked Autoencoders) lets a Transformer learn DECam cadence, colour evolution and noise
*without labels*: hide 30% of each light curve's epochs and ask the model to reconstruct their fluxes from the rest.

| Exercise | You implement | Key idea |
|---|---|---|
| **3.1** | `ContinuousTimeFourierEncoding` + band embeddings | Irregular times → no interpolation, no pivoting |
| **3.2** | Leakage-free 30% dynamic masking + `[MASK]` replacement | Scale & time anchor from **unmasked** tokens only |
| **3.3** | Pre-LN Transformer encoder + reconstruction head + weighted Huber loss | Self-supervised objective |
| **3.4** | `pretrain_one_epoch`, smoke run, checkpoint analysis | Reconstructions & unsupervised latent clustering |

> **Inductive SSL:** pretraining reads only `split == "train"`. Val and Test light curves are never seen.
'''

CELLS = [
    header(
        "# 03 · Self-Supervised 30% Masked Light-Curve Transformer — *Student Assignment*\n\n" + INTRO,
        "# 03 · Self-Supervised 30% Masked Light-Curve Transformer — **Answer Key / Reference Solution**\n\n"
        "> **Answer Key / Reference Solution**, aligned 1-to-1 with `notebooks/03_masked_transformer_pretraining.ipynb`. "
        "Students: attempt the assignment first.\n\n" + INTRO,
    ),
    setup_cell(r'''
        from decam_snia.features.tabular_features import gobs_from_tokens   # provided 12-d g_obs helper (you build it in NB04)
    '''),
    code(r'''
        # ---- Provided: data, the SSL checkpoint metadata and the hash-based SSL holdout inside Train ------
        cat = pd.read_parquet(P.catalog)
        store = LightCurveStore.from_path(P.cache)
        SSL_CKPT = P.artifacts / "transformer_ssl" / "pretrained_encoder.pt"
        ckpt = torch.load(SSL_CKPT, map_location="cpu", weights_only=False)
        TCFG = ckpt["tcfg"]
        GOBS_MEAN, GOBS_STD = np.asarray(ckpt["gobs_scaler"]["mean"]), np.asarray(ckpt["gobs_scaler"]["std"])
        hist = json.loads((P.artifacts / "transformer_ssl" / "history.json").read_text())
        MAX_LEN, PAD_BAND = TCFG["max_len"], 4

        def ssl_holdout_mask(snids, frac=0.10):
            """Deterministic Knuth-hash holdout (10% of Train) used only for SSL early stopping."""
            h = (np.asarray(snids, np.uint64) * np.uint64(2654435761)) % np.uint64(1000)
            return h < np.uint64(int(frac * 1000))

        tr = cat[(cat.split == "train") & cat.has_valid_lc]
        train_ids, ok3 = tr.snid.to_numpy(), (tr.nobs_clean >= 3).to_numpy()   # masking needs >= 3 epochs
        ho = ssl_holdout_mask(train_ids)
        print(f"Train LCs: {len(train_ids):,} -> SSL train {(~ho).sum():,} / SSL holdout {ho.sum():,} "
              f"({(~ok3).sum()} LCs with < 3 epochs are skipped)")
        print("checkpoint config:", TCFG)
        print(f"Stage-4 pretraining: {len(hist['epoch'])} epochs, {hist['minutes']:.1f} min, best holdout loss "
              f"{hist['best_holdout_loss']:.4f} (predict-zero baseline {hist['holdout_loss_zero_predictor']:.4f})")
    '''),

    # ------------------------------------------------------------------------------------- 3.1
    md(r'''
        ## Exercise 3.1 · Continuous-time Fourier encoding + band embeddings

        Each clean epoch becomes **one token** — no nightly pivoting, no interpolation. Its position is a *continuous*
        time offset $\Delta t_i$ (days from an anchor epoch) and a band id $b_i \in \{0{:}g, 1{:}r, 2{:}i, 3{:}z\}$
        (`4` = padding). We embed $\Delta t$ with $K=16$ sinusoid pairs whose periods are **log-spaced** from
        $P_{\min}=0.5$ d (intra-night colour) to $P_{\max}=500$ d (multi-season AGN variability):

        $$P_k = P_{\min}\Big(\tfrac{P_{\max}}{P_{\min}}\Big)^{k/(K-1)},\quad \omega_k = \frac{2\pi}{P_k},\quad
          \phi(\Delta t) = \big[\sin\omega_0\Delta t,\ \cos\omega_0\Delta t,\ \sin\omega_1\Delta t,\ \cos\omega_1\Delta t,\ \dots\big] \in \mathbb R^{2K},$$
        $$\mathrm{TE}(\Delta t) = W_2\,\mathrm{GELU}(W_1\phi(\Delta t) + b_1) + b_2 \in \mathbb R^{d},\qquad d = 128 .$$

        Note the **interleaved** order (sin, cos per frequency) — use `torch.stack([sin, cos], -1).flatten(-2)`.
        Band identity is a learned lookup `nn.Embedding(5, d, padding_idx=4)` (padding row fixed at zero).

        **Names matter** (the checkpoint loads into your module): buffer `omega`, MLP `proj = nn.Sequential(Linear, GELU, Linear)`.
        **Shapes:** `dt (B, L)` → `basis (B, L, 32)` → `forward (B, L, 128)`.
    '''),
    exercise(
        r'''
        class ContinuousTimeFourierEncoding(nn.Module):
            def __init__(self, d_model: int = 128, n_freq: int = 16, p_min: float = 0.5, p_max: float = 500.0):
                super().__init__()
                # Step 1: k = arange(n_freq); periods P_k (log-spaced); omega = 2*pi / P_k
                # Step 2: self.register_buffer("omega", omega)   (a buffer moves with .to(device) and is saved)
                # Step 3: self.proj = nn.Sequential(nn.Linear(2 * n_freq, d_model), nn.GELU(), nn.Linear(d_model, d_model))
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement ContinuousTimeFourierEncoding.__init__")

            def basis(self, dt: torch.Tensor) -> torch.Tensor:
                """(..., ) days -> (..., 2K) interleaved [sin, cos] features."""
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement basis")

            def forward(self, dt: torch.Tensor) -> torch.Tensor:
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement forward")


        def make_band_embedding(d_model: int = 128) -> nn.Embedding:
            """Learned g/r/i/z embeddings + a zero padding row (index 4)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement make_band_embedding")


        def time_band_embedding(time_enc, band_emb, dt, band, valid) -> torch.Tensor:
            """TE(dt) + E[band], with band replaced by the padding index 4 wherever valid is False -> (B, L, d)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement time_band_embedding")
        ''',
        r'''
        class ContinuousTimeFourierEncoding(nn.Module):
            def __init__(self, d_model: int = 128, n_freq: int = 16, p_min: float = 0.5, p_max: float = 500.0):
                super().__init__()
                k = torch.arange(n_freq, dtype=torch.float32)
                periods = p_min * (p_max / p_min) ** (k / (n_freq - 1))
                self.register_buffer("omega", 2 * math.pi / periods)
                self.proj = nn.Sequential(nn.Linear(2 * n_freq, d_model), nn.GELU(), nn.Linear(d_model, d_model))

            def basis(self, dt: torch.Tensor) -> torch.Tensor:
                ph = dt.unsqueeze(-1).float() * self.omega
                return torch.stack([ph.sin(), ph.cos()], -1).flatten(-2)

            def forward(self, dt: torch.Tensor) -> torch.Tensor:
                return self.proj(self.basis(dt))


        def make_band_embedding(d_model: int = 128) -> nn.Embedding:
            return nn.Embedding(5, d_model, padding_idx=PAD_BAND)


        def time_band_embedding(time_enc, band_emb, dt, band, valid) -> torch.Tensor:
            band = torch.where(valid, band, torch.full_like(band, PAD_BAND))
            return time_enc(dt) + band_emb(band)
        ''',
    ),
    hint("log-spacing and interleaving", r'''
        * `p_min * (p_max / p_min) ** (k / (K - 1))` gives `P_0 = p_min` and `P_{K-1} = p_max` exactly.
        * `dt.unsqueeze(-1) * self.omega` broadcasts `(B, L, 1) × (K,) → (B, L, K)`.
        * `torch.stack([s, c], -1)` → `(B, L, K, 2)`; `.flatten(-2)` → `(B, L, 2K)` = `[s0, c0, s1, c1, …]`.
        * `nn.Embedding(..., padding_idx=4)` initialises row 4 to zeros and never updates it.
    '''),
    check(r'''
        # ---- Self-check 3.1 (do not edit) ----------------------------------------------------------------
        te = ContinuousTimeFourierEncoding()
        P_k = (2 * math.pi / te.omega).numpy()
        assert np.isclose(P_k[0], 0.5) and np.isclose(P_k[-1], 500.0) and np.allclose(np.diff(np.log(P_k)), np.log(1000) / 15)
        assert "omega" in dict(te.named_buffers()) and "omega" not in dict(te.named_parameters()), "omega must be a buffer"
        dt = torch.tensor([[0.0, 1.3, -40.0], [250.0, 0.25, 7.0]])
        B_ = te.basis(dt)
        assert B_.shape == (2, 3, 32)
        assert torch.allclose(B_[..., 0], torch.sin(te.omega[0] * dt)) and torch.allclose(B_[..., 3], torch.cos(te.omega[1] * dt))
        out = te(dt); assert out.shape == (2, 3, 128)
        out.sum().backward(); assert all(p.grad is not None for p in te.parameters())
        sd = ckpt["state_dict"]
        te.load_state_dict({k[len("time_enc."):]: v for k, v in sd.items() if k.startswith("time_enc.")})   # names must match
        be = make_band_embedding()
        assert be.num_embeddings == 5 and torch.all(be.weight[4] == 0)
        valid = torch.tensor([[True, True, False], [True, False, False]])
        band = torch.tensor([[0, 3, 2], [1, 1, 0]])
        e = time_band_embedding(te, be, dt, band, valid)
        assert e.shape == (2, 3, 128) and torch.allclose(e[0, 2], te(dt)[0, 2]), "padded tokens get the zero band row"
        print("✓ Exercise 3.1 passed!")
    '''),
    code(r'''
        # ---- Visualise the Fourier basis (fast -> slow frequencies) ---------------------------------------
        te_vis = ContinuousTimeFourierEncoding()
        grid = torch.linspace(-150, 300, 900)
        basis = te_vis.basis(grid).numpy()
        fig, ax = plt.subplots(figsize=(12, 3.2))
        ax.imshow(basis.T, aspect="auto", cmap="RdBu_r", extent=[-150, 300, basis.shape[1], 0])
        ax.set(xlabel="Δt [days]", ylabel="sin/cos feature (fast → slow)", title="Continuous-time Fourier basis, periods 0.5 d … 500 d")
        plt.show()
    '''),

    # ------------------------------------------------------------------------------------- 3.2
    md(r'''
        ## Exercise 3.2 · Leakage-free 30% dynamic token masking

        For a light curve with $L$ epochs we draw a **fresh** random mask $M$ every time it is sampled (dynamic masking),
        $|M| = \max(1, \lfloor 0.3L\rfloor)$, capped so that at least 2 epochs stay visible. Let $U$ be the unmasked set.
        Every token $i$ gets 5 continuous features

        $$\mathbf u_i = \Big[\tfrac{f_i}{s},\ \tfrac{\sigma_i}{s},\ \operatorname{asinh}\!\big(\tfrac{f_i}{0.05\,s}\big),\ \operatorname{sign}(f_i)\ln\!\big(1+\tfrac{|f_i|}{\sigma_i}\big),\ \mathrm{clean}_i\Big],
          \qquad \Delta t_i = t_i - t_{\rm anchor},$$
        (first two clipped to $[-50, 50]$ and $[10^{-6}, 50]$), where — and this is the whole point —
        $$s = s_{\rm lc}(U) = \max\!\big(Q_{0.99}(\{|f_j|\}_{j\in U}\cup\{\sigma_j\}_{j\in U}), 10^{-3}\big), \qquad t_{\rm anchor} = t_{\arg\max_{j\in U} f_j/\sigma_j}$$
        are computed from **unmasked tokens only**, and so is the 12-d global observable vector `g_obs(U)` that conditions
        the `[CLS]` token (use the provided `gobs_from_tokens(mjd[U], band[U], flux_norm[U], fluxerr[U], s)`).

        **Why?** If $s$ came from all epochs, a *hidden* bright peak would still leak its amplitude through the
        denominator: every visible flux would look small, and the model could "reconstruct" the peak from the scale.
        Same for the anchor: hiding the peak but anchoring $\Delta t = 0$ on it reveals *when* the peak happened.
        The autograder multiplies a masked peak flux by **100×** and demands **bit-for-bit identical** visible inputs.

        Masked tokens keep their $(\Delta t_i, b_i)$ visible (the model must know *where* to reconstruct) but their
        feature embedding is replaced by a learned `[MASK]` vector: $\mathbf e_i = \mathbf m_{\rm [MASK]}$ for $i\in M$.
        (Their $\mathbf u_i$ is still computed with $s(U)$ — it is the reconstruction *target*.)

        **Shapes:** `tokenize_with_mask` returns `dt (L,) float32`, `band (L,) int64`, `u (L, 5) float32`,
        `gobs (12,) float32`, floats `s_lc`, `t_anchor`. `replace_masked_features(feat (B,L,d), masked (B,L), mask_vec (d,))`.
    '''),
    exercise(
        r'''
        TOKEN_FEATURES = ("flux_norm", "fluxerr_norm", "asinh_flux", "log_snr", "clean_flag")


        def draw_mask(n: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
            """Boolean mask with max(1, floor(ratio n)) True entries, but at least 2 epochs left visible."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement draw_mask")


        def tokenize_with_mask(mjd, band, flux, fluxerr, clean=None, masked=None) -> dict:
            """Token features with s_lc, t_anchor and g_obs computed from the UNMASKED epochs only."""
            # Step 1: cast to float64 / int64; U = ~masked (all True if masked is None); idx = flatnonzero(U)
            # Step 2: s from |flux[idx]| ∪ fluxerr[idx] (q99, floor 1e-3); t_anchor = mjd[idx][argmax(snr[idx])]
            # Step 3: u = [clip(f/s), clip(σ/s), asinh(f/(0.05 s)), sign(f) log1p(|f|/σ), clean]  -> float32 (L, 5)
            # Step 4: gobs = gobs_from_tokens(mjd[idx], band[idx], flux_norm[idx], fluxerr[idx], s)
            # Step 5: return dict(dt=(mjd - t_anchor).astype(float32), band=..., u=..., gobs=..., s_lc=s, t_anchor=t_anchor)
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement tokenize_with_mask")


        def replace_masked_features(feat: torch.Tensor, masked: torch.Tensor, mask_vec: torch.Tensor) -> torch.Tensor:
            """feat (B, L, d) with rows where masked is True replaced by mask_vec (d,)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement replace_masked_features")
        ''',
        r'''
        TOKEN_FEATURES = ("flux_norm", "fluxerr_norm", "asinh_flux", "log_snr", "clean_flag")


        def draw_mask(n: int, ratio: float, rng: np.random.Generator) -> np.ndarray:
            """Boolean mask with max(1, floor(ratio n)) True entries, but at least 2 epochs left visible."""
            k = min(max(1, int(math.floor(ratio * n))), n - 2)
            m = np.zeros(n, bool)
            if k > 0:
                m[rng.choice(n, k, replace=False)] = True
            return m


        def tokenize_with_mask(mjd, band, flux, fluxerr, clean=None, masked=None) -> dict:
            """Token features with s_lc, t_anchor and g_obs computed from the UNMASKED epochs only."""
            mjd, flux, fluxerr = (np.asarray(a, np.float64) for a in (mjd, flux, fluxerr))
            band = np.asarray(band, np.int64)
            n = len(mjd)
            clean = np.ones(n, np.float32) if clean is None else np.asarray(clean, np.float32)
            U = np.ones(n, bool) if masked is None else ~np.asarray(masked, bool)
            idx = np.flatnonzero(U)
            vals = np.concatenate([np.abs(flux[idx]), fluxerr[idx]])
            s = max(float(np.quantile(vals, 0.99)), 1e-3) if vals.size else 1.0
            t_anchor = float(mjd[idx][int(np.argmax(flux[idx] / fluxerr[idx]))]) if idx.size else 0.0
            fn = np.clip(flux / s, -50, 50).astype(np.float32)
            en = np.clip(fluxerr / s, 1e-6, 50).astype(np.float32)
            u = np.stack([fn, en, np.arcsinh(flux / (0.05 * s)).astype(np.float32),
                          (np.sign(flux) * np.log1p(np.abs(flux) / fluxerr)).astype(np.float32), clean], 1).astype(np.float32)
            gobs = gobs_from_tokens(mjd[idx], band[idx], fn[idx], fluxerr[idx], s)
            return {"dt": (mjd - t_anchor).astype(np.float32), "band": band, "u": u, "gobs": gobs, "s_lc": s, "t_anchor": t_anchor}


        def replace_masked_features(feat: torch.Tensor, masked: torch.Tensor, mask_vec: torch.Tensor) -> torch.Tensor:
            """feat (B, L, d) with rows where masked is True replaced by mask_vec (d,)."""
            return torch.where(masked.unsqueeze(-1), mask_vec.to(feat.dtype).expand_as(feat), feat)
        ''',
    ),
    hint("restricting every statistic to U", r'''
        * Index *once* with `idx = np.flatnonzero(~masked)` and compute `s`, the anchor and `g_obs` only from
          `flux[idx]`, `fluxerr[idx]`, `mjd[idx]`, `band[idx]` — but compute `u` and `dt` for **all** tokens.
        * `rng.choice(n, k, replace=False)` picks distinct indices.
        * `torch.where(cond[..., None], mask_vec.expand_as(feat), feat)` keeps gradients flowing into `mask_vec`.
    '''),
    check(r'''
        # ---- Self-check 3.2 (do not edit) ----------------------------------------------------------------
        rng = np.random.default_rng(0)
        for n in [3, 4, 10, 57, 256]:
            m = draw_mask(n, 0.30, rng)
            assert m.dtype == bool and m.sum() == min(max(1, int(0.3 * n)), n - 2) and (~m).sum() >= 2
        lc = store.get(cat[(cat.sntype == 1) & (cat.split == "val") & cat.nobs_clean.between(61, MAX_LEN)].snid.iloc[0])
        masked = draw_mask(len(lc), 0.30, np.random.default_rng(1))
        peak = int(np.argmax(lc.flux / lc.fluxerr)); masked[peak] = True
        f_boost = lc.flux.astype(np.float64).copy(); f_boost[peak] *= 100.0
        a = tokenize_with_mask(lc.mjd, lc.band, lc.flux, lc.fluxerr, lc.clean, masked)
        b = tokenize_with_mask(lc.mjd, lc.band, f_boost, lc.fluxerr, lc.clean, masked)
        assert a["u"].shape == (len(lc), 5) and a["u"].dtype == np.float32 and a["gobs"].shape == (12,)
        assert a["s_lc"] == b["s_lc"] and a["t_anchor"] == b["t_anchor"], "scale / anchor leak the masked peak!"
        diff = np.abs(a["u"][~masked] - b["u"][~masked]).max()
        assert diff == 0.0 and np.array_equal(a["dt"], b["dt"]) and np.array_equal(a["gobs"], b["gobs"]), "visible inputs must be bit-identical"
        naive = tokenize_with_mask(lc.mjd, lc.band, lc.flux, lc.fluxerr), tokenize_with_mask(lc.mjd, lc.band, f_boost, lc.fluxerr)
        assert naive[1]["s_lc"] != naive[0]["s_lc"], "without a mask, even the robust q99 scale sees the boosted peak"
        from decam_snia.features.normalization import tokenize as reference_tokenize      # cross-check vs project code
        ref = reference_tokenize(lc.mjd, lc.band, lc.flux, lc.fluxerr, lc.clean, ~masked)
        assert np.allclose(ref.u, a["u"]) and np.isclose(ref.s_lc, a["s_lc"]) and np.allclose(ref.gobs, a["gobs"]) and np.allclose(ref.dt, a["dt"])
        feat = torch.randn(2, 4, 8, requires_grad=True); mv = torch.zeros(8, requires_grad=True)
        mk = torch.tensor([[True, False, False, True], [False, False, False, False]])
        r = replace_masked_features(feat, mk, mv)
        assert torch.equal(r[0, 0], mv.detach()) and torch.equal(r[0, 1], feat[0, 1].detach()) and torch.equal(r[1], feat[1].detach())
        r.sum().backward(); assert mv.grad is not None and torch.all(feat.grad[0, 0] == 0)
        print(f"masked peak x100 -> max |Δ visible u| = {diff:.1f} | naive all-epoch q99 scale {naive[0]['s_lc']:.1f} -> "
              f"{naive[1]['s_lc']:.1f}, max scale {np.abs(lc.flux).max():.0f} -> {np.abs(f_boost).max():.0f} (both leak!)")
        print("✓ Exercise 3.2 passed!")
    '''),
    code(r'''
        # ---- Provided: crop, batch collation (padding) — glue code that calls YOUR tokenizer --------------
        def crop_indices(lc, max_len=MAX_LEN):
            """Keep at most max_len epochs closest in time to the highest-S/N epoch (index selection only)."""
            if len(lc) <= max_len:
                return np.arange(len(lc))
            t0 = lc.mjd[np.argmax(lc.flux / lc.fluxerr)]
            return np.sort(np.argsort(np.abs(lc.mjd - t0), kind="mergesort")[:max_len])

        def make_item(lc, masked=None, max_len=MAX_LEN):
            """Tokenize one LC. `masked` indexes the (cropped) epochs, i.e. has length min(len(lc), max_len)."""
            keep = crop_indices(lc, max_len)
            if masked is not None:
                masked = masked[: len(keep)]
            tok = tokenize_with_mask(lc.mjd[keep], lc.band[keep], lc.flux[keep], lc.fluxerr[keep], lc.clean[keep], masked)
            tok["masked"] = np.zeros(len(keep), bool) if masked is None else masked
            tok["snid"] = lc.snid
            return tok

        def collate(items):
            B, L = len(items), max(len(it["dt"]) for it in items)
            out = {"dt": torch.zeros(B, L), "band": torch.full((B, L), PAD_BAND, dtype=torch.long), "u": torch.zeros(B, L, 5),
                   "valid": torch.zeros(B, L, dtype=torch.bool), "masked": torch.zeros(B, L, dtype=torch.bool),
                   "gobs": torch.from_numpy(np.stack([(it["gobs"] - GOBS_MEAN) / GOBS_STD for it in items])).float(),
                   "snid": torch.tensor([it["snid"] for it in items])}
            for j, it in enumerate(items):
                n = len(it["dt"])
                out["dt"][j, :n] = torch.from_numpy(it["dt"]); out["band"][j, :n] = torch.from_numpy(it["band"])
                out["u"][j, :n] = torch.from_numpy(it["u"]); out["valid"][j, :n] = True
                out["masked"][j, :n] = torch.from_numpy(it["masked"])
            return out

        def to_device(batch, device=DEVICE):
            return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    '''),

    # ------------------------------------------------------------------------------------- 3.3
    md(r'''
        ## Exercise 3.3 · Pre-LN Transformer encoder, reconstruction head and the uncertainty-weighted Huber loss

        **Embedding** (per token, $d = 128$): $\mathbf e_i = \mathrm{LN}\big(\mathrm{MLP}_{\rm feat}(\mathbf u_i)\ [\text{or } \mathbf m_{\rm[MASK]}]
        + \mathrm{TE}(\Delta t_i) + \mathbf E[b_i]\big)$ with `feat_mlp = Sequential(Linear(5, d), GELU, Linear(d, d))`.
        Per-light-curve scaling removes absolute brightness, so a `[CLS]` token re-injects it through the standardised
        global observables: $\mathbf h^{(0)}_{\rm CLS} = \mathrm{LN}(\mathbf c_0 + W_g\,\mathbf g_{\rm obs})$.

        **Encoder:** 4 *Pre-LN* layers (`nn.TransformerEncoderLayer(d, 4, 512, 0.1, activation="gelu", batch_first=True,
        norm_first=True)`; Pre-LN = LayerNorm *before* attention/FFN, which trains stably without warm-up tricks), a
        `src_key_padding_mask` that is `True` on padding (the `[CLS]` slot is never padding), then a final LayerNorm:
        $[\mathbf h_{\rm CLS}, \mathbf H_{1:L}] = \mathrm{LN}(\mathrm{Encoder}([\mathbf h^{(0)}_{\rm CLS}; \mathbf e_{1:L}]))$.

        **Reconstruction head:** `recon_head = Sequential(Linear(d, d), GELU, Linear(d, 2))` → channel 0 is
        $\hat f_i$ (predicted `flux_norm`), channel 1 a log-scale (unused by the Huber loss).

        **Loss** on masked, valid positions $i \in M$ only, with targets $t_i = u_{i,0}$ and errors $e_i = u_{i,1}$:
        $$w_i = \mathrm{clip}\Big(\frac{1}{e_i^2 + 0.05^2},\,0.1,\,100\Big),\qquad
          \mathcal L = \frac{\sum_{i\in M} w_i\,\mathrm{Huber}_\delta(\hat f_i - t_i)}{\sum_{i\in M} w_i},\quad \delta = 0.5 .$$
        Noisy epochs are down-weighted (we should not be punished for failing to predict noise) and Huber is robust to
        un-flagged outliers.

        **Module names** (so the checkpoint loads): `feat_mlp, mask_vec, time_enc, band_emb, tok_norm, cls0, W_g,
        cls_norm, encoder, final_norm, recon_head`. Initialise `mask_vec` and `cls0` as `randn(d) * 0.02`.
        **Shapes:** `embed` → `x (B, L+1, d)`, `pad (B, L+1)`; `encode` → `h_cls (B, d)`, `H (B, L, d)`; `reconstruct` →
        two `(B, L)` tensors.
    '''),
    exercise(
        r'''
        class MaskedLightCurveTransformer(nn.Module):
            def __init__(self, d_model=128, n_heads=4, n_layers=4, dim_ff=512, dropout=0.1, n_freq=16, p_min=0.5,
                         p_max=500.0, n_feat=5, n_gobs=12, **_):
                super().__init__()
                # Step 1: token pieces: feat_mlp, mask_vec (nn.Parameter), time_enc (Ex 3.1), band_emb (Ex 3.1), tok_norm
                # Step 2: CLS pieces: cls0 (nn.Parameter), W_g = nn.Linear(n_gobs, d), cls_norm
                # Step 3: encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(..., norm_first=True), n_layers,
                #                                         enable_nested_tensor=False); final_norm; recon_head
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement MaskedLightCurveTransformer.__init__")

            def embed(self, batch: dict):
                """-> x (B, L+1, d) with CLS first, pad (B, L+1) True on padding."""
                # Step 1: feat = feat_mlp(u); feat = replace_masked_features(feat, batch["masked"], mask_vec)
                # Step 2: e = tok_norm(feat + time_band_embedding(time_enc, band_emb, dt, band, valid))
                # Step 3: cls = cls_norm(cls0 + W_g(gobs)); x = cat([cls[:, None], e], 1)
                # Step 4: pad = cat([zeros (B,1) bool, ~valid], 1)
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement embed")

            def encode(self, batch: dict):
                """-> (h_cls (B, d), H (B, L, d))."""
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement encode")

            def reconstruct(self, batch: dict):
                """-> (f_hat (B, L), log_scale_hat (B, L)) as float32."""
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement reconstruct")


        def uncertainty_weighted_huber(f_hat, target, target_err, masked, delta: float = 0.5) -> torch.Tensor:
            """Weighted Huber over positions where `masked` is True (returns 0.0 * f_hat.sum() if none)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement uncertainty_weighted_huber")
        ''',
        r'''
        class MaskedLightCurveTransformer(nn.Module):
            def __init__(self, d_model=128, n_heads=4, n_layers=4, dim_ff=512, dropout=0.1, n_freq=16, p_min=0.5,
                         p_max=500.0, n_feat=5, n_gobs=12, **_):
                super().__init__()
                self.feat_mlp = nn.Sequential(nn.Linear(n_feat, d_model), nn.GELU(), nn.Linear(d_model, d_model))
                self.mask_vec = nn.Parameter(torch.randn(d_model) * 0.02)
                self.time_enc = ContinuousTimeFourierEncoding(d_model, n_freq, p_min, p_max)
                self.band_emb = make_band_embedding(d_model)
                self.tok_norm = nn.LayerNorm(d_model)
                self.cls0 = nn.Parameter(torch.randn(d_model) * 0.02)
                self.W_g = nn.Linear(n_gobs, d_model)
                self.cls_norm = nn.LayerNorm(d_model)
                layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_ff, dropout, activation="gelu",
                                                   batch_first=True, norm_first=True)
                self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
                self.final_norm = nn.LayerNorm(d_model)
                self.recon_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2))

            def embed(self, batch: dict):
                feat = replace_masked_features(self.feat_mlp(batch["u"]), batch["masked"], self.mask_vec)
                e = self.tok_norm(feat + time_band_embedding(self.time_enc, self.band_emb, batch["dt"], batch["band"], batch["valid"]))
                cls = self.cls_norm(self.cls0 + self.W_g(batch["gobs"])).unsqueeze(1)
                x = torch.cat([cls, e], 1)
                pad = torch.cat([torch.zeros_like(batch["valid"][:, :1]), ~batch["valid"]], 1)
                return x, pad

            def encode(self, batch: dict):
                x, pad = self.embed(batch)
                h = self.final_norm(self.encoder(x, src_key_padding_mask=pad))
                return h[:, 0], h[:, 1:]

            def reconstruct(self, batch: dict):
                _, H = self.encode(batch)
                out = self.recon_head(H).float()
                return out[..., 0], out[..., 1]


        def uncertainty_weighted_huber(f_hat, target, target_err, masked, delta: float = 0.5) -> torch.Tensor:
            """Weighted Huber over positions where `masked` is True (returns 0.0 * f_hat.sum() if none)."""
            if masked.sum() == 0:
                return f_hat.sum() * 0.0
            f, t, e = f_hat[masked].float(), target[masked].float(), target_err[masked].float()
            w = (1.0 / (e ** 2 + 0.05 ** 2)).clamp(0.1, 100.0)
            return (w * F.huber_loss(f, t, reduction="none", delta=delta)).sum() / w.sum()
        ''',
    ),
    hint("padding masks and boolean indexing", r'''
        * PyTorch's `src_key_padding_mask` convention: **`True` = ignore this key**. Prepend a `False` column for `[CLS]`.
        * `f_hat[masked]` flattens the selected positions to a 1-D tensor — weights and targets must be indexed the same way.
        * `F.huber_loss(pred, target, reduction="none", delta=δ)` returns the per-element loss.
        * Pre-LN: `norm_first=True`. `enable_nested_tensor=False` avoids a warning with `norm_first`.
    '''),
    check(r'''
        # ---- Self-check 3.3 (do not edit) ----------------------------------------------------------------
        torch.manual_seed(0)
        model = MaskedLightCurveTransformer(**TCFG).to(DEVICE)
        assert model.encoder.layers[0].norm_first, "use Pre-LN layers (norm_first=True)"
        res = model.load_state_dict(ckpt["state_dict"], strict=False)
        head_keys = ("attn_pool.", "W_lat.", "lat_norm.", "cls_head.")         # latent/classifier head = Notebook 04
        assert not res.missing_keys, f"missing keys (check your module names): {res.missing_keys[:5]}"
        assert all(k.startswith(head_keys) for k in res.unexpected_keys), res.unexpected_keys
        model.eval()
        batch = to_device(collate([make_item(store.get(s), draw_mask(min(len(store.get(s)), MAX_LEN), 0.3, np.random.default_rng(3)))
                                   for s in cat[(cat.split == "val") & cat.has_valid_lc].snid.iloc[:6]]))
        with torch.no_grad():
            h_cls, H = model.encode(batch); f_hat, s_hat = model.reconstruct(batch)
        L = batch["dt"].shape[1]
        assert h_cls.shape == (6, 128) and H.shape == (6, L, 128) and f_hat.shape == (6, L) and s_hat.shape == (6, L)
        # end-to-end leakage test: boost a masked peak x100 -> identical reconstruction everywhere
        it_a, it_b = make_item(lc, masked), make_item(LightCurve(lc.snid, lc.mjd, lc.band, f_boost.astype(np.float32), lc.fluxerr, lc.clean, lc.detect), masked)
        with torch.no_grad():
            ra, rb = model.reconstruct(to_device(collate([it_a]))), model.reconstruct(to_device(collate([it_b])))
        assert torch.equal(ra[0], rb[0]), "the model output must not depend on masked fluxes at all"
        # loss
        fh = torch.tensor([[0.0, 1.0, 2.0, 5.0]], requires_grad=True); tg = torch.tensor([[0.0, 0.0, 2.0, 0.0]])
        er = torch.tensor([[0.1, 1.0, 0.01, 0.5]]); mk = torch.tensor([[True, True, True, False]])
        lval = uncertainty_weighted_huber(fh, tg, er, mk)
        w_ = np.clip(1 / (np.array([0.1, 1.0, 0.01]) ** 2 + 0.0025), 0.1, 100)
        hub = np.array([0.0, 0.5 * (1.0 - 0.25), 0.0])      # Huber_δ(x) = δ(|x| - δ/2) for |x| > δ  ->  0.375
        assert np.isclose(float(lval), (w_ * hub).sum() / w_.sum(), atol=1e-6)
        lval.backward(); assert fh.grad[0, 3] == 0, "unmasked positions must receive zero gradient"
        assert float(uncertainty_weighted_huber(tg, tg, er, mk)) == 0.0 and float(uncertainty_weighted_huber(fh, tg, er, torch.zeros_like(mk))) == 0.0
        print(f"encoder params: {sum(p.numel() for p in model.parameters()):,} | checkpoint loaded into YOUR class (head keys skipped: {len(res.unexpected_keys)})")
        print("✓ Exercise 3.3 passed!")
    '''),

    # ------------------------------------------------------------------------------------- 3.4
    md(r'''
        ## Exercise 3.4 · Pretraining loop, smoke run, and the pretrained checkpoint

        Implement (i) an `SSLDataset` whose `__getitem__` draws a **fresh** 30% mask every time (`deterministic=True`
        instead seeds the RNG with the `snid`, so the holdout loss is comparable across epochs), (ii) `ssl_batch_loss`,
        (iii) `pretrain_one_epoch` (AdamW step with gradient clipping at 1.0, optional per-step LR scheduler; return the
        list of per-batch losses), and (iv) `evaluate_ssl` (mean holdout loss, `model.eval()`, no gradients).

        **Smoke test:** a 2-layer model on 2,000 SSL-train light curves for 2 epochs — the loss must clearly drop.
        **Bridge:** then set `LOAD_PRETRAINED_CHECKPOINT = True` (default) to analyse the Stage-4 encoder (4 layers,
        60 epochs on 12,373 light curves, AdamW 3e-4, warm-up + cosine, bf16 on GPU) with **your** class:
        masked $griz$ reconstructions on Val light curves and unsupervised PCA / t-SNE of the encoder states.
    '''),
    exercise(
        r'''
        class SSLDataset(torch.utils.data.Dataset):
            def __init__(self, lcs, mask_ratio: float = 0.30, seed: int = 0, deterministic: bool = False):
                self.lcs, self.mask_ratio, self.seed, self.deterministic = lcs, mask_ratio, seed, deterministic
                self.rng = np.random.default_rng(seed)

            def __len__(self):
                return len(self.lcs)

            def __getitem__(self, i):
                # Step 1: lc = self.lcs[i]; n = min(len(lc), MAX_LEN)
                # Step 2: rng = default_rng(lc.snid + seed) if deterministic else self.rng
                # Step 3: return make_item(lc, draw_mask(n, self.mask_ratio, rng))
                # === YOUR CODE HERE ===
                raise NotImplementedError("TODO: Implement SSLDataset.__getitem__")


        def ssl_batch_loss(model, batch) -> torch.Tensor:
            """Reconstruct, then uncertainty_weighted_huber on (masked & valid) with targets u[...,0], errors u[...,1]."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement ssl_batch_loss")


        def pretrain_one_epoch(model, loader, optimizer, device=DEVICE, scheduler=None, clip: float = 1.0) -> list:
            """One epoch of masked pretraining; returns the per-batch training losses."""
            # model.train(); for batch in loader: to_device -> loss -> zero_grad -> backward -> clip -> step -> scheduler
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement pretrain_one_epoch")


        @torch.no_grad()
        def evaluate_ssl(model, loader, device=DEVICE) -> float:
            """Sample-weighted mean SSL loss over a loader (eval mode)."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement evaluate_ssl")
        ''',
        r'''
        class SSLDataset(torch.utils.data.Dataset):
            def __init__(self, lcs, mask_ratio: float = 0.30, seed: int = 0, deterministic: bool = False):
                self.lcs, self.mask_ratio, self.seed, self.deterministic = lcs, mask_ratio, seed, deterministic
                self.rng = np.random.default_rng(seed)

            def __len__(self):
                return len(self.lcs)

            def __getitem__(self, i):
                lc = self.lcs[i]
                n = min(len(lc), MAX_LEN)
                rng = np.random.default_rng(int(lc.snid) + self.seed) if self.deterministic else self.rng
                return make_item(lc, draw_mask(n, self.mask_ratio, rng))


        def ssl_batch_loss(model, batch) -> torch.Tensor:
            f_hat, _ = model.reconstruct(batch)
            return uncertainty_weighted_huber(f_hat, batch["u"][..., 0], batch["u"][..., 1], batch["masked"] & batch["valid"])


        def pretrain_one_epoch(model, loader, optimizer, device=DEVICE, scheduler=None, clip: float = 1.0) -> list:
            model.train()
            losses = []
            for batch in loader:
                loss = ssl_batch_loss(model, to_device(batch, device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                losses.append(float(loss))
            return losses


        @torch.no_grad()
        def evaluate_ssl(model, loader, device=DEVICE) -> float:
            model.eval()
            tot, n = 0.0, 0
            for batch in loader:
                b = to_device(batch, device)
                tot += float(ssl_batch_loss(model, b)) * len(b["dt"])
                n += len(b["dt"])
            return tot / max(n, 1)
        ''',
    ),
    hint("the standard PyTorch loop", r'''
        * `torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate)` — `collate` is provided.
        * Order inside the loop: `optimizer.zero_grad()` → `loss.backward()` → `clip_grad_norm_` → `optimizer.step()` →
          `scheduler.step()` (per step, not per epoch).
        * `float(loss)` (or `loss.item()`) detaches the value so you don't keep the graph alive.
    '''),
    check(r'''
        # ---- Self-check 3.4: a 2-epoch smoke run on 2,000 SSL-train light curves (do not edit) -------------
        from torch.utils.data import DataLoader
        ssl_ids, ho_ids = train_ids[~ho & ok3], train_ids[ho & ok3]
        lcs_small = store.get_many(np.random.default_rng(0).choice(ssl_ids, 2000, replace=False))
        lcs_ho = store.get_many(ho_ids[:300])
        ds = SSLDataset(lcs_small, seed=0)
        a1, a2 = ds[0], ds[0]
        assert not np.array_equal(a1["masked"], a2["masked"]), "dynamic masking: a fresh mask on every draw"
        dho = SSLDataset(lcs_ho, deterministic=True)
        assert np.array_equal(dho[0]["masked"], dho[0]["masked"]), "deterministic holdout masks"
        torch.manual_seed(0)
        smoke = MaskedLightCurveTransformer(**{**TCFG, "n_layers": 2}).to(DEVICE)
        dl = DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate, generator=torch.Generator().manual_seed(0))
        dlh = DataLoader(dho, batch_size=128, collate_fn=collate)
        opt = torch.optim.AdamW(smoke.parameters(), lr=3e-4, weight_decay=1e-2)
        t0 = time.time()
        ho_before = evaluate_ssl(smoke, dlh)
        ep_losses = [pretrain_one_epoch(smoke, dl, opt) for _ in range(2)]
        ho_after = evaluate_ssl(smoke, dlh)
        first, last = np.mean(ep_losses[0][:5]), np.mean(ep_losses[1][-5:])
        print(f"smoke run ({time.time() - t0:.0f}s on {DEVICE}): batch loss {first:.4f} -> {last:.4f} | holdout {ho_before:.4f} -> {ho_after:.4f}")
        assert len(ep_losses[0]) == len(dl) and last < 0.8 * first and ho_after < ho_before, "the loss must decrease"
        print("✓ Exercise 3.4 passed!")
    '''),
    md(r'''
        ### Checkpoint bridge — analyse the fully pretrained encoder with *your* model class
    '''),
    code(r'''
        LOAD_PRETRAINED_CHECKPOINT = True     # <- False: analyse your 2-epoch smoke model instead

        if LOAD_PRETRAINED_CHECKPOINT:
            enc = MaskedLightCurveTransformer(**TCFG).to(DEVICE)
            enc.load_state_dict(ckpt["state_dict"], strict=False)
        else:
            enc = smoke
        enc.eval()
        untrained = MaskedLightCurveTransformer(**TCFG).to(DEVICE).eval()
        ho_loss = {"untrained (random init)": evaluate_ssl(untrained, dlh), "your 2-epoch smoke model": ho_after,
                   "analysed encoder": evaluate_ssl(enc, dlh), "predict flux = 0 (Stage-4 holdout)": hist["holdout_loss_zero_predictor"]}
        display(pd.Series(ho_loss, name="SSL holdout loss (300 LCs, fixed masks)").round(4).to_frame())
        assert ho_loss["analysed encoder"] < ho_loss["untrained (random init)"]

        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(hist["epoch"], hist["train_loss"], label="train (dynamic masks)")
        ax.plot(hist["epoch"], hist["holdout_loss"], label="SSL holdout (fixed masks)")
        ax.axhline(hist["holdout_loss_zero_predictor"], color="k", ls="--", label="predict flux = 0")
        ax.set(xlabel="epoch", ylabel="weighted Huber", yscale="log", title="Stage-4 full pretraining (12,373 Train LCs, 60 epochs)")
        ax.legend(); plt.show()
    '''),
    code(r'''
        # ---- Masked griz reconstructions on Val light curves (never seen in pretraining) ------------------
        def recon_plot(snid, ax, ratio=0.3, seed=1):
            lc = store.get(snid)
            m = draw_mask(min(len(lc), MAX_LEN), ratio, np.random.default_rng(seed))
            it = make_item(lc, m)
            with torch.no_grad():
                f_hat = enc.reconstruct(to_device(collate([it])))[0][0].cpu().numpy()
            u = it["u"]
            for k in range(4):
                sel = it["band"] == k
                ax.errorbar(it["dt"][sel & ~m], u[sel & ~m, 0], u[sel & ~m, 1], fmt="o", ms=3, color=PL.BAND_COLORS[k], alpha=0.45)
                ax.errorbar(it["dt"][sel & m], u[sel & m, 0], u[sel & m, 1], fmt="o", mfc="none", ms=6, color=PL.BAND_COLORS[k])
                ax.plot(it["dt"][sel & m], f_hat[sel & m], "x", ms=7, mew=2, color=PL.BAND_COLORS[k], label="griz"[k])
            err = np.abs(f_hat[m] - u[m, 0]).mean()
            ax.set(xlim=(-80, 150), xlabel="Δt from unmasked anchor [d]", ylabel="flux / s_lc(U)",
                   title=f"{cat.set_index('snid').loc[snid, 'spec_subtype']} {snid}: mean |err| = {err:.3f}")
            return err

        val = cat[(cat.split == "val") & cat.has_valid_lc & (cat.nobs_clean > 50)]
        show = [val[val.sntype == 1].snid.iloc[1], val[val.sntype == 1].snid.iloc[2], val[val.sntype == 29].snid.iloc[0], val[val.sntype == 80].snid.iloc[0]]
        fig, axes = plt.subplots(2, 2, figsize=(13, 7))
        errs = [recon_plot(s, ax) for s, ax in zip(show, axes.flat)]
        axes.flat[0].legend(fontsize=8, title="× = prediction, ○ = hidden truth")
        plt.tight_layout(); plt.show()
    '''),
    code(r'''
        # ---- Unsupervised latent structure: PCA / t-SNE of [h_CLS || mean(H)] from YOUR encoder ----------
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        pool = cat[cat.split.isin(["val", "test"]) & cat.has_valid_lc]
        pool = pd.concat([pool[pool.spec_subtype_group != "Untyped"], pool[pool.spec_subtype_group == "Untyped"].sample(600, random_state=0)])
        feats = []
        with torch.no_grad():
            for a in range(0, len(pool), 128):
                b = to_device(collate([make_item(store.get(s)) for s in pool.snid.iloc[a:a + 128]]))
                h_cls, H = enc.encode(b)
                m = b["valid"].unsqueeze(-1).float()
                feats.append(torch.cat([h_cls, (H * m).sum(1) / m.sum(1)], -1).cpu().numpy())
        Zs = np.concatenate(feats)
        grp = pool.spec_subtype_group.to_numpy()
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        PL.plot_embedding_2d(PCA(2, random_state=0).fit_transform(Zs), grp, axes[0], "PCA — SSL encoder states (no labels used)")
        PL.plot_embedding_2d(TSNE(2, random_state=0, init="pca", perplexity=30).fit_transform(Zs), grp, axes[1], "t-SNE — SSL encoder states")
        plt.tight_layout(); plt.show()
        print(f"{len(pool):,} Val+Test objects embedded ({(grp != 'Untyped').sum()} spectroscopically typed) — Val/Test never seen in pretraining")
    '''),
    md(r'''
        ## Reflection (answer below in 2–4 sentences each)

        1. Explain in your own words how computing $s_{\rm lc}$ from *all* epochs would let the model cheat, and why the
           masked token's $(\Delta t, b)$ must nevertheless stay visible.
        2. Why log-spaced periods from 0.5 d to 500 d? What physical timescale would be unrepresentable with a 10–100 d range?
        3. Do the unsupervised encoder states separate SNe Ia from CC SNe and AGN in the t-SNE? What does that imply for
           a downstream classifier trained on only 356 labels?
        4. *(Instructor feedback item 2)* Argue why masked pretraining on real light curves is an appropriate extension
           of SuperNNova for DES (label scarcity, sim→real shift, irregular multi-band cadence).
    ''', solution=r'''
        ## Reflection — model answers

        1. A hidden bright peak would inflate $s_{\rm lc}$, making every *visible* flux small — the model could read the
           peak amplitude off the normalisation and "reconstruct" it without understanding the light curve (the ×100
           test shows the naive scale jumps by orders of magnitude). The masked token's $(\Delta t, b)$ is the *query*:
           the model must know *when* and *in which band* to predict; only the measured flux is hidden.
        2. 0.5 d resolves intra-night colour and DECam's near-simultaneous `griz`; ~20–60 d covers SN rise/decline;
           hundreds of days cover multi-season baselines and AGN variability. A 10–100 d range would alias the
           multi-year AGN behaviour and blur same-night colour information.
        3. Partially: SNe Ia form a dense region, AGN sit apart (long, stochastic), CC SNe overlap with Ia. The latent
           already encodes class-relevant structure *without labels*, so a small classifier needs far fewer labelled
           examples to draw the boundary — the reason the pretrained models beat scratch in Notebook 04.
        4. 97% of DES light curves are unlabelled; SNN on 356 labels overfits and sim-trained SNN suffers sim→real shift.
           Masked SSL learns from ~12k *real* DECam light curves (real cadence, noise, host residuals), and the
           irregular-token Transformer attends across bands/seasons directly instead of pivoting and zero-filling.
    '''),
]
