"""Notebook 01 — DES-SN5YR data exploration (Exercises 1.1–1.4)."""

from curriculum.builder import check, code, exercise, header, hint, md, setup_cell

STUDENT_NAME = "01_des_sn5yr_data_exploration.ipynb"
SOLUTION_NAME = "01_des_sn5yr_data_exploration_solution.ipynb"

INTRO = r'''
**Course:** Special Topics — AI in Particle Physics & Astrophysics · **Team:** Audrey Cole, Xander Hall, Daryna Yushchenko
**Estimated time:** 2–3 h · **Compute:** CPU laptop is fine (~1 min of total run time)

You will build, from first principles, the data layer that every later model depends on:

| Exercise | You implement | Why it matters |
|---|---|---|
| **1.1** | SNANA `HEAD`/`PHOT` FITS slicing, band normalisation, `PHOTFLAG` cleaning | One off-by-one error silently glues garbage rows onto *every* light curve |
| **1.2** | Safe flux scalings: `cosmo_quantile` and Lupton `asinh` magnitudes | ~29% of real epochs have **negative** flux — `log10` destroys them |
| **1.3** | The `0 / 1 / 2` label taxonomy from `SNTYPE` + `PROB_SNN` | Wrong labels = wrong science; ambiguous spectra must be isolated |
| **1.4** | Leak-free `SNID`-level stratified 70/15/15 split + $griz$ light-curve plots | Test-set leakage is the #1 way ML papers in astronomy go wrong |

**How each exercise works:** read the guidance → fill in every `# === YOUR CODE HERE ===` block (delete the
`raise NotImplementedError`) → run the **self-check** cell until it prints `✓ Exercise X.Y passed!` → open the
collapsible hint only if you are stuck. Everything you need is in `data/processed/` (built by
`scripts/build_dataset.py`); the raw FITS cells fall back to a synthetic SNANA table if `data/raw/` is absent.
'''

CELLS = [
    header(
        "# 01 · Exploring DES-SN5YR & Building a Leak-Free Catalog — *Student Assignment*\n\n" + INTRO,
        "# 01 · Exploring DES-SN5YR & Building a Leak-Free Catalog — **Answer Key / Reference Solution**\n\n"
        "> **Answer Key / Reference Solution.** This notebook is aligned 1-to-1 with "
        "`notebooks/01_des_sn5yr_data_exploration.ipynb` (same sections, exercise numbers, signatures and "
        "self-check cells). Instructors: use it for grading. Students: attempt the assignment first.\n\n" + INTRO,
    ),
    setup_cell(),
    code(r'''
        # ---- Provided: load the processed catalog + clean light-curve cache ------------------------------
        cat = pd.read_parquet(P.catalog)                       # 19,706 rows, one per DES transient
        store = LightCurveStore.from_path(P.cache)             # clean epochs only, sorted by (mjd, band)
        summary = json.loads((P.processed / "dataset_summary.json").read_text())
        print(f"catalog rows: {len(cat):,} | valid light curves: {len(store):,} | clean epochs: {len(store.mjd):,}")
        cat[["snid", "sntype", "spec_subtype", "prob_snn_main", "label", "field", "field_tier", "nobs_clean", "split"]].head()
    '''),

    # ------------------------------------------------------------------------------------- 1.1
    md(r'''
        ## Exercise 1.1 · Parsing SNANA `HEAD` / `PHOT` FITS tables

        DES ships its light curves in the SNANA format: a **HEAD** table (one row per transient, 19,706 rows) and a
        **PHOT** table (one row per epoch, *all transients concatenated*, 1,798,736 rows). Each HEAD row stores two
        pointers into PHOT, `PTROBS_MIN` and `PTROBS_MAX`, which are **1-based and inclusive** (FORTRAN heritage):

        $$\text{light curve}_i = \mathrm{PHOT}\big[\,\mathrm{PTROBS\_MIN}_i - 1\;:\;\mathrm{PTROBS\_MAX}_i\,\big] \quad(\text{0-based, end-exclusive}),\qquad \mathrm{PTROBS\_MAX}_i-\mathrm{PTROBS\_MIN}_i+1=\mathrm{NOBS}_i .$$

        SNANA also writes one **sentinel row** with `MJD = -777.0` (and `FLUXCAL = -777`) *right after* every light
        curve. An off-by-one error therefore glues a fake `-777` flux (and maybe the next object's first epoch!) onto
        every light curve — and a neural network will happily learn from it.

        **Pitfalls you must handle**

        * `SNID` and `BAND` are fixed-width, right-padded ASCII (`'1642082         '`, `'r                   '`, or
          `'DES-g   '` on other DES releases). Strip, drop an optional `DES-` prefix, lower-case, map
          `{g:0, r:1, i:2, z:3}`; anything else must raise `ValueError`.
        * `PHOTFLAG` is a bitmask. Bits 3–9 (`mask = 8+16+…+512 = 1016`) flag saturation, bad pixels and failed
          scene-model fits → reject if `PHOTFLAG & 1016 != 0`. Bit 12 (`4096`) marks a *detection* and is **kept**.
        * Also reject non-finite `FLUXCAL`/`FLUXCALERR`, `FLUXCALERR <= 0`, and `|FLUXCAL| >= 1e6`.
          **Never drop negative `FLUXCAL`** — it is real sky/host-subtraction noise (Exercise 1.2).

        **Shapes:** `phot` is a `DataFrame` with columns `MJD, BAND, PHOTFLAG, FLUXCAL, FLUXCALERR`; your
        `parse_lightcurve` returns a `DataFrame` with columns `mjd, band, band_id, fluxcal, fluxcalerr, photflag`,
        stably sorted by `(mjd, band_id)`, index reset.
    '''),
    code(r'''
        # ---- Provided: read the raw FITS tables *without* stripping strings (that's your job!) -----------
        from astropy.io import fits

        RAW = REPO / "data" / "raw" / "main"
        HEAD_COLS = ["SNID", "SNTYPE", "NOBS", "PTROBS_MIN", "PTROBS_MAX"]
        PHOT_COLS = ["MJD", "BAND", "PHOTFLAG", "FLUXCAL", "FLUXCALERR"]

        def read_fits_df(path, columns):
            with fits.open(path, memmap=False) as hdul:
                data = hdul[1].data
                out = {}
                for c in columns:
                    v = np.asarray(data[c])
                    out[c] = v if v.dtype.kind in "SU" else v.astype(v.dtype.newbyteorder("="))
            return pd.DataFrame(out)

        def synthetic_snana(store, cat, n=400, seed=0):
            """Fallback when data/raw is absent: rebuild a padded SNANA HEAD/PHOT pair from the cache."""
            rng = np.random.default_rng(seed)
            heads, rows, ptr = [], [], 1
            for s in cat.loc[cat.has_valid_lc, "snid"].iloc[:n]:
                lc = store.get(s)
                flag = np.where(rng.random(len(lc)) < 0.02, 32, 4096 * lc.detect)
                for j in range(len(lc)):
                    rows.append((lc.mjd[j], f"{'griz'[lc.band[j]]:<20s}", flag[j], lc.flux[j], lc.fluxerr[j]))
                rows.append((-777.0, f"{'-':<20s}", 0, -777.0, -777.0))
                heads.append((f"{s:<16d}", int(cat.set_index('snid').loc[s, 'sntype']), len(lc), ptr, ptr + len(lc) - 1))
                ptr += len(lc) + 1
            return pd.DataFrame(heads, columns=HEAD_COLS), pd.DataFrame(rows, columns=PHOT_COLS)

        if (RAW / "DES-SN5YR_DES_HEAD.FITS.gz").exists():
            head = read_fits_df(RAW / "DES-SN5YR_DES_HEAD.FITS.gz", HEAD_COLS)
            phot = read_fits_df(RAW / "DES-SN5YR_DES_PHOT.FITS.gz", PHOT_COLS)
            print("raw DES-SN5YR FITS loaded")
        else:
            head, phot = synthetic_snana(store, cat)
            print("data/raw absent -> synthetic SNANA tables rebuilt from the cache")
        print(f"HEAD {head.shape} | PHOT {phot.shape}")
        print("raw SNID:", repr(head.SNID.iloc[0]), "| raw BAND values:", sorted(set(phot.BAND.iloc[:5000])))
        r0 = head.iloc[0]
        display(head.head(3)); display(phot.iloc[int(r0.PTROBS_MAX) - 2 : int(r0.PTROBS_MAX) + 2])
    '''),
    exercise(
        r'''
        BAND_TO_ID = {"g": 0, "r": 1, "i": 2, "z": 3}
        PHOTFLAG_REJECT_MASK = 1016        # bits 3..9
        SENTINEL_MJD = -777.0


        def normalize_band(raw) -> str:
            """'DES-g   ' / b'z ' / 'R' -> 'g' / 'z' / 'r'. Raise ValueError for anything outside griz."""
            # Step 1: decode bytes to str (bytes.decode("ascii")) if needed.
            # Step 2: strip whitespace, drop an optional 'DES-' prefix (case-insensitive), lower-case.
            # Step 3: raise ValueError(f"unexpected band {raw!r}") unless the result is in BAND_TO_ID.
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement normalize_band")


        def slice_lightcurve(phot: pd.DataFrame, ptrobs_min: int, ptrobs_max: int, nobs: int | None = None) -> pd.DataFrame:
            """Rows of one light curve using SNANA's 1-based *inclusive* pointers.

            Must raise ValueError if (a) the pointers are out of range / empty, (b) the span != nobs (when given),
            or (c) any row inside the slice has MJD <= 0 (sentinel leakage).
            """
            # Step 1: convert to a 0-based, end-exclusive slice: start = ptrobs_min - 1, end = ptrobs_max.
            # Step 2: validate 0 <= start < end <= len(phot) and (end - start) == nobs.
            # Step 3: lc = phot.iloc[start:end]; raise ValueError if any lc["MJD"] <= 0.
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement slice_lightcurve")


        def clean_epoch_mask(lc: pd.DataFrame) -> np.ndarray:
            """Boolean keep-mask: MJD>0, PHOTFLAG & 1016 == 0, finite flux/err, FLUXCALERR>0, |FLUXCAL|<1e6.

            Negative FLUXCAL must be KEPT.
            """
            # Step 1: pull numpy arrays for MJD, PHOTFLAG (as int64), FLUXCAL, FLUXCALERR.
            # Step 2: combine the six conditions with & (use np.errstate(invalid="ignore") around comparisons).
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement clean_epoch_mask")


        def parse_lightcurve(head_row: pd.Series, phot: pd.DataFrame) -> pd.DataFrame:
            """HEAD row + PHOT table -> clean, sorted epoch table.

            Returns columns [mjd, band, band_id, fluxcal, fluxcalerr, photflag], stably sorted by (mjd, band_id).
            """
            # Step 1: slice with slice_lightcurve(phot, PTROBS_MIN, PTROBS_MAX, NOBS).
            # Step 2: apply clean_epoch_mask.
            # Step 3: normalise every BAND string and map to band_id.
            # Step 4: build the output DataFrame, sort_values(["mjd", "band_id"], kind="mergesort"), reset_index(drop=True).
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement parse_lightcurve")
        ''',
        r'''
        BAND_TO_ID = {"g": 0, "r": 1, "i": 2, "z": 3}
        PHOTFLAG_REJECT_MASK = 1016        # bits 3..9
        SENTINEL_MJD = -777.0


        def normalize_band(raw) -> str:
            """'DES-g   ' / b'z ' / 'R' -> 'g' / 'z' / 'r'. Raise ValueError for anything outside griz."""
            s = raw.decode("ascii") if isinstance(raw, bytes) else str(raw)
            s = s.strip()
            if s.upper().startswith("DES-"):
                s = s[4:]
            s = s.strip().lower()
            if s not in BAND_TO_ID:
                raise ValueError(f"unexpected band {raw!r}")
            return s


        def slice_lightcurve(phot: pd.DataFrame, ptrobs_min: int, ptrobs_max: int, nobs: int | None = None) -> pd.DataFrame:
            """Rows of one light curve using SNANA's 1-based *inclusive* pointers."""
            start, end = int(ptrobs_min) - 1, int(ptrobs_max)
            if start < 0 or end > len(phot) or end <= start:
                raise ValueError(f"invalid pointers PTROBS_MIN={ptrobs_min} PTROBS_MAX={ptrobs_max}")
            if nobs is not None and end - start != int(nobs):
                raise ValueError(f"pointer span {end - start} != NOBS {nobs}")
            lc = phot.iloc[start:end]
            if not (lc["MJD"].to_numpy() > 0).all():
                raise ValueError("sentinel / non-positive MJD row leaked into the light-curve slice")
            return lc


        def clean_epoch_mask(lc: pd.DataFrame) -> np.ndarray:
            """Boolean keep-mask: MJD>0, PHOTFLAG & 1016 == 0, finite flux/err, FLUXCALERR>0, |FLUXCAL|<1e6."""
            mjd = lc["MJD"].to_numpy(np.float64)
            flag = lc["PHOTFLAG"].to_numpy().astype(np.int64)
            f = lc["FLUXCAL"].to_numpy(np.float64)
            e = lc["FLUXCALERR"].to_numpy(np.float64)
            with np.errstate(invalid="ignore"):
                return ((mjd > 0) & ((flag & PHOTFLAG_REJECT_MASK) == 0) & np.isfinite(f) & np.isfinite(e)
                        & (e > 0) & (np.abs(f) < 1e6))


        def parse_lightcurve(head_row: pd.Series, phot: pd.DataFrame) -> pd.DataFrame:
            """HEAD row + PHOT table -> clean, sorted epoch table."""
            lc = slice_lightcurve(phot, head_row["PTROBS_MIN"], head_row["PTROBS_MAX"], head_row["NOBS"])
            lc = lc[clean_epoch_mask(lc)]
            band = np.array([normalize_band(b) for b in lc["BAND"]], dtype=object)
            out = pd.DataFrame({
                "mjd": lc["MJD"].to_numpy(np.float64),
                "band": band.astype(str),
                "band_id": np.array([BAND_TO_ID[b] for b in band], dtype=np.int64),
                "fluxcal": lc["FLUXCAL"].to_numpy(np.float64),
                "fluxcalerr": lc["FLUXCALERR"].to_numpy(np.float64),
                "photflag": lc["PHOTFLAG"].to_numpy().astype(np.int64),
            })
            return out.sort_values(["mjd", "band_id"], kind="mergesort").reset_index(drop=True)
        ''',
    ),
    hint("pointer arithmetic, bytes and bitmasks", r'''
        * 1-based inclusive `[a, b]` ↔ Python `slice(a - 1, b)`. Sanity check on the first HEAD row: you should get
          exactly `NOBS` rows and the *next* row (`phot.iloc[PTROBS_MAX]`) should be the `-777` sentinel.
        * `isinstance(raw, bytes)` → `raw.decode("ascii")`; `str.strip()`, `str.startswith`, `str.lower()`.
        * Bit test in NumPy: `(flag.astype(np.int64) & 1016) == 0`. Try `bin(1016)` and `bin(4096)` to see which
          bits are which.
        * `pd.DataFrame.sort_values([...], kind="mergesort")` is *stable* (ties keep file order).
    '''),
    check(r'''
        # ---- Self-check 1.1 (do not edit) ----------------------------------------------------------------
        phot_toy = pd.DataFrame({
            "MJD":        [100.0, 100.01, 101.0, -777.0, 200.0, 200.1, -777.0],
            "BAND":       ["DES-g   ", "DES-r   ", "i       ", "-       ", "z   ", "g   ", "-   "],
            "PHOTFLAG":   [0, 4096, 8, 0, 0, 0, 0],
            "FLUXCAL":    [-5.0, 10.0, 3.0, -777.0, 1.0, 2.0, -777.0],
            "FLUXCALERR": [1.0, 1.0, 1.0, -777.0, 1.0, 0.0, -777.0]})
        head_toy = pd.DataFrame({"SNID": ["11      ", "22      "], "NOBS": [3, 2], "PTROBS_MIN": [1, 5], "PTROBS_MAX": [3, 6]})

        assert normalize_band("DES-g   ") == "g" and normalize_band(b"z  ") == "z" and normalize_band("R") == "r"
        for bad in ["Y", "-", "DES-u"]:
            try:
                normalize_band(bad); raise AssertionError(f"normalize_band({bad!r}) should raise ValueError")
            except ValueError:
                pass
        assert len(slice_lightcurve(phot_toy, 1, 3, 3)) == 3
        for args in [(1, 4, None), (0, 3, None), (1, 3, 4), (5, 7, None)]:     # off-by-one / NOBS / sentinel
            try:
                slice_lightcurve(phot_toy, *args); raise AssertionError(f"slice_lightcurve{args} should raise ValueError")
            except ValueError:
                pass
        assert clean_epoch_mask(phot_toy.iloc[:3]).tolist() == [True, True, False], "PHOTFLAG 8 rejected, 4096 kept"
        p0, p1 = parse_lightcurve(head_toy.iloc[0], phot_toy), parse_lightcurve(head_toy.iloc[1], phot_toy)
        assert list(p0.columns) == ["mjd", "band", "band_id", "fluxcal", "fluxcalerr", "photflag"]
        assert p0.band.tolist() == ["g", "r"] and p0.fluxcal.iloc[0] == -5.0, "negative flux must be kept"
        assert len(p1) == 1 and p1.band.iloc[0] == "z", "FLUXCALERR=0 must be rejected"

        # Real data: zero sentinel leakage over ALL objects (vectorised) + agreement with the processed cache.
        start, end = head.PTROBS_MIN.to_numpy(np.int64) - 1, head.PTROBS_MAX.to_numpy(np.int64)
        assert np.array_equal(end - start, head.NOBS.to_numpy()), "PTROBS span must equal NOBS for every object"
        rows = np.concatenate([np.arange(a, b) for a, b in zip(start, end)])
        mjd_all = phot.MJD.to_numpy()
        n_leak = int((mjd_all[rows] == SENTINEL_MJD).sum())
        assert n_leak == 0 and (mjd_all[end[end < len(phot)]] == SENTINEL_MJD).all()
        n_checked = 0
        for i in range(300):
            snid = int(str(head.SNID.iloc[i]).strip())
            if snid not in store:
                continue
            mine, ref = parse_lightcurve(head.iloc[i], phot), store.get(snid)
            assert len(mine) == len(ref), f"SNID {snid}: {len(mine)} clean epochs vs {len(ref)} in the cache"
            assert np.allclose(mine.fluxcal, ref.flux, rtol=1e-5) and np.array_equal(mine.band_id, ref.band)
            n_checked += 1
        print(f"sentinel rows leaked into slices: {n_leak} | {n_checked} light curves match the processed cache")
        print("✓ Exercise 1.1 passed!")
    '''),
    code(r'''
        # ---- Explore: what fraction of epochs does each PHOTFLAG bit reject? (uses your clean_epoch_mask) ----
        flags = phot.PHOTFLAG.to_numpy().astype(np.int64)[rows]
        bits = pd.DataFrame({"bit": range(3, 13), "value": [1 << b for b in range(3, 13)]})
        bits["n_epochs_with_bit"] = [(flags & v != 0).sum() for v in bits.value]
        bits["action"] = np.where(bits.value & PHOTFLAG_REJECT_MASK, "REJECT", "keep")
        display(bits)
        fig, ax = plt.subplots(figsize=(8, 3.2))
        ax.bar(bits.bit.astype(str), bits.n_epochs_with_bit.clip(lower=1),
               color=np.where(bits.action == "REJECT", "#e63946", "#2a9d8f"))
        ax.set(yscale="log", xlabel="PHOTFLAG bit", ylabel="# epochs", title="PHOTFLAG bits set in DES-SN5YR epochs (red = rejected)")
        plt.show()
    '''),

    # ------------------------------------------------------------------------------------- 1.2
    md(r'''
        ## Exercise 1.2 · Negative fluxes: why bare `log10(FLUXCAL)` is forbidden

        Scene-modelling photometry subtracts a deep host-galaxy template. Before explosion — and for faint high-$z$
        events — the measured flux scatters **around zero**, so roughly 29% of clean epochs are *negative*. Those
        epochs are exactly the pre-explosion baseline that separates a supernova (flat, then rises) from an AGN
        (always variable). A bare $\log_{10}$ turns them into `NaN`/`-inf`.

        You will implement three safe alternatives:

        1. **`cosmo_quantile` scaling** (sign-preserving, linear). Per light curve, with fluxes $f_i$ and errors $\sigma_i$:
           $$s_{\rm lc} = \max\!\Big(Q_{0.99}\big(\{|f_i|\}\cup\{\sigma_i\}\big),\;10^{-3}\Big), \qquad \tilde f_i = \mathrm{clip}\!\left(\frac{f_i}{s_{\rm lc}}, -50, 50\right), \qquad \tilde\sigma_i = \mathrm{clip}\!\left(\frac{\sigma_i}{s_{\rm lc}}, 10^{-6}, 50\right).$$
           The 99th percentile (not the max!) makes the scale robust to a single un-flagged artifact spike.
        2. **Lupton `asinh` magnitudes ("Luptitudes"**, Lupton, Gunn & Szalay 1999). With DES's `FLUXCAL` zero point
           $\mathrm{ZP}=27.5$ and softening $b = 1.042\,\mathrm{median}(\sigma)$:
           $$\mu(f) = \mathrm{ZP} - \frac{2.5}{\ln 10}\left[\operatorname{asinh}\!\left(\frac{f}{2b}\right) + \ln b\right].$$
           For $f \gg b$ this equals the classical $m = 27.5 - 2.5\log_{10} f$; near $f=0$ it is *linear* and finite
           for negative $f$.

        **Shapes:** all functions take 1-D arrays of length $n$ (one light curve) and return arrays of length $n$
        (or a float for the scale). **Pitfall:** compute the quantile over the *concatenation* of `|flux|` and
        `fluxerr` (length $2n$), not over flux alone — otherwise pure-noise light curves get a tiny scale.
    '''),
    exercise(
        r'''
        def bare_log10_failure_fraction(flux: np.ndarray) -> float:
            """Fraction of epochs for which np.log10(flux) is NOT finite (NaN or -inf)."""
            # Step 1: with np.errstate(divide="ignore", invalid="ignore"): y = np.log10(flux)
            # Step 2: return the mean of ~np.isfinite(y) as a Python float.
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement bare_log10_failure_fraction")


        def cosmo_quantile_scale(flux: np.ndarray, fluxerr: np.ndarray, q: float = 0.99, floor: float = 1e-3) -> float:
            """s_lc = max(quantile_q(|f| ∪ σ), floor)."""
            # Step 1: vals = concatenate(|flux|, fluxerr)  (float64)
            # Step 2: return max(np.quantile(vals, q), floor) as float (return 1.0 for an empty light curve).
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement cosmo_quantile_scale")


        def cosmo_quantile_normalize(flux: np.ndarray, fluxerr: np.ndarray, clip: float = 50.0):
            """Return (flux_norm, fluxerr_norm, s_lc) using the clipping rules in the markdown above."""
            # Step 1: s = cosmo_quantile_scale(flux, fluxerr)
            # Step 2: fn = clip(flux / s, -clip, clip); en = clip(fluxerr / s, 1e-6, clip)
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement cosmo_quantile_normalize")


        def luptitude(flux: np.ndarray, fluxerr: np.ndarray, zp: float = 27.5, b: float | None = None) -> np.ndarray:
            """Lupton asinh magnitude; b defaults to 1.042 * median(fluxerr)."""
            # Step 1: choose the softening b.
            # Step 2: apply mu = zp - 2.5/ln(10) * (arcsinh(f / (2 b)) + ln(b)).
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement luptitude")
        ''',
        r'''
        def bare_log10_failure_fraction(flux: np.ndarray) -> float:
            """Fraction of epochs for which np.log10(flux) is NOT finite (NaN or -inf)."""
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.log10(np.asarray(flux, np.float64))
            return float(np.mean(~np.isfinite(y)))


        def cosmo_quantile_scale(flux: np.ndarray, fluxerr: np.ndarray, q: float = 0.99, floor: float = 1e-3) -> float:
            """s_lc = max(quantile_q(|f| ∪ σ), floor)."""
            vals = np.concatenate([np.abs(np.asarray(flux, np.float64)), np.asarray(fluxerr, np.float64)])
            if vals.size == 0:
                return 1.0
            return float(max(np.quantile(vals, q), floor))


        def cosmo_quantile_normalize(flux: np.ndarray, fluxerr: np.ndarray, clip: float = 50.0):
            """Return (flux_norm, fluxerr_norm, s_lc)."""
            s = cosmo_quantile_scale(flux, fluxerr)
            fn = np.clip(np.asarray(flux, np.float64) / s, -clip, clip)
            en = np.clip(np.asarray(fluxerr, np.float64) / s, 1e-6, clip)
            return fn, en, s


        def luptitude(flux: np.ndarray, fluxerr: np.ndarray, zp: float = 27.5, b: float | None = None) -> np.ndarray:
            """Lupton asinh magnitude; b defaults to 1.042 * median(fluxerr)."""
            f = np.asarray(flux, np.float64)
            b = 1.042 * float(np.median(fluxerr)) if b is None else float(b)
            return zp - 2.5 / np.log(10.0) * (np.arcsinh(f / (2.0 * b)) + np.log(b))
        ''',
    ),
    hint("quantiles, clipping and the asinh limit", r'''
        * `np.quantile(np.concatenate([np.abs(f), e]), 0.99)`; `np.clip(x, lo, hi)`.
        * Check the bright limit yourself: $\operatorname{asinh}(x) \approx \ln(2x)$ for $x \gg 1$, so
          $\operatorname{asinh}(f/2b) + \ln b \approx \ln f$ and $\mu \approx \mathrm{ZP} - 2.5\log_{10} f$.
        * The self-check injects a ×50 artifact spike into one epoch: a `max`-based scale jumps ×50, the q99 scale
          barely moves for well-sampled light curves.
    '''),
    check(r'''
        # ---- Self-check 1.2 (do not edit) ----------------------------------------------------------------
        frac = bare_log10_failure_fraction(store.flux)
        assert 0.25 < frac < 0.35, f"expected ~29% non-finite log10 values, got {frac:.3f}"
        assert bare_log10_failure_fraction(np.array([1.0, 10.0, -1.0, 0.0])) == 0.5
        f, e = np.array([-3.0, 1.0, 2.0, 100.0]), np.array([1.0, 1.0, 1.0, 1.0])
        assert np.isclose(cosmo_quantile_scale(f, e), np.quantile(np.r_[np.abs(f), e], 0.99))
        assert cosmo_quantile_scale(np.zeros(3), np.zeros(3)) == 1e-3, "floor must apply"
        fn, en, s = cosmo_quantile_normalize(f, e)
        assert np.all(np.sign(fn) == np.sign(f)) and fn.max() <= 50 and en.min() >= 1e-6

        big = cat[cat.has_valid_lc & (cat.nobs_clean > 200) & (cat.sntype == 1)].snid.iloc[0]
        lc = store.get(big)
        f_spike = lc.flux.astype(np.float64).copy(); f_spike[len(f_spike) // 2] = 50 * np.abs(f_spike).max()
        s0, s1 = cosmo_quantile_scale(lc.flux, lc.fluxerr), cosmo_quantile_scale(f_spike, lc.fluxerr)
        m0, m1 = np.abs(lc.flux).max(), np.abs(f_spike).max()
        assert s1 / s0 < 1.5 and m1 / m0 > 40, (s1 / s0, m1 / m0)

        mu = luptitude(lc.flux, lc.fluxerr)
        assert np.isfinite(mu).all(), "Luptitudes must be finite for negative fluxes"
        b = 1.042 * np.median(lc.fluxerr)
        bright = lc.flux > 100 * b
        if bright.any():
            assert np.allclose(mu[bright], 27.5 - 2.5 * np.log10(lc.flux[bright]), atol=0.01)
        assert np.all(np.diff(luptitude(np.linspace(-50, 500, 200), np.ones(200))) < 0), "mu must decrease with flux"
        print(f"bare log10 fails on {frac:.1%} of epochs | spike: q99 scale x{s1 / s0:.2f} vs max scale x{m1 / m0:.0f}")
        print("✓ Exercise 1.2 passed!")
    '''),
    code(r'''
        # ---- Visualise: S/N distribution, the log10 failure, and four flux representations of one SN Ia ----
        snr = store.flux / store.fluxerr
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
        axes[0].hist(np.clip(snr, -10, 30), bins=160, color="#457b9d"); axes[0].axvline(0, color="k")
        axes[0].set(title="Per-epoch S/N = FLUXCAL / FLUXCALERR (all clean epochs)", yscale="log", xlabel="S/N")
        axes[1].bar(["finite log10", "NaN / -inf"], [1 - frac, frac], color=["#2a9d8f", "#e63946"])
        axes[1].set(title="What bare log10(FLUXCAL) does", ylabel="fraction of epochs")
        plt.tight_layout(); plt.show()

        snid_ia = cat[(cat.sntype == 1) & (cat.nobs_clean > 60) & (cat.max_snr > 30)].snid.iloc[0]
        lc = store.get(snid_ia)
        t0 = cat.set_index("snid").loc[snid_ia, "peak_mjd_flux"]
        fn, en, s = cosmo_quantile_normalize(lc.flux, lc.fluxerr)
        reps = {"raw FLUXCAL": lc.flux, f"cosmo_quantile  (s_lc={s:.0f})": fn,
                "asinh(f / 0.05 s_lc)": np.arcsinh(lc.flux / (0.05 * s)), "Luptitude [mag]": luptitude(lc.flux, lc.fluxerr)}
        fig, axes = plt.subplots(1, 4, figsize=(19, 3.4))
        for ax, (name, y) in zip(axes, reps.items()):
            for k in range(4):
                m = lc.band == k
                ax.plot(lc.mjd[m] - t0, y[m], "o", ms=3, color=PL.BAND_COLORS[k], label="griz"[k])
            ax.set(title=f"SNID {snid_ia}: {name}", xlabel="days from peak", xlim=(-80, 150))
        axes[3].invert_yaxis(); axes[0].legend(ncol=4, fontsize=8)
        plt.tight_layout(); plt.show()
    '''),

    # ------------------------------------------------------------------------------------- 1.3
    md(r'''
        ## Exercise 1.3 · The `0 / 1 / 2` label taxonomy

        Only ~2.9% of DES transients have a spectrum. Our classes combine spectroscopic types (`SNTYPE`, from the
        HEAD table) with DES's own SuperNNova probability `PROB_SNN` (`prob_snn_main` in the catalog):

        | `SNTYPE` | category | `label` | flag |
        |---|---|---|---|
        | `{1 (SNIa), 4 (SNIa-pec)}` | `spec_ia` | **2** (spectroscopic SN Ia) | `is_spec_ia` |
        | `20..89` (SNII, SNIbc, SLSN, AGN, TDE, M-star, …) | `non_ia_strict` | **0** | `is_spec_non_ia` |
        | `120..189` (the same types with a `?`) | `non_ia_uncertain` | **0** | `is_spec_non_ia` |
        | `{5 (SNI), 101 (SNIa?)}` | `ambiguous` | **1** if `PROB_SNN ≥ 0.5` else **0** | `is_ambiguous_spec` |
        | `0` (untyped) | `untyped` | **1** if `PROB_SNN ≥ 0.5` else **0** | — |

        `PROB_SNN = NaN` (object never scored by DES) counts as **< 0.5**, i.e. label 0. Any other `SNTYPE` code is a
        data error → raise `ValueError`.

        **Why isolate the ambiguous rows?** The 59 `SNTYPE = 101` (`SNIa?`) objects are *not* listed in the upstream
        README table (it sums to 19,679 instead of 19,706). They must never be used as spectroscopic truth — but they
        make a great astrophysical sanity test later (Notebook 04). Expected counts on the real catalog:
        `is_spec_ia = 354`, `is_spec_non_ia = 154`, `is_ambiguous_spec = 60` (59 `SNIa?` + 1 `SNI`).

        **Shapes:** inputs are length-19,706 arrays; output is a `DataFrame` with the same row order and columns
        `label (int8), is_spec_ia, is_spec_non_ia, is_ambiguous_spec (bool)`.
    '''),
    exercise(
        r'''
        SPEC_IA_CODES = frozenset({1, 4})
        AMBIGUOUS_CODES = frozenset({5, 101})


        def sntype_category(code: int) -> str:
            """Return 'untyped' | 'spec_ia' | 'ambiguous' | 'non_ia_strict' | 'non_ia_uncertain'; ValueError otherwise."""
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement sntype_category")


        def assign_labels(sntype: np.ndarray, prob_snn: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
            """Vectorised 0/1/2 mapping (see the table above)."""
            # Step 1: categories = [sntype_category(c) for c in sntype]  (np.array of str)
            # Step 2: boolean flags is_spec_ia, is_spec_non_ia (strict | uncertain), is_ambiguous_spec.
            # Step 3: phot_pos = nan_to_num(prob_snn, nan=-1) >= threshold  (NaN -> NOT Ia)
            # Step 4: label = 0; label[is_spec_ia] = 2; label[(untyped | ambiguous) & phot_pos] = 1
            # Step 5: assert the three flags are mutually exclusive; return the DataFrame.
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement assign_labels")
        ''',
        r'''
        SPEC_IA_CODES = frozenset({1, 4})
        AMBIGUOUS_CODES = frozenset({5, 101})


        def sntype_category(code: int) -> str:
            """Return 'untyped' | 'spec_ia' | 'ambiguous' | 'non_ia_strict' | 'non_ia_uncertain'; ValueError otherwise."""
            code = int(code)
            if code == 0:
                return "untyped"
            if code in SPEC_IA_CODES:
                return "spec_ia"
            if code in AMBIGUOUS_CODES:
                return "ambiguous"
            if 20 <= code <= 89:
                return "non_ia_strict"
            if 120 <= code <= 189:
                return "non_ia_uncertain"
            raise ValueError(f"unreconciled SNTYPE code {code}")


        def assign_labels(sntype: np.ndarray, prob_snn: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
            """Vectorised 0/1/2 mapping."""
            cats = np.array([sntype_category(c) for c in np.asarray(sntype)])
            is_spec_ia = cats == "spec_ia"
            is_spec_non_ia = (cats == "non_ia_strict") | (cats == "non_ia_uncertain")
            is_ambig = cats == "ambiguous"
            phot_pos = np.nan_to_num(np.asarray(prob_snn, np.float64), nan=-1.0) >= threshold
            label = np.zeros(len(cats), np.int8)
            label[is_spec_ia] = 2
            label[((cats == "untyped") | is_ambig) & phot_pos] = 1
            assert not ((is_spec_ia & is_spec_non_ia) | (is_spec_ia & is_ambig) | (is_spec_non_ia & is_ambig)).any()
            return pd.DataFrame({"label": label, "is_spec_ia": is_spec_ia, "is_spec_non_ia": is_spec_non_ia,
                                 "is_ambiguous_spec": is_ambig})
        ''',
    ),
    hint("vectorising the rules", r'''
        * Build the category array once, then every flag is a single `==` comparison.
        * `np.nan_to_num(p, nan=-1.0) >= 0.5` maps every `NaN` to "not Ia" in one line.
        * Order matters when assigning `label`: spec Ia first, then the photometric rule only on untyped/ambiguous rows.
    '''),
    check(r'''
        # ---- Self-check 1.3 (do not edit) ----------------------------------------------------------------
        mine = assign_labels(cat.sntype.to_numpy(), cat.prob_snn_main.to_numpy())
        assert len(mine) == len(cat) and mine.label.dtype == np.int8
        for col in ["label", "is_spec_ia", "is_spec_non_ia", "is_ambiguous_spec"]:
            assert np.array_equal(mine[col].to_numpy(), cat[col].to_numpy()), f"column {col} disagrees with the catalog"
        assert mine.is_spec_ia.sum() == 354 and mine.is_spec_non_ia.sum() == 154 and mine.is_ambiguous_spec.sum() == 60
        assert mine.is_ambiguous_spec[cat.sntype.to_numpy() == 101].all() and (cat.sntype == 101).sum() == 59
        toy = assign_labels(np.array([0, 0, 1, 4, 29, 129, 101, 101, 5]), np.array([0.9, np.nan, 0.0, 0.1, 0.99, 0.9, 0.7, 0.2, np.nan]))
        assert toy.label.tolist() == [1, 0, 2, 2, 0, 0, 1, 0, 0]
        try:
            assign_labels(np.array([7]), np.array([0.5])); raise AssertionError("SNTYPE 7 must raise ValueError")
        except ValueError:
            pass
        print("label counts:", mine.label.value_counts().sort_index().to_dict())
        print("✓ Exercise 1.3 passed!")
    '''),
    code(r'''
        # ---- Visualise: the spectroscopic SNTYPE census and the class balance ----------------------------
        census = cat[cat.sntype != 0].groupby(["sntype", "spec_subtype"]).size().rename("n").reset_index().sort_values("n")
        cats_ = census.sntype.map(sntype_category)
        colors = cats_.map({"spec_ia": "#2a9d8f", "ambiguous": "#e9c46a", "non_ia_strict": "#e76f51", "non_ia_uncertain": "#f4a261"})
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
        axes[0].barh(census.spec_subtype, census.n, color=colors); axes[0].set_xscale("log")
        axes[0].set_title("Spectroscopic SNTYPE census (green Ia · yellow ambiguous · red/orange non-Ia)")
        vc = mine.label.value_counts().sort_index()
        axes[1].bar(["0 Non-Ia", "1 Phot. Ia", "2 Spec. Ia"], vc.values, color=["#264653", "#e9c46a", "#2a9d8f"])
        axes[1].set(yscale="log", title="Class balance (97% of labels are NOT spectroscopic!)")
        for x, v in enumerate(vc.values):
            axes[1].text(x, v * 1.1, f"{v:,}", ha="center")
        plt.tight_layout(); plt.show()
    '''),

    # ------------------------------------------------------------------------------------- 1.4
    md(r'''
        ## Exercise 1.4 · A leak-free stratified split + multi-band $griz$ light curves

        **Part A — the split.** Every model in this project is evaluated on a *locked* Test set. Two kinds of leakage
        would invalidate everything: (i) the **same object** in Train and Test, and (ii) **distribution shift**
        between splits (e.g. all deep-field objects in Train). We therefore split at the `SNID` level and stratify on
        the key $(\texttt{label}, \texttt{is\_spec\_non\_ia}, \texttt{field\_tier})$ — 8 strata. In each stratum of
        size $n$ (sorted by `snid` first so the result does not depend on row order), permute with a seeded RNG and
        allocate

        $$n_{\rm val} = \mathrm{round}(0.15\,n),\quad n_{\rm test} = \mathrm{round}(0.15\,n),\quad n_{\rm train} = n - n_{\rm val} - n_{\rm test}.$$

        Strata smaller than `min_stratum_size = 7` fall back to the coarser key $(\texttt{label}, \texttt{is\_spec\_non\_ia})$
        (none do on DES-SN5YR, but your code must handle it). **Do not** stratify by `field` and **never** feed
        `field`/`field_tier` to a model: deep fields (`C3`, `X3`) have different cadence and S/N, a classic shortcut.

        **Part B — the plot.** Write `plot_griz(lc, ax, t0, title)` drawing each DECam band in its own colour
        (`PL.BAND_COLORS[k]`) with error bars and a legend entry `"g"`, `"r"`, `"i"`, `"z"`. You'll use it to compare
        an SN Ia, an SN II and an AGN, and a *simulated* vs a *real* SN Ia.

        **Shapes:** `stratified_split` returns a `pd.Series` indexed like `cat` with values in `{"train","val","test"}`.
    '''),
    exercise(
        r'''
        def stratified_split(cat: pd.DataFrame, seed: int = 42, fractions=(0.70, 0.15, 0.15),
                             min_stratum_size: int = 7) -> pd.Series:
            """Deterministic SNID-level stratified split on (label, is_spec_non_ia, field_tier)."""
            # Step 1: build the fine key string per row, e.g. f"{label}|{int(is_spec_non_ia)}|{field_tier}".
            # Step 2: replace keys of strata with < min_stratum_size members by the coarse key f"{label}|{int(is_spec_non_ia)}|*".
            # Step 3: rng = np.random.default_rng(seed); loop over sorted(unique keys):
            #           idx = rows of that stratum sorted by snid; perm = idx[rng.permutation(len(idx))]
            #           n_val = round(f_val n), n_test = round(f_test n), n_train = n - n_val - n_test
            # Step 4: assign "train"/"val"/"test" into a Series indexed like cat; return it.
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement stratified_split")


        def plot_griz(lc: LightCurve, ax, t0: float | None = None, title: str | None = None):
            """Error-bar plot of a multi-band light curve: one colour + legend label per band present."""
            # Step 1: t0 defaults to lc.mjd.min(); x = lc.mjd - t0
            # Step 2: for k, name in enumerate("griz"): plot lc.flux / lc.fluxerr of band k with ax.errorbar(..., label=name)
            # Step 3: horizontal line at 0, axis labels, title, legend; return ax
            # === YOUR CODE HERE ===
            raise NotImplementedError("TODO: Implement plot_griz")
        ''',
        r'''
        def stratified_split(cat: pd.DataFrame, seed: int = 42, fractions=(0.70, 0.15, 0.15),
                             min_stratum_size: int = 7) -> pd.Series:
            """Deterministic SNID-level stratified split on (label, is_spec_non_ia, field_tier)."""
            lab = cat["label"].astype(int).astype(str)
            sn = cat["is_spec_non_ia"].astype(bool).astype(int).astype(str)
            fine = lab + "|" + sn + "|" + cat["field_tier"].astype(str)
            coarse = lab + "|" + sn + "|*"
            key = fine.where(fine.map(fine.value_counts()) >= min_stratum_size, coarse)
            split = pd.Series("", index=cat.index, dtype=object)
            rng = np.random.default_rng(seed)
            for k in sorted(key.unique()):
                idx = cat.index[key == k]
                idx = idx[np.argsort(cat.loc[idx, "snid"].to_numpy(), kind="mergesort")]
                perm = idx[rng.permutation(len(idx))]
                n = len(perm)
                n_val, n_test = int(round(n * fractions[1])), int(round(n * fractions[2]))
                n_tr = n - n_val - n_test
                split.loc[perm[:n_tr]] = "train"
                split.loc[perm[n_tr:n_tr + n_val]] = "val"
                split.loc[perm[n_tr + n_val:]] = "test"
            assert (split != "").all()
            return split


        def plot_griz(lc: LightCurve, ax, t0: float | None = None, title: str | None = None):
            """Error-bar plot of a multi-band light curve: one colour + legend label per band present."""
            t0 = float(lc.mjd.min()) if t0 is None else float(t0)
            for k, name in enumerate("griz"):
                m = lc.band == k
                if m.any():
                    ax.errorbar(lc.mjd[m] - t0, lc.flux[m], yerr=lc.fluxerr[m], fmt="o", ms=3.5, elinewidth=0.8,
                                color=PL.BAND_COLORS[k], label=name, alpha=0.85)
            ax.axhline(0, color="k", lw=0.6, alpha=0.5)
            ax.set(xlabel="days from t0", ylabel="FLUXCAL (ZP = 27.5)")
            if title:
                ax.set_title(title, fontsize=10)
            ax.legend(ncol=4, fontsize=8, loc="upper right")
            return ax
        ''',
    ),
    hint("stratified allocation and plotting", r'''
        * `fine.map(fine.value_counts())` gives each row the size of its own stratum.
        * Sorting by `snid` before permuting makes the split independent of the catalog's row order (the self-check
          shuffles the rows and expects the *same* assignment per `snid`).
        * Plotting: `ax.errorbar(x, y, yerr=e, fmt="o", color=..., label=...)`, then `ax.legend()`.
    '''),
    check(r'''
        # ---- Self-check 1.4 (do not edit) ----------------------------------------------------------------
        sp = stratified_split(cat)
        assert sp.index.equals(cat.index) and set(sp.unique()) == {"train", "val", "test"}
        assert cat.snid.is_unique, "each SNID appears in exactly one split by construction"
        sp2 = stratified_split(cat.sample(frac=1.0, random_state=7))
        assert (sp2.reindex(cat.index) == sp).all(), "split must not depend on row order"
        assert not (stratified_split(cat, seed=1) == sp).all(), "different seeds should give different splits"
        for k, g in cat.groupby(["label", "is_spec_non_ia", "field_tier"]):
            n = len(g); c = sp.loc[g.index].value_counts()
            assert c.get("val", 0) == round(0.15 * n) and c.get("test", 0) == round(0.15 * n), (k, c.to_dict())
        spec = cat.has_valid_lc & (cat.is_spec_ia | cat.is_spec_non_ia)
        trackA = {s: int((spec & (sp == s)).sum()) for s in ["train", "val", "test"]}
        assert abs(trackA["train"] - 356) <= 4 and abs(trackA["val"] - 76) <= 4 and abs(trackA["test"] - 76) <= 4, trackA
        fig, ax = plt.subplots(figsize=(5, 3))
        plot_griz(store.get(snid_ia), ax, title="self-check"); plt.close(fig)
        assert set(ax.get_legend_handles_labels()[1]) <= set("griz") and len(ax.get_legend_handles_labels()[1]) >= 2
        print("Track A (spectroscopic) counts with YOUR split:", trackA, "| official split:",
              {s: int((spec & (cat.split == s)).sum()) for s in ["train", "val", "test"]})
        print("✓ Exercise 1.4 passed!")
    '''),
    code(r'''
        # ---- Use your plot_griz: SN Ia vs SN II vs AGN (real DES), then simulated vs real SN Ia ------------
        from decam_snia.data.store import load_sim_sample

        def pick(mask, seed=0):
            sub = cat[mask & cat.has_valid_lc & (cat.nobs_clean > 40) & (cat.max_snr > 15)]
            return int(sub.sample(1, random_state=seed).snid.iloc[0])

        c = cat.set_index("snid")
        show = {"SN Ia (spec)": pick(cat.sntype == 1), "SN II (spec)": pick(cat.sntype == 29), "AGN (spec)": pick(cat.sntype == 80)}
        fig, axes = plt.subplots(1, 3, figsize=(18, 3.8))
        for ax, (name, s) in zip(axes, show.items()):
            plot_griz(store.get(s), ax, t0=c.loc[s, "peak_mjd_flux"], title=f"{name} — SNID {s} ({c.loc[s, 'field']})")
        axes[0].set_xlim(-60, 120); axes[1].set_xlim(-60, 200)
        plt.tight_layout(); plt.show()

        if P.sim_catalog.exists() and P.sim_lightcurves.exists():
            scat, sstore = load_sim_sample(P.sim_catalog, P.sim_lightcurves)
            sim_ia = scat[(scat.label_binary == 1) & (scat.nobs_clean > 40) & (scat.max_snr > 30)].sim_id.iloc[0]
            lc_sim = sstore.get(sim_ia)
            fig, axes = plt.subplots(1, 3, figsize=(18, 3.8))
            plot_griz(lc_sim, axes[0], t0=lc_sim.mjd[np.argmax(lc_sim.flux)], title="SIMULATED SN Ia (SNANA, DES-like)")
            plot_griz(store.get(snid_ia), axes[1], t0=c.loc[snid_ia, "peak_mjd_flux"], title=f"REAL SN Ia — SNID {snid_ia}")
            for a in axes[:2]:
                a.set_xlim(-60, 120)
            axes[2].hist(np.clip(store.flux / store.fluxerr, -8, 8), bins=120, density=True, alpha=0.6, label="real DES")
            axes[2].hist(np.clip(sstore.flux / sstore.fluxerr, -8, 8), bins=120, density=True, alpha=0.6, label="SNANA sim")
            axes[2].set(title="per-epoch S/N core: sims are 'too clean'", xlabel="S/N"); axes[2].legend()
            plt.tight_layout(); plt.show()
            print(f"{len(scat):,} simulated light curves ({int(scat.label_binary.sum()):,} Ia) — used ONLY for sim→real experiments")
        else:
            print("Simulation sample not found; run scripts/download_des_data.py --include-sim-sample && scripts/build_dataset.py --include-sim-sample --skip-download")
    '''),
    md(r'''
        ## Reflection (answer in a markdown cell below — 2–4 sentences each)

        1. Which fraction of epochs would a `log10` pipeline have thrown away, and which physical classes would lose
           the most information (think about pre-explosion baselines and AGN)?
        2. Why must the ambiguous `SNIa?` objects be excluded from spectroscopic *truth*, even though most of them are
           probably SNe Ia?
        3. Name one shortcut a classifier could learn if `field_tier` were a model input, and how stratifying the split
           on `field_tier` (without using it as a feature) protects the Test metrics.
        4. *(Instructor feedback item 1)* State precisely which data — observed or simulated — will be used for
           pretraining, training, validation and testing in Notebooks 02–04.
    ''', solution=r'''
        ## Reflection — model answers

        1. ~29% of clean epochs have `FLUXCAL < 0`; `log10` would drop them (or produce `NaN`). The losers are the
           pre-explosion baselines of every SN (which prove the source was *off* before it exploded) and the low states
           of AGN — exactly the information that separates a one-off explosion from a stochastic variable.
        2. A `?` type means the spectrum was inconclusive. Using them as truth would inject label noise into the tiny
           (76-object) Test set and bias Test metrics towards "easy" Ia; keeping them as a separate diagnostic lets us
           check that models score them as mostly-Ia *without* grading on them.
        3. Deep fields have ~3× deeper exposures and denser cadence, so "many high-S/N epochs ⇒ deep field ⇒ more
           likely to have a spectrum ⇒ Ia" is learnable. Stratifying keeps the deep/shallow mix identical across
           Train/Val/Test, and excluding `field_tier` from the inputs means the model must use the light curve itself.
        4. All headline models are pretrained (labels ignored), trained, validated and tested on **observed DES-SN5YR**
           light curves: SSL uses the 70% Train split only; supervised Track A uses the 356/76/76 spectroscopic objects
           of Train/Val/Test. The 8,944 **simulated** SNANA light curves are used only for the sim→real experiment
           (and the comparison plotted above), never mixed into real Val/Test.
    '''),
]
