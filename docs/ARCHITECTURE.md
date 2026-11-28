# System Architecture & Technical Specification: `decam-snia-classifier`

**Project:** Semi-Supervised Photometric Type Ia Supernova Classification on DECam / DES-SN5YR  
**Authors:** Audrey Cole, Xander Hall, Daryna Yushchenko (*Special Topics: AI in Particle Physics and Astrophysics*, 6 Nov 2026)  
**Upstream Reference:** [LITERATURE_AND_DATA_REVIEW.md](file:///home/hallflower/GitHub/decam-snia-classifier/docs/LITERATURE_AND_DATA_REVIEW.md)  
**Boundary Policy:** `/home/hallflower/GitHub/DECAM_FOLLOWUP_COSMOLOGY` is strictly **READ-ONLY**. All code, data, artifacts, notebooks, and tests live exclusively inside `/home/hallflower/GitHub/decam-snia-classifier`.

---

## 0. Executive Summary & Responses to Instructor Feedback

This document defines the complete, unambiguous software architecture, data contract, mathematical model specifications, anti-leakage experimental protocol, educational curriculum, and verification suite for `decam-snia-classifier`.

To ensure complete alignment with the course proposal and instructor review, the four core methodological questions are answered directly upfront and enforced throughout this specification:

1. **Observed vs. Simulated Data Usage (Pretraining, Training, Validation, Testing):**
   - **Primary Dataset = Observed DES-SN5YR DECam Light Curves:** We download all **19,706** official Scene Modelling Photometry (SMP) light curves from `des-science/DES-SN5YR` (`g, r, i, z` bands across 5 observing seasons and 10 DES-SN fields; **19,699** have $\ge 1$ clean epoch, totaling **1,761,813** clean epochs after `PHOTFLAG & 1016 == 0`). All headline models are pretrained, trained, validated, and tested on **real observed DECam data**, split deterministically at the `SNID` level into **70% Train (`13,794` LCs) / 15% Val (`2,956` LCs) / 15% Test (`2,956` LCs)**.
   - **Self-Supervised Pretraining (Inductive SSL):** The 30% Masked Light-Curve Transformer is pretrained **exclusively on the valid Train split** (`13,790` observed light curves, labels completely ignored; internally partitioned by deterministic `SNID` hash into `12,373` SSL-train and `1,417` SSL-holdout for early stopping). Validation and Test light curves are 100% unseen during pretraining.
   - **Supervised Classification, Validation & Testing:**
     - **Track A (Pure Spectroscopic Ground Truth — Primary Headline Benchmark):** Supervised fine-tuning and XGBoost training use **only** spectroscopically typed Train transients (`is_spec_ia | is_spec_non_ia`: **`356`** transients = `248` Spec Ia + `108` Spec Non-Ia). Model selection, early stopping, threshold tuning (`tau*`), and probability calibration use only the spectroscopic Val split (**`76`** transients = `53` Spec Ia + `23` Spec Non-Ia). Final evaluation is strictly locked to the held-out spectroscopic Test split (**`76`** transients = `53` Spec Ia + `23` Spec Non-Ia, of which `4` negatives are `?` uncertain non-Ia codes; the `strict_non_ia` `n=72` and `normal_ia_only` sensitivity subsets are reported alongside). The `60` ambiguous spectra (`59` `SNIa?` + `1` `SNI`) are excluded from Track A truth and scored separately as an astrophysics diagnostic.
     - **Track B (Semi-Supervised & 3-Class Photometric Ia Regime):** Incorporates DES photometric SNe Ia (`Class 1`) and untyped `Class 0` Train light curves (`~13,750` weighted Train objects, excluding `is_ambiguous_spec`) with confidence sample weights, evaluated on the **same locked 76-object spectroscopic Test ground truth** (zero pseudo-labels in headline test truth!) plus 3-class macro-F1 and official `PROB_SNN` concordance diagnostics.
   - **Optional Simulated DES-like Data (`--include-sim-sample`):** An optional CLI flag downloads 1 SN Ia simulation shard (`PIP_D5YR_SIM_V2_DATADESSIM_4D_P21-0001`) and 1 Non-Ia simulation directory (`PIP_D5YR_SIM_V2_DATADESSIM_CC-0001`, 4 CC sub-models) from Zenodo `12720778` (`1_SIMULATIONS/`), yielding **8,944** simulated light curves (`2,829` Ia + `6,115` Non-Ia). These shards are used strictly for **sim-vs-real domain-shift visualizations, educational notebook comparisons, and the sim→real SuperNNova transfer benchmark**, and are **never** mixed into real observed Val or Test sets.

2. **Why Masked Transformer Pretraining + XGBoost Is an Appropriate Extension of SuperNNova:**
   - **Extreme Real-Data Label Scarcity (97.12% Unlabeled):** Only **508** of 19,706 observed DES-SN5YR transients have primary spectroscopic labels (`354` Spec Ia + `154` Spec Non-Ia [`129` strict + `25` `?`], plus `60` ambiguous `SNIa?`/`SNI`). Training deep sequence models from scratch on `356` labeled real light curves overfits severely, while training SuperNNova exclusively on SNANA simulations introduces **sim-to-real domain shift** (unmodeled bright-host subtraction residuals, AGN/TDE/M-star contaminants, non-Gaussian error tails, DCR/fringing residuals).
   - **Self-Supervised Representation Learning on Real DECam Cadence:** 30% masked pretraining on `12,373` real Train light curves (`+1,417` SSL-holdout) forces the Transformer to learn authentic DECam $griz$ color evolution, SN rise/decline morphology, seasonal gaps, and noise structure directly from real data without requiring spectra.
   - **Native Irregular Multi-Band Attention:** Unlike SuperNNova's nightly pivoting into fixed-width imputed vectors, an irregular `(t, band, flux, fluxerr)` Transformer with continuous Fourier time encoding relates arbitrary observations across bands and multi-season baselines directly via self-attention.
   - **Complementary Strength of XGBoost on Small-$N$ Tabular + Latent Features:** Gradient-boosted trees (`XGBoost`) excel in the small-sample ($N_{\text{train,spec}} = 356$) regime, fuse learned sequence embeddings $\mathbf{z}$ cleanly with global observable photometric scale features $\mathbf{g}_{\text{obs}}$, natively handle missing band summaries (`NaN`), resist overfitting under strong depth/L1/L2 regularization, and provide exact **TreeSHAP** interpretability to verify physical decision criteria rather than survey shortcuts.

3. **Exact Mathematical & Programmatic Definition of the Transformer Latent Vector $\mathbf{z}(X)$:**
   - Given valid contextualized epoch states $\mathbf{H}_{1:L} \in \mathbb{R}^{L \times 128}$ and `[CLS]` state $\mathbf{h}_{\text{CLS}} \in \mathbb{R}^{128}$ from the Pre-LN Transformer Encoder, the fixed-dimensional latent vector passed to XGBoost is:
     $$\mathbf{z}(X) = \mathrm{LayerNorm}\!\left(W_{\text{lat}} \big[\mathbf{h}_{\text{CLS}} \;\|\; \mathrm{AttnPool}(\mathbf{H}_{1:L}) \;\|\; \mathrm{MeanPool}(\mathbf{H}_{1:L})\big] + \mathbf{b}_{\text{lat}}\right) \in \mathbb{R}^{64}$$
     implemented by `MaskedLightCurveTransformer.encode_latent(batch)` (full specification in Section 4.2.5), evaluated across three complementary protocols: **aligned 5-fold OOF** (`tfx_pretrained_xgb`, M6), **strictly fold-decoupled paired 5-fold ensemble** (`tfx_pretrained_xgb_paired`), and **zero-drift frozen SSL control** (`tfx_frozen_xgb`).

4. **Benchmarks & Evaluation Metrics:**
   - A 7-model controlled benchmark suite (3 SuperNNova RNN variants, Scratch Transformer+XGBoost, Pretrained Transformer+Linear, Pretrained Transformer+XGBoost, Tabular-Summary XGBoost) plus paired-ensemble / frozen controls and official DES reference probabilities (`PROB_SNNTRAINV19_z_TRAINDES_V19`, `Moller2024`, `PROB_SCONE`, `PROB_SNIRFV19`).
   - Evaluated on **ROC-AUC**, **PR-AUC**, **SN Ia Purity**, **Efficiency**, **F1**, **Purity @ 90% and 95% Efficiency**, **Brier Score**, **ECE**, **Predictive Entropy & Epistemic BALD MI** (OOD detection on AGN/SLSN/TDE/M-Star) + **SSL reconstruction error**, **shallow vs. deep field stratification**, **strict-non-Ia / normal-Ia sensitivity**, **stratified bootstrap 95% CIs + paired bootstrap $\Delta\text{AUC}$**, and **early-epoch partial light-curve truncation** (both causal `trigger/first_detect + {3, 7, 14, 30} d` and peak-relative `peak + {0, +5, +15} d`).

---

## 1. Repository & Package Layout

The repository uses a clean `src/` layout installable in editable mode (`pip install -e ".[dev]"`), separating reusable library code (`src/decam_snia/`), reproducible CLI orchestration (`scripts/`), educational notebooks (`notebooks/`), and automated unit/integration tests (`tests/`).

```text
decam-snia-classifier/
├── pyproject.toml                           # PEP 621 package metadata, dependencies, pytest/ruff config
├── .gitignore                               # Anchored `/data/` and `/artifacts/` (never unanchored `data/`)
├── README.md                                # Project overview, quickstart, reproducible commands
├── docs/
│   ├── LITERATURE_AND_DATA_REVIEW.md        # Foundational literature & DES-SN5YR data discovery
│   ├── ARCHITECTURE.md                      # This architectural specification
│   └── PROJECT_REPORT_GUIDE.md              # Verified numbers, figures & report-ready analysis guide
├── src/
│   └── decam_snia/
│       ├── __init__.py                      # Package version, public API exports, global seed helper
│       ├── config.py                        # Dataclass configs (Paths, RNN, Transformer, SSL, Finetune, XGB, Eval) + YAML I/O
│       ├── io_utils.py                      # Shared artifact I/O, standardized prediction parquet + registry.json
│       ├── data/
│       │   ├── __init__.py
│       │   ├── download.py                  # GitHub main + tag 1.3 fetcher + Zenodo HttpRangeFile extractor
│       │   ├── parser.py                    # SNANA HEAD/PHOT FITS parser (PTROBS_MIN/MAX, -777.0, BAND norm, PHOTFLAG)
│       │   ├── catalog.py                   # Metadata parsers (DES_classification, Moller2024, HD, Dovekie SN:), SNTYPE audit, 0/1/2 taxonomy
│       │   ├── build.py                     # End-to-end dataset builder (real + optional sim shards) & manifest writer
│       │   ├── splits.py                    # Deterministic SNID-level 70/15/15 stratified split + K-fold CV
│       │   ├── store.py                     # CSR LightCurveStore (`sequences_cache.pt`) & sim-sample loader
│       │   ├── dataset.py                   # PyTorch Datasets & collate_fns
│       │   └── tracks.py                    # Track A / Track B masks, confidence weights, class balancing, SNIa? diagnostic
│       ├── features/
│       │   ├── __init__.py
│       │   ├── normalization.py             # cosmo_quantile, cosmo, global scalers + unmasked-only SSL tokenize()
│       │   ├── supernnova_features.py       # Nightly Δt<=0.1d pivoting, min-err tie-break, band-observed indicators, host_context
│       │   ├── tabular_features.py          # 28 redshift-free photometric summary features, g_obs (12-D), validate_model_inputs
│       │   └── augmentation.py              # Optional DECam robustness jitter (flux scale, baseline, epoch drop)
│       ├── models/
│       │   ├── __init__.py
│       │   ├── supernnova_rnn.py            # SuperNNovaBaselineRNN, LockedDropout, SuperNNovaMCDropoutRNN
│       │   ├── supernnova_bbb.py            # BayesLinear, BayesGRUCell/LSTMCell, Blundell prior, SuperNNovaBBBRNN
│       │   ├── transformer.py               # ContinuousTimeFourier, MaskedLightCurveTransformer, encode_latent()
│       │   └── xgboost_hybrid.py            # XGBoostClassifierWrapper, OOF latent builder, calibration, TreeSHAP
│       ├── training/
│       │   ├── __init__.py
│       │   ├── train_rnn.py                 # Unified training loop for Baseline, MC-Dropout, and BBB ELBO + RNNPredictor
│       │   ├── pretrain_transformer.py      # 30% dynamic masked SSL pretraining (inductive, unmasked scaling)
│       │   ├── finetune_transformer.py      # Track A 5-fold OOF fine-tuning + latent alignment & MC-dropout
│       │   └── train_xgboost.py             # XGBoost feature ladder, host-z matrix, fit_xgb, oof_xgb
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── metrics.py                   # ROC-AUC, PR-AUC, Purity@Eff, F1, Brier, ECE, bootstrap CIs
│       │   ├── uncertainty.py               # MC predictive mean/std, Predictive Entropy, BALD MI, OOD AUC
│       │   ├── early_epoch.py               # Causal (trigger/detect) & peak-relative prefix truncation
│       │   └── benchmarks.py                # Evaluator, load_predictor, shallow/deep breakdown, DES concordance
│       └── plotting.py                      # Publication-grade Matplotlib/Seaborn visualizers for scripts & notebooks
├── scripts/
│   ├── download_des_data.py                 # CLI: downloads all required files (+ optional --include-sim-sample)
│   ├── build_dataset.py                     # CLI: parses FITS/CSVs, reconciles SNTYPE, builds parquet + cache + manifest
│   ├── train_supernnova.py                  # CLI: trains Baseline, MC-Dropout, and BBB SuperNNova models (+ Track B + sim→real)
│   ├── pretrain_transformer.py              # CLI: runs inductive 30% masked SSL pretraining on Train split
│   ├── train_transformer_xgb.py             # CLI: runs 5-fold OOF fine-tuning + XGBoost hybrid (aligned/paired/frozen) + ablations
│   ├── run_benchmarks.py                    # CLI: evaluates all models + early-epoch + OOD + plots/tables
│   ├── build_curriculum_notebooks.py        # CLI: generates 2-tier student + solution notebooks from scripts/curriculum/
│   └── curriculum/                          # Single source of truth for the 4-notebook 2-tier curriculum
│       ├── __init__.py
│       ├── builder.py                       # Shared notebook emission helpers (student scaffolds vs. solution cells)
│       ├── nb01.py                          # Spec for Notebook 01 (data exploration & leak-free catalog)
│       ├── nb02.py                          # Spec for Notebook 02 (SuperNNova recreation & Bayesian uncertainty)
│       ├── nb03.py                          # Spec for Notebook 03 (30% masked Transformer SSL)
│       └── nb04.py                          # Spec for Notebook 04 (OOF latent z + XGBoost + TreeSHAP + benchmarks)
├── notebooks/                               # 2-tier curriculum (student assignments + executed answer key)
│   ├── 01_des_sn5yr_data_exploration.ipynb  # Student assignment (unexecuted scaffolds + assert self-checks)
│   ├── 02_supernnova_recreation.ipynb
│   ├── 03_masked_transformer_pretraining.ipynb
│   ├── 04_transformer_xgboost_and_benchmarks.ipynb
│   └── solutions/                           # Fully solved & executed answer key (inline plots + passed checks)
│       ├── 01_des_sn5yr_data_exploration_solution.ipynb
│       ├── 02_supernnova_recreation_solution.ipynb
│       ├── 03_masked_transformer_pretraining_solution.ipynb
│       └── 04_transformer_xgboost_and_benchmarks_solution.ipynb
├── tests/
│   ├── conftest.py                          # Synthetic SNANA FITS + light-curve fixtures (fast, offline)
│   ├── test_data_pipeline.py                # Slicing, -777.0 sentinel, PHOTFLAG, SNTYPE audit, split anti-leakage
│   ├── test_models.py                       # Forward/backward shapes, unmasked-only SSL scaling, BBB KL, encode_latent
│   ├── test_evaluation.py                   # Metrics, Purity@Eff, ECE/Brier, BALD MI, early-epoch prefix truncation
│   └── test_notebooks_structure.py          # 1-to-1 structural & self-check alignment between student & solution tiers
├── data/                                    # Gitignored (`/data/`): downloaded raw files & processed tables
│   ├── raw/
│   │   ├── main/                            # DES-SN5YR main (Dovekie HEAD/PHOT, 17,733-row classification, Dovekie meta)
│   │   ├── tag_1_3/                         # DES-SN5YR tag 1.3 (1,635-row 5-clf, Moller2024 no-z, HD+MetaData)
│   │   └── simulations/                     # Optional (--include-sim-sample): SNIa + 4 CC SNANA shards
│   └── processed/
│       ├── catalog.parquet (+ catalog.csv)  # Unified 19,706-row metadata, labels, splits, provenance
│       ├── lightcurves.parquet              # Cleaned epoch-level photometry table (1,761,813 clean rows)
│       ├── sequences_cache.pt               # CSR tensor cache (19,699 valid LCs; 7 zero-clean-epoch objects)
│       ├── splits.json                      # Serialized SNID split/fold assignments
│       ├── sim_sample_{catalog,lightcurves}.parquet # Optional: 8,944 DES SNANA simulated LCs
│       └── dataset_summary.json             # Audited manifest: SHA-256s, SNTYPE reconciliation, split counts
└── artifacts/                               # Gitignored (`/artifacts/`): checkpoints, predictions, metrics, figures
    ├── supernnova/                          # {models,histories}/, sim_transfer.json, summary.json
    ├── transformer_ssl/                     # pretrained_encoder.pt, history.json, recon_error.parquet
    ├── transformer_xgb/                     # models/, oof_latents.npz, latent_alignment.json, feature_ladder.json
    ├── predictions/                         # Standardized <model>.parquet + registry.json
    └── benchmarks/                          # summary.csv, summary_all.csv, early_epoch.csv, metrics.json, figures/
```

### 1.1 `pyproject.toml` Specification
- **Build backend:** `setuptools>=68.0` (`setuptools.build_meta`), package discovery in `src/`.
- **Python requirement:** `>=3.10` (verified on Python `3.11.18` in `.venv`).
- **Core runtime dependencies** (all verified installed in `.venv`):
  - `numpy>=1.26`, `scipy>=1.11`, `pandas>=2.1`, `pyarrow>=14.0`
  - `astropy>=6.0` (SNANA FITS reading)
  - `torch>=2.2` (verified `2.5.1+cu124`; code auto-selects `cuda` if available else `cpu`)
  - `scikit-learn>=1.4`, `xgboost>=2.1` (verified `3.2.0`; native TreeSHAP via `pred_contribs=True`)
  - `matplotlib>=3.8`, `seaborn>=0.13`, `requests>=2.31`, `tqdm>=4.66`, `PyYAML>=6.0`
- **Optional extras:**
  - `[dev]`: `pytest>=8.0`, `nbformat`, `nbclient`, `ipykernel`, `ipywidgets`
  - `[shap]`: `shap>=0.45` (optional convenience wrapper; core interpretability uses XGBoost's native `pred_contribs=True` so zero extra dependencies are required)

---

## 2. Data Ingestion, SNANA FITS Parsing & Catalog Schema

### 2.1 Official Sources & Download Contract (`src/decam_snia/data/download.py`)

Because `des-science/DES-SN5YR` `main` hosts the DES-Dovekie reanalysis (which expanded `DES_classification.csv` to 17,733 rows while removing `DES_noredshift_classification_Moller2024.csv` and `DES-SN5YR_HD+MetaData.csv`), `download_des_data.py` fetches from **both** GitHub `main` and GitHub tag `1.3` (with Zenodo record `12720778` as archive fallback and primary source for optional simulation shards).

| Local Path under `data/raw/` | Primary Source URL | Rows / Size | Purpose |
|---|---|---|---|
| `main/DES-SN5YR_DES_HEAD.FITS.gz` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz` | 19,706 rows (~3.25 MB) | Primary object headers, `SNTYPE`, `PTROBS_MIN/MAX`, `PEAKMJD`, host metadata |
| `main/DES-SN5YR_DES_PHOT.FITS.gz` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_PHOT.FITS.gz` | 1,798,736 rows (~66.11 MB) | Scene Modelling Photometry (`MJD`, `BAND`, `FLUXCAL`, `FLUXCALERR`, `PHOTFLAG`, `FIELD`) |
| `main/DES-SN5YR_DES.README` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES.README` | ~2.9 KB | Official upstream README & `SNTYPE` table |
| `main/DES_classification.csv` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/3_CLASSIFICATION/DES_classification.csv` | 17,733 rows (~266 KB) | Full-survey `SNID,PROB_SNNTRAINV19_z_TRAINDES_V19` (defines canonical `Class 1`) |
| `main/DES-Dovekie_Metadata.csv` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv` | 1,820 rows / 1,623 DES (~1.27 MB) | Space-separated SNANA `VARNAMES:`/`SN:` table; defines `in_des_hd_dovekie` |
| `tag_1_3/DES_classification.csv` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/1.3/3_CLASSIFICATION/DES_classification.csv` | 1,635 rows (~83 KB) | All 5 DES cosmology classifiers (`PROB_SNNV19`, `PROB_SNNJ17`, `PROB_SNNDESCC`, `PROB_SCONE`, `PROB_SNIRFV19`) |
| `tag_1_3/DES_noredshift_classification_Moller2024.csv` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/1.3/3_CLASSIFICATION/DES_noredshift_classification_Moller2024.csv` | 3,547 rows (~118 KB) | Redshift-free SuperNNova benchmark (`PROB_SNN_noz_singlemodel`, `PROB_SNN_noz_ensemble`) |
| `tag_1_3/DES-SN5YR_HD+MetaData.csv` | `https://raw.githubusercontent.com/des-science/DES-SN5YR/1.3/4_DISTANCES_COVMAT/DES-SN5YR_HD+MetaData.csv` | 1,829 rows / 1,635 DES (~662 KB) | Original Vincenzi et al. (2024) Hubble-diagram CSV; defines `in_des_hd_vincenzi24` |
| `sim_sample/*` *(optional `--include-sim-sample`)* | Zenodo `12720778` (`https://zenodo.org/api/records/12720778/files/DES-SN5YR-1.2.zip/content`) via `HttpRangeFile` | 2 shards (~5–15 MB) | 1 SN Ia (`PIP_D5YR_SIM_V2_DATADESSIM_4D_P21-0001_{HEAD,PHOT}.FITS.gz`) + 1 Non-Ia (`PIP_D5YR_SIM_V2_DATADESSIM_CC-0001_{HEAD,PHOT}.FITS.gz`) from `1_SIMULATIONS/` |

#### Download & Zenodo `HttpRangeFile` Engineering Rules
1. **Idempotent Atomic Downloads:** Write to `<path>.tmp`, verify non-empty / gzip / CRC32 / SHA-256, then `os.replace()` into place. Record every file's `url`, `bytes`, and `sha256` in `data/raw/download_manifest.json`.
2. **Zenodo `HttpRangeFile` (`io.RawIOBase` subclass):**
   - MUST send header `User-Agent: generic-client` (browser `Mozilla/5.0` UAs return HTTP `403` on Zenodo).
   - Issues an initial `HEAD` request (following redirects) to obtain `Content-Length` and resolved URL, wraps `Range: bytes={start}-{end}` reads inside `io.BufferedReader(..., buffer_size=1 << 20)`, and passes the seekable file object directly to `zipfile.ZipFile`.
   - For `--include-sim-sample`, inspects `zf.namelist()` to locate exact paths matching `PIP_D5YR_SIM_V2_DATADESSIM_4D_P21-0001` (`HEAD` & `PHOT`) and `PIP_D5YR_SIM_V2_DATADESSIM_CC-0001` (`HEAD` & `PHOT`) inside `1_SIMULATIONS/` (with informative error logging available shard names if naming differs), and extracts only those 4 files without downloading the full 1.53 GB zip.
3. **Upstream DES README Typo (Explicitly Documented):**
   - In tag `1.3`'s `3_CLASSIFICATION/README.md`, descriptions of `PROB_SNNDESCC` and `PROB_SNNJ17` are swapped. Following `7_PIPPIN_FILES/D5yr_analysis.yml`, our schema, docstrings, and notebooks strictly enforce:
     - `prob_snndescc` = SuperNNova trained on **DES-CC** templates.
     - `prob_snnj17` = SuperNNova trained on **Jones et al. (2017)** templates.

### 2.2 SNANA FITS Parsing Rules & Photometry Quality Filtering (`parser.py`, `catalog.py`, `build.py`)

1. **`PTROBS_MIN` / `PTROBS_MAX` 1-Based Inclusive Slicing:**
   - For every row $i$ in `HEAD` HDU 1 (`Header`):
     ```python
     start = int(head_row["PTROBS_MIN"]) - 1  # 1-based -> 0-based inclusive
     end = int(head_row["PTROBS_MAX"])        # 1-based inclusive -> 0-based exclusive slice end
     lc_phot = phot[start:end]
     ```
   - **Mandatory Invariants:**
     - Assert `end - start == int(head_row["NOBS"])`.
     - Assert `np.all(lc_phot["MJD"] > 0.0)` — strictly guaranteeing that **zero** SNANA `MJD == -777.0` sentinel boundary rows leak into any light curve (`19,706` sentinel rows verified outside slices, `0` leaked).
     - Verify across the full `PHOT` table that every sentinel boundary row (`MJD == -777.0`) sits strictly outside `[PTROBS_MIN - 1, PTROBS_MAX)`.
2. **String & Identifier Normalization:**
   - **`SNID`:** `HEAD['SNID']` is fixed-width ASCII (`16A`, right-padded). Decode UTF-8/ASCII, `.strip()`, and cast DES numeric IDs to `int64` (`snid`). Join across all CSVs on canonical integer `snid` (`SNID` in `main` `DES_classification.csv`, `CID` / `CIDint` in tag `1.3` CSVs, `CID` in `DES-Dovekie_Metadata.csv` filtered to `IDSURVEY == 10`).
   - **`BAND`:** `PHOT['BAND']` is `20A` ASCII right-padded (`'DES-g   '` or `'g'` depending on release/simulation). Strip whitespace, drop optional `'DES-'` prefix (`band.strip().replace("DES-", "").lower()`), and map strictly via `{"g": 0, "r": 1, "i": 2, "z": 3}`. Any unexpected band string raises a `ValueError`.
   - **`FIELD`:** Extract dominant non-empty stripped `FIELD` string per `SNID` from `PHOT['FIELD']` (recording `n_fields` since `765` overlap-region objects span multiple fields; note `FIELD` is stored in `catalog.parquet` strictly for stratified splitting and diagnostic breakdown, **never** as a model input feature).
3. **`DES-Dovekie_Metadata.csv` SNANA Table Parser (`catalog.py`):**
   - Unlike standard comma-separated CSVs, `DES-Dovekie_Metadata.csv` is whitespace-delimited with a `VARNAMES:` header line and `SN:` row prefixes. Parse lines starting with `VARNAMES:` into column names (stripping `VARNAMES:`) and lines starting with `SN:` into data rows (stripping `SN:`), filter `IDSURVEY == 10` (DES), and cast `CID` to `int64`.
4. **Epoch-Level Quality Filtering (`PHOTFLAG` & Physical Sanity):**
   - Apply the SNANA/Pippin rejection bitmask and physical sanity cuts to every epoch:
     - `MJD > 0.0` (removes `19,706` `-777.0` sentinels)
     - `(PHOTFLAG & 1016) == 0` (rejects bits 3–9: saturated, bad-pixel, failed SMP fit, artifact flags — drops `17,217` epochs)
     - `np.isfinite(FLUXCAL)` and `np.isfinite(FLUXCALERR)`
     - `FLUXCALERR > 0.0`
     - `np.abs(FLUXCAL) < 1e6` (removes pathological numerical blowups — `0` additional drops after `PHOTFLAG`)
   - Record `nobs_raw` and `nobs_clean` per `SNID` in `catalog.parquet`. Sort epochs per `SNID` stably by `(MJD, band_id)` ascending (`1,761,813` clean epochs total, of which `512,596` [29.1%] have negative sky-noise `FLUXCAL`).
   - **Zero-clean-epoch edge case:** `7` of `19,706` objects have `nobs_clean == 0` (`has_valid_lc = False`, leaving `19,699` valid light curves in `sequences_cache.pt`); their rows remain in `catalog.parquet` (preserving exact `19,706` count) and their `SNID`s are logged in `dataset_summary.json`.
5. **Negative `FLUXCAL` Handling (Absolute Prohibition on Bare $\log_{10}$):**
   - Pre-explosion and faint high-$z$ epochs have physically valid zero and negative `FLUXCAL` due to sky/host subtraction noise (`29.1%` of all clean epochs).
   - **NEVER** apply bare `log10(FLUXCAL)` or drop negative-flux epochs. All models operate either in `cosmo_quantile`-scaled linear flux space, signed `asinh` flux space $\operatorname{asinh}(f / s)$, or clipped offset-log space (`global` SuperNNova baseline).

### 2.3 Empirical `SNTYPE` Reconciliation & Exact `0 / 1 / 2` Mapping (`catalog.py`)

#### Step 1: Mandatory Pre-Mapping Empirical Audit
Before assigning labels, `build_dataset.py` (`catalog.audit_sntypes()`) computes the complete empirical value counts of `HEAD["SNTYPE"]` across all **19,706** rows and reconciles them against `DES-SN5YR_DES.README` (`dataset_summary.json["sntype_reconciliation"]`):
- **Verified Empirical Reconciliation (`19,679 − 32 + 59 = 19,706`):** The README summary table sums to `19,679` (`27` short of `NEVT_ALL = 19,706`) because:
  1. `SNTYPE = 39` (`SNIbc`) has **`7`** empirical rows in `HEAD` vs. `39` printed in the README (`−32`);
  2. `SNTYPE = 101` (`SNIa?`, probable spectroscopic SN Ia) has **`59`** empirical rows in `HEAD` omitted from the README table (`+59`).
  Zero unmapped codes remain (`unmapped_sntypes = {}`).
- **Explicit SNANA/DES `SNTYPE` taxonomy (`catalog.py`):**
  - `0`: `NO_TYPE` (`19,138` untyped photometric light curves)
  - `1, 4`: `SPEC_IA_CODES` (`353` `SNIa` + `1` `SNIa-pec` = **`354`** `is_spec_ia`)
  - `5, 101`: `AMBIGUOUS_CODES` (`1` `SNI` + `59` `SNIa?` = **`60`** `is_ambiguous_spec`, excluded from Track A truth and Track B training)
  - `20..89`: `non_ia_strict` (**`129`** objects: `5` SNIIb, `44` SNII, `1` SNIb, `4` SNIc, **`7`** SNIbc, `15` SLSN-I, `1` SLSN-II, `49` AGN, `1` TDE, `2` M-Star)
  - `120..189`: `non_ia_uncertain` (**`25`** `?` objects: `1` SNIIn?, `16` SNII?, `4` SNIbc?, `3` SLSN-I?, `1` AGN?)
  - Together: **`508`** primary Track A spectroscopic objects (`354` Spec Ia + `154` Spec Non-Ia [`129` strict + `25` `?`]).
- **Unlisted Empirical Codes Guardrail:** Any non-zero `SNTYPE` outside the explicit categories above raises `UnreconciledSNTypeError` by default (`strict=True`), unless `--allow-unknown-sntype-as-ambiguous` is passed (which routes them safely to `is_ambiguous_spec = True`).

#### Step 2: Exact Canonical `label` (`0 / 1 / 2`) & Provenance Flags (Contract C1)

| Rule Priority | Condition on `HEAD` + `main/DES_classification.csv` | `label` | `is_spec_ia` | `is_peculiar_ia` | `is_spec_non_ia` | `is_spec_non_ia_strict` | `is_ambiguous_spec` | Empirical Count |
|---:|---|---:|:---:|:---:|:---:|:---:|:---:|---:|
| 1 | `SNTYPE in {1, 4}` | **`2`** | `True` | `SNTYPE == 4` | `False` | `False` | `False` | **354** |
| 2 | `SNTYPE in {5, 101}` (`SNI`, `SNIa?`) | **`1` if `prob_snn_main >= 0.5` else `0`** | `False` | `False` | `False` | `False` | `True` | **60** (`54`→`1`, `6`→`0`) |
| 3 | `SNTYPE in 20..89` (strict non-Ia) | **`0`** | `False` | `False` | `True` | `True` | `False` | **129** |
| 4 | `SNTYPE in 120..189` (`?` non-Ia) | **`0`** | `False` | `False` | `True` | `False` | `False` | **25** |
| 5 | `SNTYPE == 0` AND `prob_snn_main >= 0.5` | **`1`** | `False` | `False` | `False` | `False` | `False` | **2,440** |
| 6 | `SNTYPE == 0` AND (`prob_snn_main < 0.5` OR `NaN`) | **`0`** | `False` | `False` | `False` | `False` | `False` | **16,698** (`14,728` + `1,970` NaN) |

- **Totals:** `label = 2`: **354**, `label = 1`: **2,494**, `label = 0`: **16,858** (`19,706` total).
- **Secondary Strict Hubble-Diagram Label (`label_hd_strict`):**
  - `2` if `label == 2` (`354`), `1` if `label == 1` AND (`in_des_hd_vincenzi24` OR `in_des_hd_dovekie`) (`1,337`), `0` otherwise (`18,015`).
- **Coarse Subtype Group (`spec_subtype_group`):** Maps `SNTYPE` into `{"SNIa", "SNIa-pec", "SNIa_uncertain", "SNI_ambig", "CC_II", "CC_Ibc", "SLSN", "AGN", "TDE", "M-Star", "Untyped"}` for confusion matrices and OOD entropy breakdowns.

### 2.4 Processed Data Schemas

#### A. `data/processed/catalog.parquet` (19,706 rows, 1 row per unique `snid`)

| Column | Dtype | Nullable | Description & Usage Policy |
|---|---|---:|---|
| `snid` | `int64` | No | Primary key (stripped integer DES `SNID`) |
| `sntype` | `int32` | No | Raw SNANA `SNTYPE` from `HEAD` *(TARGET/AUDIT ONLY — never model input)* |
| `spec_subtype` | `string` | No | Human-readable `SNTYPE` name (e.g., `SNIa`, `SNII`, `AGN`, `NO_TYPE`) |
| `spec_subtype_group` | `string` | No | Coarse group (`SNIa`, `SNIa-pec`, `CC_II`, `CC_Ibc`, `SLSN`, `AGN`, `TDE`, `M-Star`, `SNI_ambig`, `Untyped`) |
| `label` | `int8` | No | Canonical class: `0` = Non-SN Ia, `1` = Photometric SN Ia, `2` = Spectroscopic SN Ia |
| `label_hd_strict` | `int8` | No | Strict HD class (`1` requires `in_des_hd_vincenzi24` or `in_des_hd_dovekie`) |
| `is_spec_ia` | `bool` | No | `True` for `SNTYPE in {1, 4}` |
| `is_peculiar_ia` | `bool` | No | `True` for `SNTYPE == 4` |
| `is_spec_non_ia` | `bool` | No | `True` for all spectroscopic Non-Ia (`STRICT` $\cup$ `UNCERTAIN`) |
| `is_spec_non_ia_strict` | `bool` | No | `True` for high-confidence non-`?` spectroscopic Non-Ia only |
| `is_ambiguous_spec` | `bool` | No | `True` for `SNTYPE == 5` (excluded from pure spec ground truth) |
| `split` | `string` | No | Deterministic assignment: `"train"`, `"val"`, or `"test"` |
| `cv_fold` | `int8` | No | Stratified 5-fold index `0..4` for `split == "train"`, `-1` for `val`/`test` |
| `field` | `string` | No | DES-SN field (`C1..C3, E1..E2, S1..S2, X1..X3`) *(SPLIT/EVAL ONLY — forbidden feature)* |
| `field_tier` | `string` | No | `"deep"` if `field in {"C3", "X3"}` else `"shallow"` *(SPLIT/EVAL ONLY — forbidden feature)* |
| `nobs_raw` | `int32` | No | Raw `NOBS` from `HEAD` |
| `nobs_clean` | `int32` | No | Epoch count after `PHOTFLAG & 1016 == 0` and sanity cuts |
| `has_valid_lc` | `bool` | No | `nobs_clean > 0` |
| `peak_mjd` | `float64` | Yes | `PEAKMJD` from `HEAD` (`NaN` if $\le 50000$, since `0.01` is an upstream placeholder; raw kept in `peakmjd`) |
| `peak_mjd_flux` | `float64` | Yes | MJD of maximum clean `FLUXCAL` across all bands |
| `mjd_trigger` | `float64` | Yes | Raw `MJD_TRIGGER` from `HEAD` ($\le 0$ means undefined); causal anchor `mjd_anchor_causal` falls back `mjd_trigger > 0` $\to$ `mjd_detect_first > 0` $\to$ `mjd_first_clean` |
| `mwebv` | `float32` | Yes | Milky Way $E(B-V)$ from `HEAD` *(ISOLATED METADATA ABLATION ONLY)* |
| `hostgal_photoz` | `float32` | Yes | `HOSTGAL_PHOTOZ` (`-999` for all `19,706` rows upstream $\Rightarrow$ entirely `NaN`; retained for schema completeness) |
| `hostgal_photoz_err` | `float32` | Yes | `HOSTGAL_PHOTOZ_ERR` (entirely `NaN` upstream) |
| `hostgal_specz` | `float32` | Yes | `HOSTGAL_SPECZ` (`8,201` non-null; `NaN` if $\le 0$) *(ISOLATED `phot_plus_hostz` ABLATION ONLY — never default feature; carries OzDES selection-bias caveat)* |
| `hostgal_specz_err` | `float32` | Yes | `HOSTGAL_SPECZ_ERR` (`NaN` if $\le 0$) *(ISOLATED `phot_plus_hostz` ABLATION ONLY)* |
| `redshift_final` | `float32` | Yes | `REDSHIFT_FINAL` (`NaN` if $\le 0$) *(DIAGNOSTIC/EVAL ONLY)* |
| `prob_snn_main` | `float32` | Yes | `PROB_SNNTRAINV19_z_TRAINDES_V19` from `main/DES_classification.csv` *(LABEL/BENCHMARK ONLY)* |
| `prob_snn_v19` | `float32` | Yes | `PROB_SNNV19` from tag `1.3` / Dovekie *(BENCHMARK ONLY)* |
| `prob_snn_j17` | `float32` | Yes | `PROB_SNNJ17` (Jones+17 templates) *(BENCHMARK ONLY)* |
| `prob_snn_descc` | `float32` | Yes | `PROB_SNNDESCC` (DES-CC templates) *(BENCHMARK ONLY)* |
| `prob_scone` | `float32` | Yes | `PROB_SCONE` *(BENCHMARK ONLY)* |
| `prob_snirf_v19` | `float32` | Yes | `PROB_SNIRFV19` *(BENCHMARK ONLY)* |
| `prob_snn_noz_single` | `float32` | Yes | `PROB_SNN_noz_singlemodel` (Möller+24) *(BENCHMARK ONLY)* |
| `prob_snn_noz_ens` | `float32` | Yes | `PROB_SNN_noz_ensemble` (Möller+24) *(BENCHMARK ONLY)* |
| `in_des_hd_vincenzi24` | `bool` | No | `True` if `snid` in `DES-SN5YR_HD+MetaData.csv` (`IDSURVEY==10`) |
| `in_des_hd_dovekie` | `bool` | No | `True` if `snid` in `DES-Dovekie_Metadata.csv` (`IDSURVEY==10`) |

#### B. `data/processed/lightcurves.parquet` (~1.77M rows, cleaned epoch-level photometry)

| Column | Dtype | Description |
|---|---|---|
| `snid` | `int64` | Foreign key to `catalog.parquet` |
| `mjd` | `float64` | Modified Julian Date (strictly $> 0$) |
| `band` | `string` | Normalized DECam passband (`"g"`, `"r"`, `"i"`, `"z"`) |
| `band_id` | `int8` | Integer band ID (`0=g, 1=r, 2=i, 3=z`) |
| `fluxcal` | `float32` | Calibrated linear flux (AB ZP = 27.5; signed, preserves negative sky noise) |
| `fluxcalerr` | `float32` | Calibrated flux uncertainty (strictly $> 0$) |
| `photflag` | `int32` | Raw SNANA 32-bit `PHOTFLAG` (guaranteed `(photflag & 1016) == 0`) |
| `is_detect` | `bool` | `(photflag & 4096) != 0` |
| `clean_flag` | `float32` | `1.0` for clean epochs (`(photflag & 1016) == 0`) |

#### C. `data/processed/sequences_cache.pt` (Fast Pre-Indexed Sequence Tensor Cache)
Stored as a compressed CSR-style dictionary via `torch.save` for near-instant loading into PyTorch `Dataset`s (avoiding repeated Pandas `groupby` overhead across 19,706 light curves):
- `snids`: `int64[N_valid]` (aligned with `catalog[has_valid_lc]`)
- `offsets`: `int64[N_valid + 1]` (CSR pointers so light curve `k` is `flat[offsets[k] : offsets[k+1]]`)
- `mjd`: `float64[M_epochs]`
- `band_id`: `int8[M_epochs]`
- `fluxcal`: `float32[M_epochs]`
- `fluxcalerr`: `float32[M_epochs]`
- `clean_flag`: `float32[M_epochs]`
- `is_detect`: `bool[M_epochs]`
- `format_version`: `"1.0"`

#### D. `data/processed/dataset_summary.json` (Audited Build Manifest)
Contains:
- `created_utc`, `package_version`, `split_seed`
- `raw_files`: map of filename -> `{url, bytes, sha256}`
- `fits_audit`: `head_rows`, `phot_rows`, `sentinel_rows_detected`, `sentinel_leakage_count` (must be `0`), `epochs_dropped_photflag`, `epochs_dropped_sanity`, `zero_clean_epoch_snids`
- `sntype_reconciliation`: complete `{sntype_int: {name, count, assigned_label, category}}` across all 19,706 rows, `total_rows == 19706`, `readme_sum_diff`, `unmapped_sntypes`
- `label_counts`: counts for canonical `label` (`0, 1, 2`), `label_hd_strict`, `is_spec_ia`, `is_peculiar_ia`, `is_spec_non_ia`, `is_spec_non_ia_strict`, `is_ambiguous_spec`
- `split_breakdown`: exact cross-tabulation of `split` $\times$ `(label, is_spec_non_ia, field_tier)`
- `sim_sample_summary`: `null` or `{ia_count, non_ia_count, source_members}` if `--include-sim-sample` was enabled.

---

## 3. Splitting, Pretraining, Fine-Tuning & Evaluation Tracks

### 3.1 Deterministic Anti-Leakage Split Contract (`splits.py`)

Every unique transient (`snid`) is assigned once and globally to `train` (70%), `val` (15%), or `test` (15%) with fixed default `seed = 42`.
- **Joint Stratification Key:**
  $$\text{stratum}(i) = \big(\text{label}_i,\; \text{is\_spec\_non\_ia}_i,\; \text{field\_tier}_i\big)$$
  giving 8 strata (`4 label/spec groups` $\times$ `2 field tiers: deep vs. shallow`).
  - If any rare stratum has fewer than 7 objects (e.g., an edge case after filtering), `splits.py` automatically falls back to stratifying that tiny group on `(label, is_spec_non_ia)` while logging the fallback in `dataset_summary.json`.
  - The 1 `is_ambiguous_spec` (`SNTYPE == 5`) row is assigned deterministically to `train` (or its natural stratum) and **masked out** of all Track A spectroscopic training, validation, and testing masks.
- **Train-Internal $K=5$-Fold Split (`cv_fold`):**
  - Strictly inside `split == "train"`, assign `cv_fold in {0, 1, 2, 3, 4}` using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the same joint key `(label, is_spec_non_ia, field_tier)`.
  - `val` and `test` rows receive `cv_fold = -1` and are **never** touched during CV.
- **Disjointness Invariants:** Verified programmatically in `test_data_pipeline.py`: `set(train_snids) & set(val_snids) == set()`, `set(train_snids) & set(test_snids) == set()`, `set(val_snids) & set(test_snids) == set()`.

### 3.2 Strict Feature Allowlist & Anti-Leakage Safeguards

To eliminate footprint shortcuts and target/label leakage, all feature builders validate against an explicit **Forbidden Column Set**:
- **Forbidden Survey/Footprint Shortcuts:** `field`, `field_tier`, `ra`, `dec`, `ccdnum`, `xpix`, `ypix`, `zeropt`, `zeropt_err`, `imgnum`, `sky_sig`, `gain`.
- **Forbidden Target/Classifier Leakage Columns:** `sntype`, `label`, `label_hd_strict`, `prob_snn_*`, `prob_scone`, `prob_snirf_*`, `probcc_beams`, `in_des_hd_*`, `private(agn_scan)`, `search_type`, SALT3 parameters (`x0, x1, c, mB, fitprob, mu`).
- **Regime Separation (Redshift-Free Default vs. Isolated Ablation):**
  - **Primary Headline Regime (`regime = "phot_only"`):** Strictly **photometry-only** (`mjd`, `band_id`, `fluxcal`, `fluxcalerr`, `clean_flag`). Note that even `mwebv` is excluded from the primary `phot_only` regime because DES-SN5YR spans only 10 discrete fields where Galactic $E(B-V)$ is nearly constant per field and could act as a `field_tier` proxy; `hostgal_specz` is excluded because its availability (`8,201 / 19,706` overall; `98.8%` of spec-typed and `99.6%` of `Class 1` vs. `31%` of untyped `Class 0`) strongly correlates with OzDES spectroscopic follow-up targeting.
  - **Isolated Metadata Ablation (`regime = "phot_plus_hostz"`):** Because `HOSTGAL_PHOTOZ` is `-999` for every row in the released `HEAD` FITS (`0 / 19,706` valid; `HOST_ZPHOT` is also absent in Dovekie), `phot_plus_hostz` explicitly evaluates `(hostgal_specz, hostgal_specz_err, host_z_missing, mwebv)` with **50% random train-time redshift dropout** (replacing missing values with `-1` + explicit binary missing indicator for neural models, or native `NaN` for XGBoost) and reports $\Delta$ metrics side-by-side against `phot_only` with the OzDES selection-bias caveat documented explicitly.

### 3.3 Data Flow Across Stages & Dual Experimental Tracks

```mermaid
flowchart TD
    RAW["19,706 Real DES-SN5YR Light Curves<br/>(main + tag 1.3 + optional Zenodo sim shards)"] --> SPLIT["SNID-Level 70/15/15 Split<br/>Stratified by (label, is_spec_non_ia, field_tier)"]

    SPLIT --> TR["Train Split (70%, 13,794 LCs / 13,790 valid)"]
    SPLIT --> VA["Val Split (15%, 2,956 LCs)"]
    SPLIT --> TE["Test Split (15%, 2,956 LCs)<br/>LOCKED UNTIL FINAL EVAL"]

    TR --> SSL["Inductive 30% Masked Transformer SSL<br/>(12,373 SSL-train + 1,417 hash holdout, ZERO labels,<br/>unmasked-only cosmo_quantile scaling)"]
    SSL --> CKPT["Pretrained Transformer Backbone (884k params)"]

    TR --> TA_TR["Track A Train (356 Spec LCs: 248 Ia / 108 Non-Ia)<br/>5-Fold OOF Fine-Tuning"]
    CKPT --> TA_TR
    TA_TR --> TA_XGB["Track A XGBoost (Aligned / Paired / Frozen) + SuperNNova"]
    VA --> TA_VAL["Track A Val (76 Spec LCs: 53 Ia / 23 Non-Ia)<br/>Early Stopping, Thresholds, Calibration"]
    TA_XGB --> TA_VAL
    TA_VAL --> TE_SPEC["PRIMARY HEADLINE EVALUATION<br/>Locked Spec Test (76 LCs: 53 Ia / 23 Non-Ia; 4 '?' neg)<br/>+ Strict (n=72) + Shallow/Deep + Early-Epoch + OOD"]
    TE --> TE_SPEC

    TR --> TB_TR["Track B Train (~13,750 Weighted LCs, excl. ambiguous)<br/>Spec (w=1.0) + Phot Ia/Non-Ia (w_phot)"]
    CKPT --> TB_TR
    TB_TR --> TB_EVAL["Track B Evaluation:<br/>1. Spec Test Ground Truth (n=76 binary Ia vs Non-Ia)<br/>2. Full Test 3-Class (0/1/2) & 1-vs-2 Bias Audit<br/>3. DES PROB_SNN* / Moller2024 Concordance"]
    TE --> TB_EVAL
```

#### Track A: Pure Spectroscopic Ground-Truth Benchmark (Primary Headline)
- **Train Mask:** `split == "train" & has_valid_lc & (is_spec_ia | is_spec_non_ia)` (**`356`** transients: `248` Spec Ia + `108` Spec Non-Ia [`90` strict + `18` `?`]).
- **Val Mask:** `split == "val" & has_valid_lc & (is_spec_ia | is_spec_non_ia)` (**`76`** transients: `53` Spec Ia + `23` Spec Non-Ia [`20` strict + `3` `?`]).
- **Test Mask:** `split == "test" & has_valid_lc & (is_spec_ia | is_spec_non_ia)` (**`76`** transients: `53` Spec Ia + `23` Spec Non-Ia [`19` strict + `4` `?`]).
- **Binary Target:** $y = 1$ if `is_spec_ia` (`label == 2`), $y = 0$ if `is_spec_non_ia`. Excludes all `19,138` untyped objects and all `60` ambiguous spectra (`59` `SNIa?` + `1` `SNI`).
- **Sensitivity Sub-Checks on Test:**
  1. `strict_non_ia` subset (`is_spec_ia | is_spec_non_ia_strict`, **`n = 72`**, excluding the `4` uncertain `?` Test negatives) and `normal_ia_only` (`is_spec_ia & ~is_peculiar_ia`, excluding `SNIa-pec`).
  2. Shallow (`n = 58`: `42` Ia / `16` Non-Ia) vs. deep (`n = 18`: `11` Ia / `7` Non-Ia) field stratified Test metrics.
  3. Secondary concordance checks against official DES `prob_snn_main` (`75/76` Test coverage), `prob_snn_v19`, `prob_scone`, `prob_snirf_v19`, and `prob_snn_noz_ens` (`Moller2024`) on the overlapping spectroscopic Test objects, plus independent scoring of the `59` `SNIa?` objects.

#### Track B: Semi-Supervised / 3-Class & Photometric Ia Regime
- **Purpose:** Tests whether adding ~1,736 Train photometric SNe Ia (`label == 1`) and ~11,660 Train photometric Non-Ia (`label == 0 & ~is_spec_non_ia`) improves generalization to real spectroscopic ground truth AND reproduces the full 3-class taxonomy (`0 = Non-SN Ia`, `1 = Photometric SN Ia`, `2 = Spectroscopic SN Ia`).
- **Confidence Sample Weighting on Train:**
  - Spectroscopic ground truth (`is_spec_ia | is_spec_non_ia`): weight $w_i = 1.0$.
  - Photometric `Class 1` (`label == 1`): $w_i = w_{\text{phot}} \cdot \operatorname{clip}\big(2 \cdot (p_{\text{SNN}, i} - 0.5),\; 0.2,\; 1.0\big)$ with default $w_{\text{phot}} = 0.5$ (so high-confidence $p_{\text{SNN}} \ge 0.9$ receives $0.4\text{–}0.5$ weight while borderline $p_{\text{SNN}} \approx 0.55$ is down-weighted).
  - Untyped `Class 0` (`label == 0 & ~is_spec_non_ia & ~is_ambiguous_spec`): $w_i = w_{\text{phot,0}} \cdot \operatorname{clip}\big(2 \cdot (0.5 - p_{\text{SNN}, i}),\; 0.1,\; 1.0\big)$ if $p_{\text{SNN}}$ is present else $0.1$, with class-balanced total weight $w_{\text{phot,0}}$ scaled so untyped `0` does not overwhelm spectroscopic positives (default `w_phot_0 = 0.25`, with inverse-frequency class balancing in the loss / `scale_pos_weight`).
- **Two Heads Supported in Track B:**
  1. **Track B-Binary (`Ia = {1, 2}` vs. `Non-Ia = {0}`):** Directly comparable on the **exact same locked Spectroscopic Test set** as Track A (zero pseudo-labels in headline evaluation!).
  2. **Track B-3Class (`0` vs. `1` vs. `2`):** Softmax 3-class head (`multi:softprob` in XGBoost). Evaluated via (a) **merged Ia probability** $P(\text{Ia}) = P(y=1) + P(y=2)$ on the locked Spectroscopic Test set, and (b) full-Test 3-class macro-F1 and confusion matrix—specifically inspecting `Class 1` vs. `Class 2` confusion to diagnose **spectroscopic selection bias** (the physical difference between bright/low-$z$ spec Ia and fainter/higher-$z$ phot Ia, as studied in Möller et al. 2024).
- **Strict HD Ablation:** Re-running Track B using `label_hd_strict` tests sensitivity to cosmology-grade Hubble-diagram Ia labels vs. full-catalog `PROB_SNN >= 0.5` labels.

#### Optional Sim-vs-Real Comparison (`--include-sim-sample`)
- When downloaded, the 1 SN Ia + 1 Non-Ia (4 CC sub-models) SNANA simulation directories are parsed by the exact same `parser.py` pipeline into `data/processed/sim_sample_catalog.parquet` (`8,944` objects: `2,829` Ia + `6,115` Non-Ia) and `sim_sample_lightcurves.parquet` (`738,868` clean epochs), completely isolated from `catalog.parquet`.
- Used in Notebook 01 and Notebook 02 to compare simulated vs. real DES-SN5YR cadence, `FLUXCAL` / `FLUXCALERR` distributions, host surface-brightness noise tails, and zero-shot cross-domain transfer (sim-trained SuperNNova evaluated on real spectroscopic Test and real-trained SuperNNova evaluated on the sim holdout).

---

## 4. Model & Mathematical Specifications

### 4.1 SuperNNova Recreation (Möller & de Boissière 2020)

#### 4.1.1 Nightly Pivoting & Normalization (`supernnova_features.py`, `normalization.py`)
To faithfully reproduce SuperNNova's input pipeline on DES-SN5YR `g, r, i, z` light curves:
1. **Near-Simultaneous Grouping ($\Delta t \le 0.1\text{ d}$):**
   - Walk chronologically sorted clean epochs; start a new visit step whenever $\text{MJD}_j - \text{MJD}_{\text{step\_start}} > 0.1\text{ d}$.
   - Within a visit step, if a band $b \in \{g, r, i, z\}$ appears multiple times, keep the measurement with the **minimum `FLUXCALERR`**.
   - Define step timestamp $t_s = \text{mean}(\text{MJD in step } s)$ and inter-step lag $\Delta t_s = t_s - t_{s-1}$ with $\Delta t_0 = 0$.
2. **Wide Per-Step Feature Vector ($D_{\text{rnn}} = 13$ in `phot_only`):**
   $$\mathbf{x}_s = \Big[\underbrace{\tilde{f}_{s,g}, \tilde{f}_{s,r}, \tilde{f}_{s,i}, \tilde{f}_{s,z}}_{4\text{ band fluxes}},\; \underbrace{\tilde{\sigma}_{s,g}, \tilde{\sigma}_{s,r}, \tilde{\sigma}_{s,i}, \tilde{\sigma}_{s,z}}_{4\text{ band errors}},\; \underbrace{\widetilde{\Delta t}_s}_{1},\; \underbrace{o_{s,g}, o_{s,r}, o_{s,i}, o_{s,z}}_{4\text{ band-observed indicators}}\Big] \in \mathbb{R}^{13}$$
   - For unobserved bands at step $s$, set $o_{s,b} = 0$ and fill $(\tilde{f}_{s,b}, \tilde{\sigma}_{s,b}) = (0, 0)$ (zero-fill without forward-carry leakage across long seasonal gaps, while $o_{s,b}$ tells the RNN exactly which filter subset—e.g. `g`, `gr`, `griz`—was observed at step $s$, compactly encoding all $2^4-1 = 15$ filter combos without sparse high-cardinality one-hot bloat).
   - Under the isolated `phot_plus_hostz` ablation, repeat static `(hostgal_specz, hostgal_specz_err, host_z_missing, mwebv)` across valid steps ($D_{\text{rnn}} = 17$), trained with 50% random redshift dropout (since upstream `HOSTGAL_PHOTOZ` is `-999` everywhere).
3. **Normalization Modes (Fit Strictly on Train Split):**
   - **`cosmo_quantile` (Default):** Per light curve, compute $s_{\text{lc}} = \max\!\big(\operatorname{quantile}_{0.99}(|f| \cup \sigma),\; 10^{-3}\big)$; set $\tilde{f}_{s,b} = \operatorname{clip}(f_{s,b} / s_{\text{lc}}, -50, 50)$ and $\tilde{\sigma}_{s,b} = \operatorname{clip}(\sigma_{s,b} / s_{\text{lc}}, 10^{-6}, 50)$. Compute $\widetilde{\Delta t}_s = \big(\ln(\Delta t_s + 10^{-5}) - \mu_{\Delta t}\big) / \sigma_{\Delta t}$ using $(\mu_{\Delta t}, \sigma_{\Delta t})$ fit strictly on the Train split.
   - **`cosmo`:** Identical to `cosmo_quantile`, replacing the 99th percentile with $\max(|f| \cup \sigma)$.
   - **`global` (Ablation):** Fit single shared $(x_{\min}, \mu, \sigma)$ across all bands on the Train split (clipping `flux` at $x_{\min} = \max(\min_{\text{train}} f, -2000)$), then transform $x_{\text{norm}} = (\ln(\max(x, x_{\min}) - x_{\min} + 10^{-5}) - \mu) / \sigma$ for `FLUXCAL`, `FLUXCALERR`, and $\Delta t$.
4. **Sequence Cap & Masking:** Pad batches to `max_len` (capped at $L_{\max,\text{rnn}} = 128$ nightly visits, centered on `peak_mjd_flux` if exceeded) and pass `lengths` to `pack_padded_sequence` / masked mean pooling.

#### 4.1.2 `SuperNNovaBaselineRNN` (`supernnova_rnn.py`)
- **Architecture:** 2-layer Bidirectional GRU (configurable `rnn_type in {"gru", "lstm"}`), `hidden_dim = 32` (default SuperNNova width; configurable to `64`), inter-layer dropout `0.05` (active during training only).
- **Pooling & Head:** Concatenate forward and backward hidden states $\mathbf{H} \in \mathbb{R}^{B \times L \times 2H}$, compute masked mean pool over valid steps $\bar{\mathbf{h}} = \frac{1}{L_i}\sum_{s=1}^{L_i} \mathbf{h}_{i,s}$, followed by `Linear(2H, num_classes)`.
- **Optimization:** `AdamW(lr=1e-3, weight_decay=1e-4)`, cosine LR decay, gradient clip `1.0`, class-weighted cross-entropy loss, early stopping on Val PR-AUC (`patience = 15`, max epochs `100`).

#### 4.1.3 `SuperNNovaMCDropoutRNN` (`supernnova_rnn.py`)
- **Variational Time-Locked Dropout (`LockedDropout`):**
  - For an input tensor $X \in \mathbb{R}^{B \times L \times D}$, draws a single Bernoulli mask $M \in \{0, 1\}^{B \times 1 \times D}$ with keep probability $1 - p$ (default $p = 0.15$) and expands it identically across all $L$ time steps:
    $$\operatorname{LockedDropout}(X) = \frac{M}{1 - p} \odot X$$
  - Applied between input projection and RNN layer 1, between RNN layers 1 and 2, and prior to the linear output head (matching Gal & Ghahramani 2016 / Merity et al. 2017 / SuperNNova `VariationalRNN`).
- **Stochastic Inference (`predict_mc(batch, n_samples=50)`):**
  - Keeps `LockedDropout` active at evaluation time (`T = 50` stochastic forward passes; configurable `T = 30..50`) while keeping any `BatchNorm`/`LayerNorm` deterministic.
  - Returns posterior probability samples $P \in \mathbb{R}^{T \times B \times C}$, predictive mean $\bar{p}$, posterior standard deviation $\sigma_p$, total predictive entropy $H(\bar{p})$, and epistemic Mutual Information (BALD).

#### 4.1.4 `SuperNNovaBBBRNN` (`supernnova_bbb.py`)
- **Variational Weight Parameterization (Blundell et al. 2015; Fortunato et al. 2017):**
  - Every weight $W$ and bias $b$ in `BayesGRUCell` (or `BayesLSTMCell`) and `BayesLinear` is parameterized by $(\mu, \rho)$ with $\sigma = \operatorname{softplus}(\rho) + 10^{-5}$.
  - At the start of each forward pass, sample **one** weight realization $w = \mu + \epsilon \odot \sigma$, $\epsilon \sim \mathcal{N}(0, I)$, and **reuse that exact weight matrix across all time steps** $s = 1, \dots, L$ (Fortunato et al. 2017 temporal consistency).
- **Scale-Mixture Gaussian Prior (Blundell et al. 2015):**
  $$\log P(w) = \operatorname{logsumexp}\!\Big(\log \pi + \log \mathcal{N}(w \mid 0, \sigma_1^2),\;\; \log(1-\pi) + \log \mathcal{N}(w \mid 0, \sigma_2^2)\Big)$$
  with SuperNNova defaults $\pi = 0.75$, $\log \sigma_1 = -1.0$ ($\sigma_1 \approx 0.368$), $\log \sigma_2 = -7.0$ ($\sigma_2 \approx 9.12 \times 10^{-4}$).
- **Exact vs. Tempered Scaled ELBO Loss:**
  $$\mathcal{L}_{\text{ELBO}}(\theta) = \mathcal{L}_{\text{CE}}\!\left(y, \hat{y}(x; w)\right) + \beta_{\text{kl}} \cdot \frac{\sum_{l}\big[\log q(w_l \mid \theta_l) - \log P(w_l)\big]}{M \cdot B}$$
  where $M$ is the number of mini-batches per epoch and $B$ is the current mini-batch size (with linear KL warmup over the first 5 epochs).
  - **Small-$N$ Track A Tempering Policy:** Because $M \cdot B \approx 356$ on Track A causes the exact $\beta_{\text{kl}} = 1.0$ Blundell prior term to overwhelm the cross-entropy likelihood (posterior collapse: `snn_bbb_trackA_beta1` drops to Test ROC-AUC `0.792`, OOF `0.667`), the headline Track A BBB model (`M3`, `snn_bbb_trackA`) uses a **tempered ELBO (`β_kl = 0.1`, Test `0.887`, OOF `0.788`)**, while `snn_bbb_trackA_beta1` (`β_kl = 1.0`) is retained explicitly as a controlled ablation. On Track B (`N ≈ 13,750`), the larger $M \cdot B$ supports the exact $\beta_{\text{kl}} = 1.0$ ELBO (`snn_bbb_trackB_binary`).
  - **CLI Reproducibility Requirement:** `scripts/train_supernnova.py` must reproduce both headline `snn_bbb_trackA` (`β_kl = 0.1`) and exact-ELBO `snn_bbb_trackA_beta1` (`β_kl = 1.0`) cleanly without silently overwriting `M3` on a default invocation.
- **Initialization & Stability:** Initialize $\mu \sim \mathcal{U}(-0.1, 0.1)$ (or Kaiming) and $\rho$ so initial $\sigma \approx 0.05$ (`rho_init = -3.0`). Run $T = 50$ stochastic forward passes at inference via `predict_mc()`.

---

### 4.2 Masked Light-Curve Transformer (`src/decam_snia/models/transformer.py`)

#### 4.2.1 Irregular Epoch Tokenization & Unmasked-Only Scale Contract
Unlike the nightly-pivoted RNN, the Transformer consumes every clean single-band photometric observation directly as an irregular token $i \in \{1, \dots, L\}$ (up to $L_{\max} = 256$; if $n_{\text{clean}} > 256$, retain the 256 epochs closest in $|\text{MJD} - t_{\text{anchor}}|$ to capture the full rise, peak, and decline without truncating the transient).

**Anti-Leakage Scale & Time Anchor Computation:**
Let $U \subseteq \{1, \dots, L\}$ denote the index set of **unmasked** valid tokens during SSL pretraining (and all valid tokens $U = \{1, \dots, L\}$ during fine-tuning and inference):
1. **Robust Per-LC Scale (Unmasked-Only):**
   $$s_{\text{lc}}(U) = \max\!\Big(\operatorname{quantile}_{0.99}\big(\{|f_i| : i \in U\} \cup \{\sigma_i : i \in U\}\big),\; 10^{-3}\Big)$$
   Computing $s_{\text{lc}}$ strictly from $U$ guarantees that a masked peak-flux epoch can **never** leak its amplitude through the normalization denominator!
2. **Temporal Anchor (Unmasked-Only):**
   $$t_{\text{anchor}}(U) = \text{MJD}_{\arg\max_{i \in U} (f_i / \sigma_i)} \quad (\text{highest-S/N unmasked epoch})$$
   During SSL pretraining and supervised training, add a small random shift $\delta t \sim \mathcal{U}(-5.0, +5.0)\text{ d}$ to $t_{\text{anchor}}$ so the model does not overfit exact peak alignment and transfers cleanly to early-epoch partial light curves. Set $\Delta t_i = \text{MJD}_i - t_{\text{anchor}}$ (in days).

**Per-Token Continuous Input Vector $\mathbf{u}_i \in \mathbb{R}^5$:**
For each epoch $i$, construct the 5-dimensional continuous feature tuple:
$$\mathbf{u}_i = \begin{bmatrix} \text{flux\_norm}_i \\ \text{fluxerr\_norm}_i \\ \text{asinh\_flux}_i \\ \text{log\_snr}_i \\ \text{clean\_flag}_i \end{bmatrix} = \begin{bmatrix} \operatorname{clip}\!\big(f_i / s_{\text{lc}}(U),\; -50,\; 50\big) \\ \operatorname{clip}\!\big(\sigma_i / s_{\text{lc}}(U),\; 10^{-6},\; 50\big) \\ \operatorname{asinh}\!\big(f_i / (0.05 \cdot s_{\text{lc}}(U))\big) \\ \operatorname{sign}(f_i) \cdot \ln\!\big(1 + |f_i| / \sigma_i\big) \\ \mathbb{I}[\text{PHOTFLAG}_i\ \&\ 1016 = 0] \end{bmatrix}$$
- Every component is finite and well-behaved for zero and negative sky-noise fluxes (`FLUXCAL <= 0`).
- Under default hard filtering, `clean_flag` $= 1.0$ for all valid epochs (and $0.0$ for padding tokens; supports future `--keep-flagged-epochs` ablations without changing tensor shapes).

#### 4.2.2 Continuous Fourier Time Encoding, Band Embedding & Global Observable Vector $\mathbf{g}_{\text{obs}}$
1. **Continuous Fourier/Sinusoidal Time Encoding (`ContinuousTimeFourier`):**
   Use $K = 16$ log-spaced frequencies spanning periods from $P_{\min} = 0.5\text{ d}$ to $P_{\max} = 500.0\text{ d}$:
   $$\omega_k = \frac{2\pi}{P_{\min}} \left(\frac{P_{\min}}{P_{\max}}\right)^{\frac{k}{K-1}}, \quad k = 0, \dots, K-1$$
   $$\boldsymbol{\phi}(\Delta t_i) = \big[\sin(\omega_0 \Delta t_i), \cos(\omega_0 \Delta t_i), \dots, \sin(\omega_{K-1} \Delta t_i), \cos(\omega_{K-1} \Delta t_i)\big] \in \mathbb{R}^{32}$$
   followed by a learned projection $\mathbf{e}_{\text{time}}(\Delta t_i) = W_t \boldsymbol{\phi}(\Delta t_i) + \mathbf{b}_t \in \mathbb{R}^{128}$ (with `GELU` + `Linear(128, 128)`).
2. **Learned DECam Passband Embedding:**
   $$\mathbf{e}_{\text{band}}(b_i) = \mathrm{Embedding}(b_i) \in \mathbb{R}^{128}, \quad b_i \in \{0:g, 1:r, 2:i, 3:z, 4:\text{PAD}\}$$
3. **Token Embedding Fusion:**
   - For an **unmasked** epoch $i \in U$:
     $$\mathbf{e}_i = \mathrm{LayerNorm}\!\big(\mathrm{MLP}_{\text{feat}}(\mathbf{u}_i) + \mathbf{e}_{\text{time}}(\Delta t_i) + \mathbf{e}_{\text{band}}(b_i)\big) \in \mathbb{R}^{128}$$
   - For a **masked** epoch $i \in M$ (during 30% SSL pretraining): replace $\mathrm{MLP}_{\text{feat}}(\mathbf{u}_i)$ with a learned parameter vector $\mathbf{e}_{\text{MASK}} \in \mathbb{R}^{128}$, while **keeping $\mathbf{e}_{\text{time}}(\Delta t_i)$ and $\mathbf{e}_{\text{band}}(b_i)$ 100% visible** as query coordinates:
     $$\mathbf{e}_i = \mathrm{LayerNorm}\!\big(\mathbf{e}_{\text{MASK}} + \mathbf{e}_{\text{time}}(\Delta t_i) + \mathbf{e}_{\text{band}}(b_i)\big) \in \mathbb{R}^{128}$$
4. **Global Observable Photometric Scale Vector $\mathbf{g}_{\text{obs}} \in \mathbb{R}^{12}$ (Strictly Redshift-Free):**
   Because `cosmo_quantile` removes absolute flux scale, we extract a compact, strictly redshift-free observable photometric vector $\mathbf{g}_{\text{obs}}(U)$ computed **strictly from unmasked epochs $U$**:
   - $\log_{10}(s_{\text{lc}}(U))$ (1) — apparent scale magnitude proxy
   - $\log_{10}(\operatorname{median}_{i \in U} \sigma_i + 10^{-3})$ (1) — typical noise floor
   - Per-band fraction of valid observations $n_{b}(U) / |U|$ for $b \in \{g,r,i,z\}$ (4)
   - Per-band peak `flux_norm` $\max_{i \in U_b} \text{flux\_norm}_i$ for $b \in \{g,r,i,z\}$ (`0.0` if band absent in $U$) (4)
   - $\ln(1 + |U|)$ (1) — observation count
   - $\ln(1 + \max_{i \in U}\text{MJD}_i - \min_{i \in U}\text{MJD}_i)$ (1) — observed temporal baseline span in days
   - Standardized using `StandardScaler` fit strictly on the Train split.
   - Prepend a learned `[CLS]` token modulated by $\mathbf{g}_{\text{obs}}$:
     $$\mathbf{e}_{\text{CLS}} = \mathrm{LayerNorm}\!\big(\mathbf{c}_0 + W_g \mathbf{g}_{\text{obs}}\big) \in \mathbb{R}^{128}$$
   - *(Note: During `cosmo`-strict ablation, $W_g \mathbf{g}_{\text{obs}}$ can be zeroed out via `use_global_scale=False` to test pure brightness-invariant shape classification.)*

#### 4.2.3 Pre-LN Transformer Encoder Backbone
- **Input sequence:** $\mathbf{E} = [\mathbf{e}_{\text{CLS}}, \mathbf{e}_1, \dots, \mathbf{e}_L] \in \mathbb{R}^{B \times (L+1) \times 128}$.
- **Encoder:** $N = 4$ layers of Pre-LN `nn.TransformerEncoderLayer` (`d_model=128`, `nhead=4`, `dim_feedforward=512`, `activation="gelu"`, `dropout=0.1`, `norm_first=True`, `batch_first=True`) followed by a final `nn.LayerNorm(128)`.
- **Padding Mask:** `src_key_padding_mask` of shape `[B, L+1]` with `False` for `[CLS]` and valid epochs, `True` for padded positions.
- **Parameter Budget:** **~884K parameters** — trains 60 SSL epochs over 12,373 real Train LCs in `5.6 min` on an RTX 3080 (`880 MB` peak VRAM with `bf16` autocast, batch size `128`), and runs inference / smoke epochs cleanly on CPU laptops in notebooks.

#### 4.2.4 30% Dynamic Masked Pretraining Objective (`pretrain_transformer.py`)
- **Dataset (100% Inductive SSL):** Strictly the **70% Train split** (`13,790` valid observed DES light curves, zero labels). A deterministic Knuth-hash 10% subset *inside Train* (`1,417` LCs) is reserved as the SSL early-stopping holdout, leaving `12,373` LCs for gradient updates; `val` and `test` light curves are never read during pretraining. *(Note: `fit_gobs_scaler` should be fit strictly on the `12,373` SSL-train subset rather than all `13,790` outer Train LCs for maximal internal hygiene.)*
- **Dynamic Per-Epoch Masking (`mask_ratio = 0.30`):**
  - Each training epoch, independently draw a mask $M \subset \{1, \dots, L\}$ with $|M| = \max(1, \lfloor 0.30 \cdot L \rfloor)$ while guaranteeing $|U| = L - |M| \ge 2$ (light curves with $L < 3$ are skipped during SSL).
  - Recompute $s_{\text{lc}}(U)$, $t_{\text{anchor}}(U)$, $\mathbf{u}_i$, and $\mathbf{g}_{\text{obs}}(U)$ strictly from $U$.
  - Replace features on $i \in M$ with $\mathbf{e}_{\text{MASK}}$ while keeping $(\Delta t_i, b_i)$ intact.
- **Reconstruction Head & Loss:**
  - Lightweight 2-layer MLP head `MLP_recon: 128 -> 128 -> 2` predicting normalized flux $\hat{f}_i$ and optional log-scale $\log \hat{s}_i$ at every masked position $i \in M$.
  - **Primary Loss — Uncertainty-Weighted Huber Loss** ($\delta = 0.5$):
    $$\mathcal{L}_{\text{Huber}} = \frac{1}{\sum_{i \in M} w_i} \sum_{i \in M} w_i \, \mathrm{Huber}_\delta\!\left(\hat{f}_i - \text{flux\_norm}_i\right), \qquad w_i = \operatorname{clip}\!\left(\frac{1}{\text{fluxerr\_norm}_i^2 + 0.05^2},\; 0.1,\; 100.0\right)$$
  - **Optional Loss Mode — Heteroscedastic Gaussian NLL** (`loss_type="gaussian_nll"`):
    $$\mathcal{L}_{\text{GNLL}} = \frac{1}{|M|} \sum_{i \in M} \left[\frac{(\hat{f}_i - \text{flux\_norm}_i)^2}{2(\hat{\sigma}_i^2 + \text{fluxerr\_norm}_i^2)} + \frac{1}{2}\ln(\hat{\sigma}_i^2 + \text{fluxerr\_norm}_i^2)\right]$$
    where $\hat{\sigma}_i = \operatorname{softplus}(\hat{s}_i) + 10^{-3}$ captures predictive model uncertainty alongside measurement noise $\text{fluxerr\_norm}_i$.
- **Optimization:** `AdamW(lr=3e-4, weight_decay=1e-2)`, 5-epoch linear warmup + cosine decay to `1e-5`, batch size `128`, `60` epochs, mixed precision (`torch.amp.autocast("cuda", dtype=torch.bfloat16/float16)` when CUDA available).

#### 4.2.5 Fine-Tuning Head & Exact Latent Vector $\mathbf{z}(X)$ for XGBoost
Given encoder output $[\mathbf{h}_{\text{CLS}}, \mathbf{H}_{1:L}] \in \mathbb{R}^{B \times (L+1) \times 128}$ and valid-token mask $V_i \in \{0, 1\}$:
1. **Attention Pooling (`AttnPool`):**
   $$a_i = \mathbf{v}^\top \tanh(W_a \mathbf{h}_i + \mathbf{b}_a), \qquad \alpha_i = \frac{V_i \exp(a_i)}{\sum_{j=1}^L V_j \exp(a_j)}, \qquad \mathbf{h}_{\text{attn}} = \sum_{i=1}^L \alpha_i \mathbf{h}_i \in \mathbb{R}^{128}$$
   where $W_a \in \mathbb{R}^{64 \times 128}$, $\mathbf{v} \in \mathbb{R}^{64}$ (masked positions set to $-\infty$ prior to softmax).
2. **Masked Mean Pooling (`MeanPool`):**
   $$\mathbf{h}_{\text{mean}} = \frac{\sum_{i=1}^L V_i \mathbf{h}_i}{\max(\sum_{i=1}^L V_i, 1)} \in \mathbb{R}^{128}$$
3. **Concatenation, Linear Projection & LayerNorm ($\mathbf{z}(X) \in \mathbb{R}^{64}$):**
   $$\mathbf{z}(X) = \mathrm{LayerNorm}\!\left(W_{\text{lat}} \big[\mathbf{h}_{\text{CLS}} \;\|\; \mathbf{h}_{\text{attn}} \;\|\; \mathbf{h}_{\text{mean}}\big] + \mathbf{b}_{\text{lat}}\right) \in \mathbb{R}^{64}$$
   where $W_{\text{lat}} \in \mathbb{R}^{64 \times 384}$.
4. **Programmatic Contract:**
   - `model.encode_latent(batch) -> torch.Tensor` returns exact float32 tensor of shape `[B, 64]`.
   - `model.forward_classify(batch) -> tuple[torch.Tensor, torch.Tensor]` returns `(logits [B, C], z [B, 64])` where `logits = W_cls(Dropout(z)) + b_cls`.
   - `model.encode_latent_mc(batch, n_samples=20) -> tuple[Tensor, Tensor]` keeps Transformer dropout enabled across $T=20$ stochastic forward passes, returning mean latent $\bar{\mathbf{z}} \in \mathbb{R}^{B \times 64}$ and per-dimension epistemic std $\boldsymbol{\sigma}_{\mathbf{z}} \in \mathbb{R}^{B \times 64}$ (plus scalar summary $\|\boldsymbol{\sigma}_{\mathbf{z}}\|_2$).

#### 4.2.6 Out-of-Fold ($K=5$-Fold) Train Latent Extraction & Three Complementary Hybrid Protocols
In Track A, the spectroscopic Train split contains only `356` light curves (`248` Ia / `108` Non-Ia). Extracting in-sample embeddings $\mathbf{z}_{\text{train}}$ from a Transformer fine-tuned on all `356` examples produces memorized embeddings (apparent Train ROC-AUC `1.000`), causing XGBoost to under-regularize.

To make the representation-to-tree boundary transparent and auditable, we implement and report **three** complementary Transformer + XGBoost protocols side-by-side:

1. **Aligned 5-Fold OOF Hybrid (`tfx_pretrained_xgb`, M6 — OOF `0.956`, Test `0.980`):**
   - Initialize 5 fold models $f_0, \dots, f_4$ from the **identical** inductively pretrained Transformer checkpoint and **identical** deterministic seed for `(AttnPool, W_lat, W_cls)` (keeping latent coordinate bases aligned: Val pairwise mean cosine similarity `0.770`, min `0.579` vs. scratch `0.584`, min `0.232`, logged in `artifacts/transformer_xgb/latent_alignment.json`).
   - Fine-tune each $f_k$ on Track A Train rows with `cv_fold != k` (`backbone_lr = 1e-4`, `head_lr = 1e-3`, `weight_decay = 2e-2`, `dropout = 0.20`, cosine LR decay), early-stopping on the spectroscopic `Val` split (`n=76`, `patience = 10`, max epochs `40`) so fold $k$ is completely untouched by checkpoint selection.
   - Extract out-of-fold embeddings $\mathbf{z}_{\text{OOF}}(i) = f_k(X_i)$ for Train row $i$ in fold $k$, and the 5-fold mean $\bar{\mathbf{z}}(X) = \frac{1}{5}\sum_{k=0}^4 f_k(X)$ for Val/Test; fit a single XGBoost on `[\mathbf{z}_{\text{OOF}} \| \mathbf{g}_{\text{obs}}]`.
   - **Explicit Methodological Caveat (Second-Order Cross-Fold Coupling in `oof_xgb`):** While `tfx_pretrained_xgb` has **zero Test-set leakage**, its internal OOF CV score (`0.956`) exhibits slight second-order representation coupling: XGBoost fold $k$ trains on $\mathbf{z}_{\text{OOF}}[\text{folds} \neq k]$, whose vectors were emitted by fold Transformers $f_j$ ($j \neq k$) that did see fold $k$'s labels during backbone fine-tuning. Furthermore, reusing the `76`-object `Val` split across fold early stopping, XGBoost early stopping, $\tau^*$, and Platt/Isotonic calibration can introduce mild Val optimism (not Test leakage).
2. **Strictly End-to-End Fold-Decoupled Paired Ensemble (`tfx_pretrained_xgb_paired` — OOF `0.949`, Test `0.976`, best Test Brier `0.049`):**
   - For each fold $k$, train $\text{XGB}_k$ exclusively on fold model $f_k$'s embeddings of `cv_fold != k`, and predict held-out fold $k$ via `fold k -> f_k -> XGB_k` (and average the 5 paired probability outputs on Test).
   - **Zero cross-fold representation coupling on OOF** (neither $f_k$ nor $\text{XGB}_k$ ever sees fold $k$), and **zero cross-fold latent-basis rotation risk** — serving as the cleanest leak-free OOF comparator (`0.949` OOF vs. `0.956` aligned, $\Delta = -0.007$, 95% paired CI `[-0.027, +0.011]`).
3. **Zero-Drift Frozen SSL Control (`tfx_frozen_xgb` — OOF `0.944`, Test `0.971`):**
   - Extracts frozen pretrained embeddings $\mathbf{z}_{\text{frozen}}(X)$ directly from the inductive SSL checkpoint (zero supervised backbone updates, zero label coupling), quantifying how much of the gain comes purely from unsupervised DECam pretraining vs. supervised fine-tuning.

---

### 4.3 XGBoost Classifier, Feature Ablations & 7-Model Benchmark Matrix

#### 4.3.1 Tabular Photometric Summary Features (`tabular_features.py`, Strictly Redshift-Free)
For the `Tabular Summary Features + XGBoost` baseline and the optional hybrid feature enrichments, extract ~28 physically interpretable, strictly redshift-free features per light curve (native `NaN` when a band is absent):
- **Global Observable Scale (`g_obs`, 12 features):** Same 12 quantities defined in §4.2.2 (`log10_scale`, `log10_med_err`, per-band obs fractions, per-band peak normalized flux, `log1p_nobs`, `log1p_baseline_days`).
- **Multi-Band Color Proxies (6 features):** Flux-ratio colors near peak (`asinh` peak flux differences $g-r$, $r-i$, $i-z$, $g-i$) and integrated flux ratios $\log\!\big((\sum f_b^+ + \epsilon)/(\sum f_{b'}^+ + \epsilon)\big)$ for $(g/r, r/i)$.
- **Temporal Morphology & Variability (10 features):** Rise time ($t_{\text{peak}} - t_{\text{half\_max,rise}}$), decline time ($t_{\text{half\_max,fall}} - t_{\text{peak}}$), rise/decline asymmetry ratio, FWHM width, peak S/N across all bands, fraction of detections (`is_detect`), pre-peak baseline RMS (`flux_norm` for $\Delta t < -25\text{ d}$, crucial for flagging persistent AGN!), post-peak excess flux ($\Delta t > +60\text{ d}$, flags slow SLSNe/AGN), von Neumann $\eta$ variability index, and reduced $\chi^2$ vs. constant flux.

#### 4.3.2 XGBoost Configuration, Calibration & Interpretability (`xgboost_hybrid.py`)
- **Hyperparameters (Small-$N$ Regularized Defaults):**
  - `objective = "binary:logistic"` (Track A / Track B-Binary) or `"multi:softprob"` (`num_class = 3`, Track B-3Class; with a CPU one-vs-rest binary fallback `_fit_ovr` if `xgboost` 3.2's CUDA build encounters a host driver without a visible GPU — persistence must serialize all `num_classes` OVR boosters when active).
  - `eval_metric = ["aucpr", "logloss"]` (binary) or `"mlogloss"` (3-class): XGBoost logs `aucpr` while **early-stopping on the last metric (`logloss`)**, because `aucpr` on the `n=76` spectroscopic Val split saturates within 1–3 trees and stops training prematurely (stopping M6 at 2 trees / OOF `0.903` in early runs).
  - `tree_method = "hist"`, `n_estimators = 1000`, `early_stopping_rounds = 50` (monitored strictly on `val` split)
  - `max_depth = 4`, `learning_rate = 0.03`, `subsample = 0.8`, `colsample_bytree = 0.7`, `min_child_weight = 5`, `reg_alpha = 1.0`, `reg_lambda = 5.0`
  - Class imbalance: `scale_pos_weight = N_neg_train / N_pos_train` (binary) or `class_balanced` sample weights (Track B).
- **Latent Feature Ablation Ladder (All Evaluated on Identical Splits):**
  1. `z_only`: $\mathbf{z} \in \mathbb{R}^{64}$
  2. `z_plus_gobs`: $[\mathbf{z} \;\|\; \mathbf{g}_{\text{obs}}] \in \mathbb{R}^{76}$ (**Primary Headline Hybrid Configuration**)
  3. `z_plus_gobs_unc`: $[\mathbf{z} \;\|\; \mathbf{g}_{\text{obs}} \;\|\; \boldsymbol{\sigma}_{\mathbf{z}} \;\|\; r_{\text{recon}}] \in \mathbb{R}^{141}$ (adds MC-dropout latent std and mean masked reconstruction residual as explicit OOD/anomaly signals)
  4. `z_plus_tabular`: $[\mathbf{z} \;\|\; \mathbf{f}_{\text{tab}}] \in \mathbb{R}^{92}$
  5. `z_plus_gobs_hostz`: Isolated metadata ablation (`80` features) adding `(hostgal_specz, hostgal_specz_err, host_z_missing, mwebv)` with 50% train-time redshift dropout (since `hostgal_photoz` is `-999` upstream)
- **Probability Calibration Check:** Compare raw XGBoost probabilities against **Platt (logistic) scaling** and **Isotonic regression** fit strictly on the `val` split (never `test`), reporting Brier score and ECE before and after calibration.
- **Exact TreeSHAP Interpretability:** Compute per-sample Shapley values natively via `booster.predict(dmatrix, pred_contribs=True)` (XGBoost 3.2.0 built-in, zero external dependencies), aggregating contributions across latent dimensions $\mathbf{z}$ vs. physical features $\mathbf{g}_{\text{obs}}$ / $\mathbf{f}_{\text{tab}}$ to verify physical attribution.

#### 4.3.3 Full 7-Model Benchmark Matrix (+ Official DES References)

| # | Model Name | SSL Pretraining | Sequence Backbone | Classifier Head | Uncertainty Support | Scientific Role in Ablation |
|---:|---|:---:|---|---|:---:|---|
| 1 | `SuperNNova Baseline BiGRU` | None | 2-layer BiGRU (`cosmo_quantile`) | Linear | Point estimate | Faithful Möller & de Boissière (2020) baseline |
| 2 | `SuperNNova MC-Dropout BiGRU` | None | 2-layer BiGRU + `LockedDropout` | Linear ($T=50$) | Predictive Entropy, BALD MI, $\sigma_p$ | Variational dropout uncertainty baseline |
| 3 | `SuperNNova BBB BiGRU` | None | 2-layer `BayesGRU` (Blundell prior) | `BayesLinear` ($T=50$) | Full weight posterior, BALD MI | Full Bayesian RNN ELBO recreation |
| 4 | `Scratch Transformer + XGBoost` | **None** | 4-layer Pre-LN Transformer (random init) | OOF $\mathbf{z}+\mathbf{g}_{\text{obs}}$ $\to$ XGBoost | Tree ensemble / MC | **Isolates SSL gain** (Model 6 vs. Model 4) |
| 5 | `Pretrained Transformer + Linear` | **30% Masked (Train)** | 4-layer Pre-LN Transformer (SSL) | Linear head (end-to-end) | MC-Dropout ($T=20$) | **Isolates XGBoost gain** (Model 6 vs. Model 5) |
| 6 | `Pretrained Transformer + XGBoost` *(Primary Novel Model)* | **30% Masked (Train)** | 4-layer Pre-LN Transformer (SSL) | 5-fold OOF $\mathbf{z}+\mathbf{g}_{\text{obs}}$ $\to$ XGBoost | MC $\boldsymbol{\sigma}_{\mathbf{z}}$ + Recon Error | Full proposed semi-supervised hybrid |
| 7 | `Tabular Summary + XGBoost` | None | None (28 physics/LC summaries) | XGBoost | Point / calibrated | **Isolates deep representation gain** (Model 6 vs. Model 7) |
| Ref | `DES Official PROB_SNN* / Moller2024` | *(Sim-trained)* | Upstream DES SuperNNova / SCONE / SNIRF | Precomputed CSV probs | N/A | External reference & concordance check (explicitly noting sim training + host-$z$ for `V19` vs. no-$z$ for `Moller2024`) |

---

## 5. Benchmarks, Metrics & Early-Epoch Protocol (`src/decam_snia/evaluation/`)

### 5.1 Complete Metric Definitions (`metrics.py`, `uncertainty.py`)

Given binary ground-truth labels $y_i \in \{0, 1\}$ and predicted SN Ia probabilities $\hat{p}_i \in [0, 1]$ on a held-out evaluation set of size $N$:
1. **Threshold-Free Discrimination:**
   - **ROC-AUC:** Area under the Receiver Operating Characteristic curve.
   - **PR-AUC (Average Precision):** $\mathrm{AP} = \sum_n (R_n - R_{n-1}) P_n$ (primary model-selection metric on Val because survey non-Ia contamination dominates under class imbalance).
2. **Cosmology Operating-Point Metrics:**
   - **SN Ia Purity (Precision):** $\mathrm{Purity}(\tau) = \frac{\mathrm{TP}(\tau)}{\mathrm{TP}(\tau) + \mathrm{FP}(\tau)}$.
   - **SN Ia Efficiency (Recall):** $\mathrm{Efficiency}(\tau) = \frac{\mathrm{TP}(\tau)}{\mathrm{TP}(\tau) + \mathrm{FN}(\tau)}$.
   - **F1 Score:** Evaluated at the threshold $\tau^*$ maximizing F1 **strictly on the `val` split** (plus canonical $\tau = 0.5$ reported alongside).
   - **Purity @ 90% Efficiency & Purity @ 95% Efficiency:** Interpolated precision at $\mathrm{Efficiency} \ge 0.90$ and $\ge 0.95$ (directly reflects DES cosmology contamination tolerance).
3. **Probability Calibration:**
   - **Brier Score:** $\mathrm{Brier} = \frac{1}{N}\sum_{i=1}^N (\hat{p}_i - y_i)^2$.
   - **Expected Calibration Error (ECE):** With $B = 10$ uniform probability bins $I_b = \big(\frac{b-1}{B}, \frac{b}{B}\big]$:
     $$\mathrm{ECE} = \sum_{b=1}^{B} \frac{|I_b|}{N} \left|\operatorname{acc}(I_b) - \operatorname{conf}(I_b)\right|$$
     accompanied by reliability diagrams.
4. **Uncertainty & OOD Detection (`uncertainty.py`):**
   - Given $T$ stochastic posterior draws $\{p^{(t)}\}_{t=1}^T$ and predictive mean $\bar{p} = \frac{1}{T}\sum_t p^{(t)}$:
     - **Total Predictive Entropy:** $H(\bar{p}) = -\sum_c \bar{p}_c \ln(\bar{p}_c + 10^{-12})$
     - **Epistemic Uncertainty (BALD Mutual Information):** $\mathrm{MI} = H(\bar{p}) - \frac{1}{T}\sum_{t=1}^T H(p^{(t)})$
     - **Posterior Standard Deviation:** $\sigma_p = \operatorname{std}_t(p_{\text{Ia}}^{(t)})$
   - **OOD Stress Test:** Compare mean/median $H(\bar{p})$, $\mathrm{MI}$, and Transformer masked reconstruction error across (a) in-distribution Test SNe Ia (`SNIa`) and CC SNe (`CC_II`, `CC_Ibc`) vs. (b) non-SN/rare spectroscopic classes (`AGN`, `SLSN`, `TDE`, `M-Star`) and untyped `label == 0` Test transients; report **OOD Detection AUROC** (treating rare/non-SN classes as OOD).
5. **Statistical Uncertainty (Small-$N$ Rigor & Paired Model Comparison):**
   - Because the locked Spectroscopic Test set contains **`76`** objects (`53` Spec Ia, `23` Spec Non-Ia), **every** headline Test metric is reported with **95% percentile stratified bootstrap confidence intervals** ($B = 1,000$ resamples with fixed seed) alongside companion **5-fold OOF Train metrics** (`n = 356`, quoting strictly fold-decoupled `tfx_pretrained_xgb_paired` [`0.949`] and `tfx_frozen_xgb` [`0.944`] next to aligned `tfx_pretrained_xgb` [`0.956`]) for lower-variance comparison.
   - **Paired Bootstrap $\Delta\text{AUC}$ Requirement:** Never infer model equivalence or statistically significant separation from whether marginal 95% bootstrap CIs overlap. Model-to-model claims must use **paired stratified bootstrap $\Delta\text{AUC}$** on identical `SNID`s (`n = 76` for internal comparisons, `n = 75` against DES `prob_snn_main`, and `n = 356` on OOF).

### 5.2 Stratification & Early-Epoch Partial Light-Curve Protocol (`early_epoch.py`)
1. **Shallow vs. Deep Field Breakdown:** Report ROC-AUC, PR-AUC, F1, Purity @ 90% Eff, and Brier Score separately for `field_tier == "shallow"` (`C1, C2, E1, E2, S1, S2, X1, X2`; `n = 58` Test) and `field_tier == "deep"` (`C3, X3`; `n = 18` Test) to verify performance is not driven by deep-field cadence or S/N shortcuts.
2. **Early-Epoch Partial Light-Curve Evaluation (Real-Time Broker Simulation):**
   - Evaluates **both** causal discovery-anchored horizons (`mjd_anchor_causal`, falling back `mjd_trigger > 0` $\to$ `mjd_detect_first > 0` $\to$ `mjd_first_clean`) and peak-relative horizons (`peak_mjd`, falling back to `peak_mjd_flux` only if `peak_mjd` is `NaN`):
     - **Causal (`anchor`):** $\Delta_{\text{cut}} \in \{+3\text{ d},\; +7\text{ d},\; +14\text{ d},\; +30\text{ d}\}$
     - **Peak-relative (`peak`):** $\Delta_{\text{cut}} \in \{0\text{ d},\; +5\text{ d},\; +15\text{ d},\; +\infty\text{ (full LC)}\}$
     retaining strictly epochs satisfying $\text{MJD}_i \le t_{\text{ref}} + \Delta_{\text{cut}}$.
   - **Strict Zero-Future-Leakage Prefix Normalization & Stochastic Consistency:** For each $\Delta_{\text{cut}}$, recompute `cosmo_quantile` scale $s_{\text{lc}}$, temporal anchor $t_{\text{anchor}}$, nightly pivots, $\mathbf{g}_{\text{obs}}$, and tabular summary features **strictly from the truncated prefix** (never normalizing by a future peak flux!). Stochastic models (`M2` MC-Dropout, `M3` BBB, `M5` Transformer+Linear) must run with their headline MC sampling (`T = 50` / `T = 20`) inside `load_predictor()` so the `full` horizon in `early_epoch.csv` matches `summary.csv`. Track both classification metrics on prefixes with $\ge 2$ clean epochs and the fraction of Test events passing the $\ge 2$-epoch trigger requirement at each horizon.

---

## 6. 2-Tier 4-Notebook Educational Curriculum (`notebooks/` & `scripts/curriculum/`)

All four notebooks are designed for collaborative learning with teammates **Audrey Cole** and **Daryna Yushchenko** and generated from a single source of truth (`scripts/curriculum/nb01.py..nb04.py` via `scripts/build_curriculum_notebooks.py`) so both tiers stay aligned 1-to-1 (identical sections, exercise numbers, function/class signatures, and autograder `assert` cells, verified by `tests/test_notebooks_structure.py`):

- **Tier 1 — Student Assignments (`notebooks/01..04.ipynb`):** Unexecuted exercise scaffolds containing background guidance (physical motivation, LaTeX equations, tensor/DataFrame shapes, pitfalls), `# === YOUR CODE HERE ===` / `raise NotImplementedError` stubs, collapsible hints, and `assert` self-check cells that print `✓ Exercise X.Y passed!`.
- **Tier 2 — Executed Answer Key (`notebooks/solutions/01..04_*_solution.ipynb`):** Fully solved and executed end-to-end with inline figures and passing self-checks. Core ML logic is written out transparently in PyTorch / NumPy / XGBoost inside the cells (nothing hidden behind opaque `decam_snia.models` imports).
- **CPU/GPU Portability via Checkpoint Bridges:** Instead of a monolithic `FAST_MODE` switch that hides model code, students implement every architecture and run a short smoke training loop, followed by a `LOAD_PRETRAINED_CHECKPOINT = True` cell that loads the Stage-4 trained weights from `artifacts/` **directly into the student's own classes** (matching module/parameter names) so full downstream evaluations reproduce reported numbers even on a CPU laptop.

| Notebook | Core Exercises (4 per Notebook, 16 Total) | Key Walkthroughs & Visualizations |
|---|---|---|
| `01_des_sn5yr_data_exploration.ipynb` | **1.1** SNANA `PTROBS` slicing, `-777` sentinels, band normalization, `PHOTFLAG & 1016` <br>**1.2** Negative flux (`29.1%` clean epochs): `cosmo_quantile` + Luptitudes (`asinh`) <br>**1.3** Exact `0/1/2` taxonomy (`354` Ia, `154` spec non-Ia [`129` strict + `25` `?`], `60` ambiguous) <br>**1.4** Leak-free stratified `70/15/15` split (`356/76/76` Track A) + `griz` & sim-vs-real plots | • Multi-band $griz$ gallery (`SNIa`, `SNII`, `SLSN-I`, `AGN`, `Photometric Ia`) <br>• Empirical `SNTYPE` reconciliation & shallow vs. deep cadence histograms <br>• Raw vs. `cosmo_quantile` vs. `asinh` flux scaling <br>• Optional sim-vs-real comparison (guarded by `if P.sim_catalog.exists():`) |
| `02_supernnova_recreation.ipynb` | **2.1** Nightly pivoting ($\Delta t \le 0.1\text{ d}$, min-err tie-break) $\to$ 13-D steps <br>**2.2** `SuperNNovaBaselineRNN` + training loop + Stage-4 checkpoint bridge (Test `0.920`) <br>**2.3** `LockedDropout` (time-locked mask) + MC-Dropout Predictive Entropy & BALD MI <br>**2.4** `BayesLinear`, Blundell scale-mixture prior, tempered ELBO (`β=0.1` vs `β=1.0`), calibration vs. DES `PROB_SNN` | • `LockedDropout` mask consistency audit across time steps <br>• Training curves (CE vs. tempered/exact BBB ELBO) <br>• Reliability diagrams (ECE & Brier) & OOD uncertainty by spectroscopic group <br>• Sim→Real transfer diagnostic |
| `03_masked_transformer_pretraining.ipynb` | **3.1** Continuous-time Fourier encoding ($0.5\text{–}500\text{ d}$) + DECam band embeddings <br>**3.2** Leakage-free 30% masking (boosting masked peak $\times 100$ $\Rightarrow$ bit-identical visible inputs) <br>**3.3** Pre-LN Transformer encoder + uncertainty-weighted Huber loss <br>**3.4** `pretrain_one_epoch`, 2-epoch smoke run + SSL checkpoint bridge, reconstructions, PCA/t-SNE | • Fourier time-encoding basis heatmap <br>• Masked reconstruction gallery with $1\sigma$ error bars (`0.0100` vs `0.0618` zero-predictor loss) <br>• Zero-label SSL reconstruction error as anomaly score (`0.894` untyped-0 AUROC) <br>• 2D PCA/t-SNE of frozen SSL $\mathbf{z}(X)$ colored by `spec_subtype_group` |
| `04_transformer_xgboost_and_benchmarks.ipynb` | **4.1** `AttentionPooling` + 64-D `LatentProjection` $\mathbf{z}(X)$ + 12-D `g_obs` <br>**4.2** 5-fold OOF latent assembly + small-$N$ regularized XGBoost (`in-sample` vs. `OOF` trap) <br>**4.3** Purity@Efficiency, ECE, Brier, stratified bootstrap CIs & paired bootstrap $\Delta\text{AUC}$ <br>**4.4** Exact TreeSHAP (`95%` `z` / `5%` `g_obs`), 7-model + DES benchmark, 4 instructor reflections | • In-sample (`1.000`) vs. OOF (`0.986`) Train memorization table & fold cosine-alignment heatmap <br>• TreeSHAP bar + beeswarm plots & additivity check (`<2e-6`) <br>• ROC/PR curves, forest plot, paired $\Delta\text{AUC}$ comparisons, reliability diagrams <br>• Shallow vs. deep breakdown, causal/peak early-epoch curves, `59` `SNIa?` diagnostic |

---

## 7. Verification & Testing Contract (`tests/`)

All `245` tests (`.venv/bin/pytest -q`, ~100 s; 0 skipped) run via `pytest` on CPU. The core tests use realistic synthetic SNANA FITS files and light curves built in `tests/conftest.py` (with an optional `@pytest.mark.integration` marker for tests that validate real downloaded files in `data/processed/` when present).

### 7.1 `tests/test_data_pipeline.py`
- **`test_snana_ptrobs_slicing_and_sentinel_guard`:** Builds synthetic `HEAD`/`PHOT` FITS tables with `MJD == -777.0` sentinel rows between light curves; verifies exact 1-based inclusive slicing `phot[min-1:max]`, asserts `len == NOBS`, and asserts sentinel leakage raises immediately.
- **`test_band_and_snid_normalization`:** Verifies right-padded `'DES-g   '` and `'g'` both map to `("g", 0)` and whitespace-padded `SNID` strings join cleanly with integer CSV `CID`/`SNID` columns.
- **`test_dovekie_varnames_sn_parser`:** Verifies whitespace-delimited `VARNAMES:`/`SN:` parsing and `IDSURVEY == 10` filtering.
- **`test_photflag_and_sanity_filtering`:** Verifies epochs with `(PHOTFLAG & 1016) != 0`, `FLUXCALERR <= 0`, `NaN`, or `|FLUXCAL| >= 1e6` are removed while valid negative `FLUXCAL` (`PHOTFLAG == 0` and `4096`) is preserved.
- **`test_sntype_reconciliation_and_mapping`:** Verifies `SNTYPE in {1, 4} -> label=2` (`is_peculiar_ia` set for `4`), `SNTYPE in {5, 101} -> is_ambiguous_spec=True, is_spec_ia=False, is_spec_non_ia=False`, high-confidence vs. `?` Non-Ia flags (`is_spec_non_ia_strict`), `Class 1` (`prob_snn_main >= 0.5`), `label_hd_strict`, and fail-loud behavior on an unmapped non-zero `SNTYPE`.
- **`test_split_anti_leakage_and_stratification`:** Verifies zero `snid` overlap across `train`/`val`/`test`, `cv_fold == -1` on `val`/`test`, approximate 70/15/15 balance across `(label, is_spec_non_ia, field_tier)`, and that forbidden shortcut/target columns are rejected by `validate_model_inputs`.

### 7.2 `tests/test_models.py`
- **`test_supernnova_pivoting_and_normalizations`:** Verifies $\Delta t \le 0.1\text{ d}$ grouping picks min-`FLUXCALERR` tie-break, handles negative `FLUXCAL` with zero `NaN`/`Inf` under `cosmo_quantile`, `cosmo`, and `global` modes, and fits global scalers strictly on Train.
- **`test_supernnova_rnn_variants_forward_backward`:** Verifies forward/backward gradient flow for `SuperNNovaBaselineRNN`, `SuperNNovaMCDropoutRNN` (including verifying `LockedDropout` mask is identical across time dimension $L$ and stochastic across MC calls), and `SuperNNovaBBBRNN` (including finite non-zero KL divergence, Blundell scale-mixture log-prior, persistent weight reuse across time, and exact $1/(M \cdot B)$ ELBO scaling).
- **`test_transformer_unmasked_only_scaling_no_leakage`:** Modifies the flux of a **masked** peak epoch by $100\times$ and asserts the computed normalization scale $s_{\text{lc}}(U)$, time anchor $t_{\text{anchor}}(U)$, all unmasked token features $\mathbf{u}_{i \in U}$, and $\mathbf{g}_{\text{obs}}(U)$ remain **bit-for-bit identical** (proving zero leakage from masked tokens!). Also asserts $(\Delta t_i, b_i)$ remain non-zero/visible at masked positions.
- **`test_transformer_encode_latent_and_gradients`:** Verifies `encode_latent(batch)` returns exact shape `[B, 64]` with finite values, respects padding masks (changing padded garbage values does not alter $\mathbf{z}$), and supports `encode_latent_mc(batch, n_samples=5)`.
- **`test_xgboost_hybrid_and_treeshap`:** Verifies `XGBoostClassifierWrapper` trains cleanly on synthetic `z + g_obs` with `NaN` values, outputs calibrated probabilities in `[0, 1]`, produces exact TreeSHAP contributions summing to margin predictions, and round-trips `save()` / `load()` cleanly (including 3-class OVR fallback).

### 7.3 `tests/test_evaluation.py`
- **`test_classification_and_calibration_metrics`:** Verifies ROC-AUC, PR-AUC, F1, Purity @ 90%/95% Efficiency, Brier Score, ECE, and deterministic stratified bootstrap 95% CIs on known synthetic probability vectors.
- **`test_uncertainty_entropy_and_bald_mi`:** Verifies `H(mean) >= mean(H)` (non-negative BALD MI), `MI == 0` when all $T$ MC passes agree identically, and higher `MI` when draws disagree.
- **`test_early_epoch_prefix_truncation_no_future_leakage`:** Verifies `truncate_lightcurve(lc, t_ref + delta)` drops all epochs with `mjd > t_ref + delta` and recomputes `cosmo_quantile` scale strictly on the truncated prefix (altering post-cutoff fluxes produces bit-for-bit identical prefix features and model predictions).
- **`test_track_a_and_track_b_mask_purity`:** Verifies Track A masks exclude all `SNTYPE == 0` and `SNTYPE in {5, 101}` rows, and Track B headline Test evaluation uses strictly spectroscopic ground truth with zero pseudo-labels.

### 7.4 `tests/test_notebooks_structure.py`
- Verifies 1-to-1 structural alignment between all four student assignment notebooks (`notebooks/01..04.ipynb`) and executed answer-key notebooks (`notebooks/solutions/01..04_*_solution.ipynb`), confirming student notebooks are unexecuted with `# === YOUR CODE HERE ===` / `raise NotImplementedError`, solution notebooks are fully executed with zero errors, and every self-check `assert` cell is identical across both tiers.

---

## 8. Execution & Compute Budget Summary

| Stage | Script | Measured / Expected Runtime (RTX 3080) | Expected Runtime (CPU Laptop) | Primary Artifact Output |
|---|---|---:|---:|---|
| 1. Download | `scripts/download_des_data.py --include-sim-sample` | ~15–45 s (network) | ~15–45 s (network) | `data/raw/{main,tag_1_3,simulations}/` |
| 2. Build Dataset | `scripts/build_dataset.py --include-sim-sample --skip-download` | ~15–25 s | ~20–35 s | `data/processed/{catalog,lightcurves,sim_sample_*}.parquet`, `sequences_cache.pt`, `dataset_summary.json` |
| 3. SuperNNova (M1–M3 + ablations + Track B + sim→real) | `scripts/train_supernnova.py` | ~15–20 min | ~45–60 min | `artifacts/supernnova/{models,histories}/`, `artifacts/predictions/snn_*.parquet` |
| 4. Transformer 30% SSL (60 epochs) | `scripts/pretrain_transformer.py` | **5.6 min** (880 MB VRAM) | ~40–60 min (use saved ckpt bridge in NB03) | `artifacts/transformer_ssl/{pretrained_encoder.pt,history.json,recon_error.parquet}` |
| 5. OOF Fine-Tune + XGBoost (M4–M7 + controls + Track B) | `scripts/train_transformer_xgb.py` | ~15 min | ~40–50 min | `artifacts/transformer_xgb/{models/,oof_latents.npz,latent_alignment.json}`, `artifacts/predictions/{tfx,tab}_*.parquet` |
| 5b. Rounds 1–4 strict-CV pipelines (M8–M11) | `scripts/run_round{1..4}.py` + `scripts/register_round_models.py` | hours per round (features cached; tabular CPU ∥ neural GPU) | not recommended | `artifacts/iterations/round_N.json`, `artifacts/predictions/roundN_*.parquet`, `r{3,4}_*.parquet` |
| 6. Full Benchmarks, Early-Epoch & Plots | `scripts/run_benchmarks.py` | **8.9 min** (42 registered models, 1000-resample CIs) | ~15–20 min | `artifacts/benchmarks/{summary.csv,summary_all.csv,early_epoch.csv,metrics.json,figures/}` |
| 7. Curriculum Generation & Answer-Key Execution | `scripts/build_curriculum_notebooks.py` + `nbconvert --execute` | ~2.5 min | ~8–12 min | `notebooks/01..04.ipynb`, `notebooks/solutions/01..04_*_solution.ipynb` |

---

## 9. Rounds 1–4: Strict Fold-Decoupled CV, Physics/GP Features & the GP-Grid Neural Family (M8–M11)

After the 7-model benchmark, four iterative rounds (`scripts/run_round1.py` … `run_round4.py`) explored how far
Track A could be pushed without touching the split contract. The Train/Val/Test assignment never changed: the
`data/processed/splits.json` SHA-256 `6f3149bd…f9d7` is asserted before and after every run. The per-round
results are in `docs/ITERATION_LOG.md` and `artifacts/iterations/round_{1..4}.json`. The benchmark copies are
registered by `scripts/register_round_models.py`.

### 9.1 Three feature regimes & strict column guards (`data/dataset.py::validate_feature_columns`)

| regime | allowed context | rejected (raises `FeatureLeakageError`) |
|---|---|---|
| `lc_only` (= `phot_only`) | light curve only | every host column, `mwebv*`, redshifts, footprint/`field*`, DES probabilities, labels/`sntype`, SALT fits, `in_des_hd_*` |
| `phot_all` | + photometric host imaging | spec-z / photo-z, SED fits (`logmass`, `logsfr`, `logssfr`), `hostgal_color*`, host IDs/astrometry, `mwebv*` |
| `des_matched` (= `phot_plus_hostz`) | + exactly `hostgal_specz`, `hostgal_specz_err`, `hostz_missing`, `mwebv` and the derived `abs_mag_*`, `rest_*`, `mw_corr_*` | everything else above; derived prefixes are rejected in the other two regimes |

Every assembled feature matrix and every neural context block is passed through `validate_feature_columns` before
any fit. **`HOST_CLEAN`** (`features/round4_views.py`) is the 21-column scale/distance-invariant host context used by
the neural models: hostless/nuclear flags, DLR and SN–host separations (raw and `log1p`), host colours (`g−r`, `r−i`,
`i−z`, `g−i`, `g−z`), SN–host contrasts `Δm_host,{g,r,i,z,peak}`, surface-brightness colours and missing flags.
It contains no apparent host magnitudes or surface brightnesses, which are survey-depth shortcuts.
`DESM_CTX_CLEAN = HOST_CLEAN + DESM_SIM_COMPATIBLE + COSMO_NAMES` has 39 raw columns, which become 78-d after the
quantile→normal + missing-flag `SimContextScaler` / `RealContextScaler`.

### 9.2 Per-object feature caches (all strictly per-light-curve, computed identically for real and sims)

* **`physics-r2.0`** (`features/physics_features.py`, 189 `lc_only` columns; the Round 1 release had 171) plus 35 host
  columns (`phot_all`). The core is a **2-D Matérn-3/2 GP** in `(t, λ_eff)` with `λ_eff(g,r,i,z) = 4720/6415/7835/9260 Å`,
  `ℓ_λ = 4000 Å` and `ℓ_t ∈ {15, 30, 60} d` × 2 amplitudes, chosen per object by exact marginal likelihood on
  `flux / s_peak`. It yields per-band peaks and chromatic lags, phase-matched asinh colours at
  `Δt ∈ {−10, 0, 10, 20, 30, 45}`, colour slopes, i/z secondary-bump features, rise/decline/FWHM/Δm15, GP χ²_ν and
  posterior σ. The other blocks are per-band and joint r/i Bazin fits, spike/flare/AGN/out-of-window variability
  statistics (Stetson J/K, von Neumann η) and apparent-amplitude features.
* **`gpgrid-r2.0`** caches the same GP posterior resampled on a `[10, 65]` grid (65 phases from −34 to +94 d in 2-d
  steps), from which models crop the central `[10, 61]` window (−30 to +90 d, leaving a ±2-step / ±4-d shift margin);
  channels `μ_{g,r,i,z}`, `σ_{g,r,i,z}`, `log10 s_peak`, `oow_rms_fn`. `models/gp_resnet.py::make_21ch_gp_grid`
  expands it deterministically (no fitted statistics) to **21 channels**: 4 μ + 4 σ + 3 smoothed asinh colours +
  4 `dμ/dt` + 4 certainties `1/(1+2σ)` + 2 global channels.
* **`tpl-r3.0`** (`features/template_features.py`) is an empirical SNANA template bank. High-SNR sims of each class
  (SNIa, CC_II, CC_Ibc, PecIa) are turned into GP curves, then KMeans(5) per class gives **20 templates**. No real
  light curve is read when building the bank. Each object is fit with stretch ∈ [0.45, 1.65] × 13, `dt0 ∈ [−45, +25]` d,
  and a 10% systematic + 0.03 absolute error floor. This produces 16 features: best χ²_ν per class (fixed / free
  colour), CC − Ia Δχ², and the best-Ia stretch, offset and cosine similarity.

### 9.3 Strict CV, auditing & calibration (`training/strict_cv.py`)

* **Fold decoupling.** For each of the 5 Train folds `k`, every member is fit on `tr_k` only. Early stopping uses
  inner stratified 3-fold splits *inside* `tr_k`, followed by a refit. Meta-learners and calibrators are trained on
  inner-OOF predictions computed inside `tr_k`. Val/Test predictions are the mean of the 5 fold models.
* **`FitAudit`** logs the set of real SNIDs that touched every fit: training, context scaling, early stopping and
  calibration. `violations()` flags any intersection with `te_k ∪ Val ∪ Test`. All 4 rounds × 3 regimes report
  **0 violations**, and the round tests assert this.
* **`sd_scale`** (R3+) rescales each fold's logits to `σ = 3.5` with zero intercept, using the std of the inner-OOF
  logits. Rankings are preserved and families are put on a common scale before blending. ROC/PR-AUC are computed on
  these scores.
* **`reg_zplatt`** standardizes the logit with inner-OOF moments, then fits an unweighted, L2-regularized Platt
  (pulled toward `a = 3.5`, `b = logit(prior)`). It is used only for probability reporting (Brier, ECE, err@0.5).
  In the prediction parquets this is `p_ia_calibrated`; `p_ia` is the raw blend.
* **Sim-vs-Real shortcut removal.** A domain classifier (Track A Train vs SNANA sims) reached AUC ≈ 0.99 on the
  naïve sim-compatible view. `JOINT_DOMAIN_SHORTCUT_DROP` (R3, 42 columns) and **`JOINT_DOMAIN_SHORTCUT_DROP_R4`
  (79 columns)** remove legacy SNR/cadence counts, survey time-weight moments, raw apparent host magnitudes and
  surface brightnesses, and similar columns. They are dropped from every `sim_compatible` view: the sim prior,
  `joint5_*` and neural context. The real-only `prior_*` view keeps all regime-valid columns. The genuine AGN/M-Star
  variability features (`KEPT_VARIABILITY_R4`) are deliberately kept. After the R4 drop, the domain AUC fell to
  ≈ 0.98.
* **5-class joint subtype heads (`joint5_*`).** LightGBM/XGBoost/CatBoost/HistGB members are trained on real `tr_k`
  rows plus sims (`w_sim` chosen by inner-OOF AUC inside `tr_k`). Real labels follow `round2_views.real_5class`:
  SNIa(+pec) / CC_II / CC_Ibc / sim-PecIa / other non-Ia (AGN, SLSN, M-Star, TDE). `P(Ia)` is read from the
  subtype head.
* **De-correlated `PrunedKernel`** (R4, real-only `prior_*` family). `prior_logreg` uses all columns (C = 0.015).
  `prior_rbf_svm` uses an unsupervised PCA keeping 95% variance, never whitened. `prior_enet` uses greedy
  `|r| < 0.85` pruning in descending univariate-AUC order. Every statistic is fit on the `fit()` rows only.

### 9.4 The 3-architecture GP-Grid neural family (`models/gp_resnet.py`, `training/curriculum.py`)

| architecture | backbone on the 21-ch `[B, 21, 61]` grid | pooling → head |
|---|---|---|
| `GPResNet1D(use_21ch=True)` ("`GPResNet1D_21ch`", `resnet21`) | conv stem + 3 multi-scale residual blocks (parallel k=3 / k=7 convs, GroupNorm) | [mean ‖ max ‖ attention] → `Linear(192, 128)` → 4-class |
| `GPPatchTransformer` | strided conv stem (61 → 31 four-day patches, d = 64) + learned positions → 3-layer Pre-LN Transformer | [mean ‖ max ‖ attention] → `Linear(192, 128)` → 4-class |
| `GPBiGRUAttn` | `Conv1d(21→64) + GroupNorm` → 2-layer BiGRU(64) → LayerNorm | [mean ‖ max ‖ attention] (384-d) → `Linear(384, 128)` → 4-class |

* **Stage 2 (sim pretraining).** Each architecture is trained on the 8,944 SNANA sims (4 classes) with an **8-target
  auxiliary regression head**. The sim-truth targets are redshift, absolute peak magnitudes in g/r/i/z, `A_V`,
  SALT `x1` and `c` (`round3_views.AUX_NAMES`). This forces the embedding to encode physically meaningful
  stretch/colour/luminosity structure.
* **Stage 3 (real fine-tuning, per fold, 4 seeds).** Training runs 25 fixed epochs with cosine LR, SWA over the
  last 6 epochs, 25% sim replay, grid augmentation (band/pre-peak dropout, ±2-step shifts), batch 48 and 3× shift
  TTA. `phot_all` wraps the pure-LC Stage-2 checkpoint in **`ZeroInitResidualHost`**:
  `logits = base.forward_lc(x) + host_out(host_mlp(HOST_CLEAN ctx)) · is_real_mask`. `host_out` has zero-initialized
  weight and bias, so step 0 reproduces the LC model exactly. Simulated replay rows (`is_real_mask = 0`) contribute
  no gradient to the host branch, so host information is learned from real objects only. The host context scaler
  is fit inside `tr_k` and audited as `ctx_scaler_fit`. `des_matched` uses the 78-d `DESM_CTX_CLEAN` late-fusion
  context.

### 9.5 Ensembles, pre-registered selection & the benchmark slots

R4 has five `sd_scale` families (`fam_gp_resnet21`, `fam_gp_patch`, `fam_gp_bigru`, `fam_joint5`, `fam_prior_kernel`)
and six fixed-weight candidate ensembles per regime. For example, `blend_gp_neural_3arch` = 0.35/0.30/0.35 over the
three GP-neural families and nothing else. `blend_gp55_plus_joint5` = 0.20/0.15/0.20 GP + 0.45 `joint5`. Before
Test is touched, each round freezes `argmax S = (356·OOF_AUC + 76·Val_AUC)/432` (tie-break OOF PR-AUC) with a UTC
timestamp, then scores Test once.

| slot | source | selection status |
|---|---|---|
| **M8** | R3 `lc_only` `blend_gp_heavy_3fam` | pre-registered S-winner |
| **M9** | R3 `phot_all` `blend_balanced_3fam` | pre-registered S-winner |
| **M10** | R4 `phot_all` `blend_gp_neural_3arch` | highest R4 `phot_all` **Val** AUC; *not* the S-winner; promoted after R4 Test was seen |
| **M11** | R4 `des_matched` `blend_gp55_plus_joint5` | pre-registered S-winner |
| refs | R4 `GPPatchTransformer` ×3 regimes, R4 `lc_only`/`phot_all` S-winners, R4 `des_matched` 3-arch blend | `summary_all.csv` only |

`run_benchmarks.py` treats M8–M11 as prediction-only headline entries (`predictor = None`), so they are absent from
early-epoch re-featurization. `check_round_json` asserts that every registered AUC and calibrated Brier equals
`round_{3,4}.json` to < 6e-6. Paired bootstrap ΔROC-AUC vs DES `prob_snn_main` (Train OOF, Val, Test) is stored for
every headline and round model in `metrics.json → paired_delta_auc_vs_prob_snn_main`.

### 9.6 Round tests (`tests/test_round{1..4}_leakage_and_cv.py`)

* **Split contract.** Each round re-asserts the `splits.json` SHA-256 and the catalog assignments.
* **Regime guards.** `phot_all` rejects spec-z/SED/footprint/target columns but accepts host imaging. `lc_only`
  rejects every host column. `des_matched` adds only host-z/`mwebv`, and derived cosmology columns are rejected
  outside `des_matched`.
* **Leakage.** Strict-CV member isolation; `FitAudit` detects an injected leak; inner folds are stratified and
  disjoint; fold-paired stacking/calibration returns inner predictions within `tr_k`; `joint5` GBDT fold isolation
  with nested early stopping; the template bank contains zero real SNIDs.
* **Shortcut lists.** 42 ⊂ 79 composition; drops apply only in sim-compatible views; kept variability features and
  GP channel 8 survive; `HOST_CLEAN`/`DESM_CTX_CLEAN` are scale-invariant and regime-valid.
* **Calibration and kernels.** `sd_scale` preserves fold ranking with zero intercept; `reg_zplatt` is regularized
  and ranking-safe; `PrunedKernel` screens on fit rows only and its R4 `all` / `corr` / PCA-unwhitened modes are
  fold-isolated.
* **Neural.** Deterministic `make_21ch_gp_grid`; forward/aux shapes for all three architectures;
  `ZeroInitResidualHost` step-0 identity, live gradients and real-only updates; fold-isolated, audited
  `ctx_scaler_fit`; optimizer parameter groups keep their LRs.
* **Reports.** Each round report has 0 `FitAudit` violations and a selection frozen before Test.
