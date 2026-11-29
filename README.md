# decam-snia-classifier

Semi-supervised photometric **Type Ia supernova classification on real DECam / DES-SN5YR light curves**:
a faithful SuperNNova recreation (Baseline / MC-Dropout / Bayes-by-Backprop BiGRU) benchmarked against a
**30%-masked self-supervised Light-Curve Transformer** whose latent vector `z(X)` feeds **XGBoost**.

*Audrey Cole · Xander Hall · Daryna Yushchenko — Special Topics: AI in Particle Physics and Astrophysics.*

* Design & math: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · literature & data: [`docs/LITERATURE_AND_DATA_REVIEW.md`](docs/LITERATURE_AND_DATA_REVIEW.md)
* Results write-up (numbers, figures, paragraphs for the report): [`docs/PROJECT_REPORT_GUIDE.md`](docs/PROJECT_REPORT_GUIDE.md)
* Round 1–4 strict-CV iteration log (every member / ensemble, selection timestamps): [`docs/ITERATION_LOG.md`](docs/ITERATION_LOG.md)

---

## 1. Installation

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"          # torch, xgboost 3.x, scikit-learn, astropy, jupyter tooling
```

Everything auto-selects `cuda:0` when available and **falls back to CPU** otherwise
(override with `DECAM_SNIA_DEVICE=cpu`). Peak VRAM of every GPU job is < 1.5 GB (batch 128, bf16 autocast,
`torch.cuda.empty_cache()` between runs).

## 2. Data

```bash
.venv/bin/python scripts/download_des_data.py --include-sim-sample   # DES-SN5YR GitHub main + tag 1.3 (+ 2 Zenodo sim shards)
.venv/bin/python scripts/build_dataset.py --include-sim-sample --skip-download
```

This builds `data/processed/` (gitignored):

| file | content |
|---|---|
| `catalog.parquet` | 19,706 transients: labels, splits, folds, metadata, DES reference probabilities |
| `lightcurves.parquet`, `sequences_cache.pt` | 1,761,813 clean `griz` epochs (PHOTFLAG & 1016 == 0) |
| `sim_sample_*.parquet` | 8,944 DES SNANA simulated light curves (2,829 Ia + 6,115 Non-Ia) |
| `dataset_summary.json` | audited manifest (SHA-256s, SNTYPE reconciliation, split counts) |

Labels: `2` = spectroscopic Ia (354), `1` = photometric Ia via DES `PROB_SNN ≥ 0.5` (2,494), `0` = Non-Ia (16,858, including 154 spectroscopic Non-Ia: 129 strict + 25 uncertain `?`).
**Track A** (headline) uses primary spectroscopic truth (`354` Ia + `154` Non-Ia, excluding `60` ambiguous `SNIa?`/`SNI`): Train 248 Ia + 108 Non-Ia (356), Val 53 + 23 (76), Test 53 + 23 (76).
The headline regime is **`phot_only`**: no redshift, no `mwebv`, no field/footprint columns (enforced by
`validate_model_inputs`).

## 3. Reproduce everything (≈ 45 min on an RTX 3080)

```bash
.venv/bin/python scripts/train_supernnova.py        # M1–M3 (Track A BBB β=0.1 + β=1 ablation), Track B (β=1), sim→real
.venv/bin/python scripts/pretrain_transformer.py    # 60-epoch 30% masked SSL on Train only (~6 min)
.venv/bin/python scripts/train_transformer_xgb.py   # M4–M7, frozen control, paired ensemble, ladder, host-z, Track B
.venv/bin/python scripts/run_benchmarks.py          # tables, early-epoch, OOD, calibration, figures (~9 min)
.venv/bin/pytest -q                                 # unit + integration + notebook tests
```

**Rounds 1–4 (flagship models M8–M11).** These are strict fold-decoupled CV pipelines over three feature
regimes. Each round freezes its pre-registered selection and then scores the blind Test set exactly once.
Every round needs the sim sample and the host-photometry enrichment:

```bash
.venv/bin/python scripts/enrich_host_photometry.py  # adds sentinel-cleaned host-imaging columns (asserts splits.json SHA-256)
.venv/bin/python scripts/run_round1.py              # physics features, strict CV, sim→real curriculum
.venv/bin/python scripts/run_round2.py              # 5-class joint GBDTs, template bank, GP-ResNet1D
.venv/bin/python scripts/run_round3.py              # sd_scale calibration, 42-col shortcut drop, GPPatchTransformer
.venv/bin/python scripts/run_round4.py              # 79-col shortcut drop, 3-arch GP-grid family, ZeroInitResidualHost
.venv/bin/python scripts/register_round_models.py   # copy R3/R4 winners into the benchmark registry (M8–M11 + refs)
.venv/bin/python scripts/run_benchmarks.py
```

Each `run_roundN.py` writes `artifacts/iterations/round_N.json` and `artifacts/predictions/roundN_<regime>_<model>.parquet`.
The three regimes are enforced by `validate_feature_columns`:

| regime | inputs allowed | forbidden |
|---|---|---|
| `lc_only` (alias `phot_only`) | light curve only | every host column, `mwebv`, redshift, footprint, DES probabilities, SALT fits |
| `phot_all` | + photometric host imaging (colours, SN–host contrast, separations) | spec-z / photo-z, SED fits, `hostgal_color*`, `mwebv`, host IDs/astrometry |
| `des_matched` (alias `phot_plus_hostz`) | + `hostgal_specz(_err)`, `hostz_missing`, `mwebv` and derived `abs_mag_*` / `rest_*` / `mw_corr_*` | same as above otherwise; this matches the inputs DES `PROB_SNN` uses |

`pytest -q` currently gives **245 passed, 0 skipped** (~100 s). That covers data, models, evaluation, the two-tier
notebook structure, and the Round 1–4 leakage/CV suites (`tests/test_round{1..4}_leakage_and_cv.py`).

All scripts accept `--fast` for a minutes-long smoke run. Outputs go to `artifacts/` (gitignored):

```
artifacts/supernnova/{models,histories}/, sim_transfer.json
artifacts/transformer_ssl/pretrained_encoder.pt, history.json, recon_error.parquet
artifacts/transformer_xgb/models/, oof_latents.npz, latent_alignment.json, feature_ladder.json, latents_fulltrain.npz
artifacts/predictions/<model>.parquet + registry.json      # one row per light curve, every model
artifacts/benchmarks/summary.csv, summary_all.csv, early_epoch.csv, metrics.json, figures/*.png
```

## 4. Benchmark summary

Track A (spectroscopic truth, `phot_only`). Test n = 76 with [95% bootstrap CI]; OOF = 5-fold out-of-fold on Train (n = 356).

| # | Model | Test ROC-AUC | Test PR-AUC | Test Pur@90%Eff | Test F1(τ*) | Test Brier | Test ECE | OOF ROC-AUC | OOF PR-AUC |
|---|---|---|---|---|---|---|---|---|---|
| M1 | SuperNNova Baseline BiGRU | 0.920 [0.86, 0.97] | 0.965 | 0.860 | 0.903 | 0.125 | 0.147 | 0.851 | 0.898 |
| M2 | SuperNNova MC-Dropout BiGRU | 0.887 [0.77, 0.98] | 0.924 | 0.914 | 0.938 | 0.116 | 0.201 | 0.874 | 0.887 |
| M3 | SuperNNova BBB BiGRU (β=0.1) | 0.887 [0.78, 0.97] | 0.901 | 0.897 | 0.920 | 0.197 | 0.323 | 0.788 | 0.867 |
| M4 | Scratch Transformer + XGBoost | 0.950 [0.88, 1.00] | 0.970 | 0.960 | 0.842 | 0.076 | 0.104 | 0.896 | 0.944 |
| M5 | Pretrained Transformer + Linear | 0.980 [0.94, 1.00] | 0.991 | 0.980 | 0.942 | 0.052 | 0.050 | 0.954 | 0.976 |
| **M6** | **Pretrained Transformer + XGBoost** | **0.980 [0.95, 1.00]** | **0.991** | **0.980** | **0.952** | 0.065 | 0.079 | 0.956 | 0.977 |
| M7 | Tabular Summary + XGBoost | 0.963 [0.92, 0.99] | 0.984 | 0.942 | 0.911 | 0.077 | 0.108 | 0.963 | 0.981 |
| M8 | R3 GP+Sim5 Hybrid `blend_gp_heavy_3fam` (`lc_only`) ᵃ | 0.990 [0.97, 1.00] | 0.996 | 0.980 | 0.909 | 0.047 | 0.089 | 0.996 | 0.998 |
| M9 | R3 GP+Sim5 Hybrid `blend_balanced_3fam` (`phot_all`) ᵃ | 0.989 [0.97, 1.00] | 0.995 | 0.980 | 0.909 | 0.050 | 0.066 | 0.997 | 0.999 |
| M10 | R4 3-Arch GP-Neural `blend_gp_neural_3arch` (`phot_all`) ᵇ | 0.993 [0.98, 1.00] | 0.997 | 1.000 | 0.964 | 0.037 | 0.088 | 0.993 | 0.997 |
| M11 | R4 GP+Sim5 Hybrid `blend_gp55_plus_joint5` (`des_matched`) ᵃ | 0.993 [0.98, 1.00] | 0.997 | 1.000 | 0.951 | 0.039 | 0.082 | 0.997 | 0.999 |
| ref | DES `PROB_SNNTRAINV19_z` (sim-trained, **with host-z**) | 0.984 (75/76) | 0.991 | 1.000 | 0.949 (τ=0.5) | 0.062 | 0.073 | — | — |

ᵃ Pre-registered winner of `argmax S = (356·OOF_AUC + 76·Val_AUC)/432`, frozen before that round's single Test evaluation.
ᵇ **Not** an S-winner. This is the R4 `phot_all` ensemble with the highest Val AUC (0.9967); the R4 `phot_all` S-winner,
`blend_gp50_3fam`, scored 0.9861 on Test. M10 was promoted to a headline slot *after* R4 Test was revealed, so its
Test value is optimistic. Using the R3 (not R4) winners for M8/M9 was also decided after both Test sets were seen.
The R4 S-winners (`lc_only` 0.9893, `phot_all` 0.9861) are in `summary_all.csv`.
M8–M11 Brier/ECE here use the raw blend probability with τ* tuned on Val. The round's per-fold `reg_zplatt`
calibrated Brier (`test_brier_roundcal`: 0.052 / 0.055 / 0.039 / 0.041) matches `round_{3,4}.json`.

**Paired bootstrap ΔROC-AUC vs DES `prob_snn_main`** (same objects, 2,000 stratified resamples; `metrics.json →
paired_delta_auc_vs_prob_snn_main`):

| model | Test Δ (n=75) [95% CI] | Train-OOF Δ (n=355) [95% CI] |
|---|---|---|
| M6 Pretrained TF + XGB | −0.004 [−0.039, +0.029] | −0.036 [−0.060, −0.014] |
| M8 | +0.007 [−0.013, +0.032] | +0.005 [+0.000, +0.011] |
| M9 | +0.006 [−0.016, +0.032] | +0.005 [+0.001, +0.011] |
| M10 | +0.010 [−0.003, +0.031] | +0.002 [−0.003, +0.008] |
| M11 | +0.009 [−0.002, +0.024] | +0.006 [+0.000, +0.012] |

**Single GP-grid neural model, `GPPatchTransformer` (R4 family member; not selected, reference only).**
OOF / Val / Test ROC-AUC = 0.9901 / 0.9918 / **0.9918** (`lc_only`), 0.9908 / 0.9959 / **0.9951** (`phot_all`),
0.9940 / 0.9951 / **0.9975** (`des_matched`). These are the highest single-model Test AUCs in the project. They
were *observed* on Test, not selected on Test.

Takeaways: 30% masked SSL on real light curves is the main gain within M1–M7 (OOF ROC-AUC 0.896 → 0.956 vs.
scratch; SuperNNova 0.851). XGBoost ≈ linear head. The deep hybrid ties a strong 28-feature tabular XGBoost within the
small-N uncertainties. Rounds 1–4 lift Train-OOF ROC-AUC from ≤ 0.963 to 0.993–0.997 and Test from ≤ 0.980 to
0.989–0.993. The ingredients are a 2-D GP grid, sim-pretrained neural nets, sim-informed 5-class GBDTs and strict
fold-decoupled calibration. All M8–M11 point estimates beat DES `PROB_SNN` on Test, but every Test ΔAUC CI includes 0
(n = 75), so the defensible claim is *parity-or-better*. On Train OOF (n = 355) the M8, M9 and M11 gains are
significant (CI lower bound ≥ 0). Full analysis (early-epoch, Track B, OOD, host-z, sim→real, caveats): `docs/PROJECT_REPORT_GUIDE.md`.

**Sim-only benchmark (Zenodo 3265189, 1,983,213 simulated DES light curves, strict 5-fold).** All model families
were retrained on the SuperNNova DES simulations alone and scored on the real spectroscopic sample (no real light
curve used for fitting, scaling, early stopping or calibration). The cadence-invariant GP-grid networks transfer best:
`GPResNet1D_21ch` reaches real All-Spec ROC-AUC 0.985 (N = 508; Ia vs CC 0.981, N = 436), vs. DES `PROB_SNN`
0.990. The step-sequence SuperNNova recreations (0.78–0.83) and the SSL-pretrained Transformers (0.63–0.69) keep
≥ 0.97 sim OOF AUC but collapse on real data because of a sim-vs-real cadence shift. Details, caveats and
reproduction: `docs/ZENODO_3265189_BENCHMARK.md`; figures `figures/presentation/12–14_*`.

## 5. Notebooks to be done:

The curriculum has **two tiers**, generated from one spec (`scripts/curriculum/nb0*.py`) so they stay aligned 1-to-1
(same sections, exercise numbers, function/class signatures and autograder cells):

| tier | location | state |
|---|---|---|
| **Parts to complete** | `notebooks/0X_*.ipynb` | mostly empty and **unexecuted**. Every exercise has guidance (why it matters, LaTeX equations, tensor/DataFrame shapes, pitfalls), a scaffold with `# === YOUR CODE HERE ===` / `raise NotImplementedError`, a collapsible hint, and an `assert` self-check that prints `✓ Exercise X.Y passed!` |

| # | exercises (4 per notebook) |
|---|---|
| 01 data exploration | 1.1 SNANA `PTROBS` slicing, `-777` sentinels, band normalisation, `PHOTFLAG & 1016` · 1.2 negative flux: `cosmo_quantile` + Luptitudes · 1.3 the `0/1/2` taxonomy (154 spec non-Ia, 60 ambiguous) · 1.4 leak-free stratified 70/15/15 split + `griz` plots (incl. sim vs real) |
| 02 SuperNNova | 2.1 nightly pivoting → 13-D steps · 2.2 `SuperNNovaBaselineRNN` + training loop · 2.3 `LockedDropout` + MC-Dropout entropy / BALD MI · 2.4 `BayesLinear`, scale-mixture prior, tempered ELBO, calibration vs DES `PROB_SNN` |
| 03 masked Transformer | 3.1 continuous-time Fourier encoding + band embeddings · 3.2 leakage-free 30% masking (masked peak ×100 ⇒ bit-identical visible inputs) · 3.3 Pre-LN encoder + uncertainty-weighted Huber · 3.4 `pretrain_one_epoch`, 2-epoch smoke run, reconstructions, PCA/t-SNE |
| 04 XGBoost + benchmarks | 4.1 `AttentionPooling` + 64-D `z(X)` + `g_obs` · 4.2 5-fold OOF latent assembly + XGBoost (in-sample vs OOF) · 4.3 purity@efficiency, ECE, Brier, bootstrap CIs · 4.4 TreeSHAP + 7-model/DES benchmark, then a provided M1–M11 comparison (Round 3/4 GP-grid models, paired ΔAUC vs DES) and reflection on the 4 instructor questions |

**Checkpoint bridges.** Students implement each model themselves and run a short smoke training. A
`LOAD_PRETRAINED_CHECKPOINT = True` cell then loads the Stage-4 weights from `artifacts/` **into the student's own
classes** (module names match), so the downstream evaluation reproduces the reported numbers on a CPU laptop.
Students should attempt each exercise before opening `notebooks/solutions/`.

```bash
.venv/bin/jupyter lab notebooks/                                   # work through the assignments
.venv/bin/python scripts/build_curriculum_notebooks.py             # regenerate both tiers from scripts/curriculum/
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1200 notebooks/solutions/*.ipynb
.venv/bin/pytest -q tests/test_notebooks_structure.py              # structure checks for both tiers
```

## 6. Package layout

```
src/decam_snia/
  config.py                 dataclass configs, YAML I/O, device/AMP helpers
  data/                     download, SNANA parser, catalog/labels, splits, CSR cache, store.py, tracks.py
  features/                 normalization (+ unmasked-only tokenization), supernnova_features, tabular_features, augmentation,
                            physics_features (physics-r2.0 + gpgrid-r2.0), template_features (tpl-r3.0), round{1..4}_views
  models/                   supernnova_rnn, supernnova_bbb, transformer, xgboost_hybrid, gp_resnet (GP-grid ResNet/Patch-TF/BiGRU)
  training/                 train_rnn, pretrain_transformer, finetune_transformer, train_xgboost,
                            strict_cv (FitAudit, GBDT/PrunedKernel members, sd_scale/reg_zplatt), curriculum (sim→real stages)
  evaluation/               metrics, uncertainty, early_epoch, benchmarks
  plotting.py, io_utils.py
```
