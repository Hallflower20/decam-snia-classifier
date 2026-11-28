# decam-snia-classifier

Semi-supervised photometric **Type Ia supernova classification on real DECam / DES-SN5YR light curves**:
a faithful SuperNNova recreation (Baseline / MC-Dropout / Bayes-by-Backprop BiGRU) benchmarked against a
**30%-masked self-supervised Light-Curve Transformer** whose latent vector `z(X)` feeds **XGBoost**.

*Audrey Cole · Xander Hall · Daryna Yushchenko — Special Topics: AI in Particle Physics and Astrophysics.*

* Design & math: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · literature & data: [`docs/LITERATURE_AND_DATA_REVIEW.md`](docs/LITERATURE_AND_DATA_REVIEW.md)
* Results write-up (numbers, figures, paragraphs for the report): [`docs/PROJECT_REPORT_GUIDE.md`](docs/PROJECT_REPORT_GUIDE.md)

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
.venv/bin/python scripts/run_benchmarks.py          # tables, early-epoch, OOD, calibration, figures
.venv/bin/pytest -q                                 # unit + integration + notebook tests
```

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
| ref | DES `PROB_SNNTRAINV19_z` (sim-trained, **with host-z**) | 0.984 (75/76) | 0.991 | 1.000 | 0.949 (τ=0.5) | 0.062 | 0.073 | — | — |

Takeaways: 30% masked SSL on real light curves is the main gain (OOF ROC-AUC 0.896 → 0.956 vs. scratch; SuperNNova
0.851). XGBoost ≈ linear head. The deep hybrid ties a strong 28-feature tabular XGBoost within the small-N
uncertainties. Full analysis (early-epoch, Track B, OOD, host-z, sim→real, caveats): `docs/PROJECT_REPORT_GUIDE.md`.

## 5. Notebooks: student assignments + executed answer key (start here!)

The curriculum has **two tiers**, generated from one spec (`scripts/curriculum/nb0*.py`) so they stay aligned 1-to-1
(same sections, exercise numbers, function/class signatures and autograder cells):

| tier | location | state |
|---|---|---|
| **Student assignments** | `notebooks/0X_*.ipynb` | mostly empty and **unexecuted**. Every exercise has guidance (why it matters, LaTeX equations, tensor/DataFrame shapes, pitfalls), a scaffold with `# === YOUR CODE HERE ===` / `raise NotImplementedError`, a collapsible hint, and an `assert` self-check that prints `✓ Exercise X.Y passed!` |
| **Answer key** | `notebooks/solutions/0X_*_solution.ipynb` | fully solved and **executed end-to-end** (inline plots, every self-check passed). Core ML is written out in PyTorch / NumPy / XGBoost in the cells; nothing is hidden behind `decam_snia.models` imports |

| # | exercises (4 per notebook) |
|---|---|
| 01 data exploration | 1.1 SNANA `PTROBS` slicing, `-777` sentinels, band normalisation, `PHOTFLAG & 1016` · 1.2 negative flux: `cosmo_quantile` + Luptitudes · 1.3 the `0/1/2` taxonomy (154 spec non-Ia, 60 ambiguous) · 1.4 leak-free stratified 70/15/15 split + `griz` plots (incl. sim vs real) |
| 02 SuperNNova | 2.1 nightly pivoting → 13-D steps · 2.2 `SuperNNovaBaselineRNN` + training loop · 2.3 `LockedDropout` + MC-Dropout entropy / BALD MI · 2.4 `BayesLinear`, scale-mixture prior, tempered ELBO, calibration vs DES `PROB_SNN` |
| 03 masked Transformer | 3.1 continuous-time Fourier encoding + band embeddings · 3.2 leakage-free 30% masking (masked peak ×100 ⇒ bit-identical visible inputs) · 3.3 Pre-LN encoder + uncertainty-weighted Huber · 3.4 `pretrain_one_epoch`, 2-epoch smoke run, reconstructions, PCA/t-SNE |
| 04 XGBoost + benchmarks | 4.1 `AttentionPooling` + 64-D `z(X)` + `g_obs` · 4.2 5-fold OOF latent assembly + XGBoost (in-sample vs OOF) · 4.3 purity@efficiency, ECE, Brier, bootstrap CIs · 4.4 TreeSHAP + 7-model/DES benchmark, reflection on the 4 instructor questions |

**Checkpoint bridges.** Students implement each model themselves and run a short smoke training. A
`LOAD_PRETRAINED_CHECKPOINT = True` cell then loads the Stage-4 weights from `artifacts/` **into the student's own
classes** (module names match), so the downstream evaluation reproduces the reported numbers on a CPU laptop.
Students should attempt each exercise before opening `notebooks/solutions/`.

```bash
.venv/bin/jupyter lab notebooks/                                   # work through the assignments
.venv/bin/python scripts/build_curriculum_notebooks.py             # regenerate both tiers from scripts/curriculum/
.venv/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=1200 notebooks/solutions/*.ipynb  # re-execute the answer key (~2.5 min on GPU)
.venv/bin/pytest -q tests/test_notebooks_structure.py              # structure checks for both tiers
```

## 6. Package layout

```
src/decam_snia/
  config.py                 dataclass configs, YAML I/O, device/AMP helpers
  data/                     download, SNANA parser, catalog/labels, splits, CSR cache, store.py, tracks.py
  features/                 normalization (+ unmasked-only tokenization), supernnova_features, tabular_features, augmentation
  models/                   supernnova_rnn, supernnova_bbb, transformer, xgboost_hybrid
  training/                 train_rnn, pretrain_transformer, finetune_transformer, train_xgboost
  evaluation/               metrics, uncertainty, early_epoch, benchmarks
  plotting.py, io_utils.py
```
