# Zenodo 3265189 DES Simulations: 5-Fold Sim-Only Training → Real DES Spectroscopic Evaluation

All models below are trained **only** on the Zenodo 3265189 SuperNNova DES simulations (DOI 10.5281/zenodo.3265189; 1,983,213 valid simulated light curves after cleaning: 912,691 SN Ia, 751,702 CC II, 318,820 CC Ibc) with a strict stratified 5-fold protocol, and then evaluated on the **real** DES-SN5YR spectroscopic sample (Track A, N = 508; Ia vs. CC SN-only N = 436; Locked Test n = 76). No real DES light curve enters any fit, scaler, early stop or calibration.

## Protocol

* Folds: StratifiedKFold(5, shuffle=True, random_state=42) on SNTYPE over all valid sims; fold sizes [396643, 396643, 396643, 396642, 396642].
* Fold *k*: fit rows `cv_fold != k & ~es_holdout`, early-stopping + Platt rows `cv_fold != k & es_holdout (5%)`, OOF rows `cv_fold == k`.
* LogDtScaler, `g_obs` scaler, aux-target moments and the masked-SSL encoder are all fit per fold on fit rows only (5 separate SSL pretrainings).
* Real DES predictions = mean of the 5 fold models' calibrated logits. Blends = weighted logit mean of calibrated members, re-calibrated on each fold's ES rows.
* `SNTYPE` mapping: 101 → Ia; 120/121/122/123 → CC II; 132/133 → CC Ibc. Globally unique `uid = kind·1e8 + shard·1e6 + row` (SNIDs collide across Ia / NONIa shards).

## Headline findings

* Best sim-only `phot_only` model on real DES: **GPResNet21_sim GPResNet1D_21ch** — All-Spec ROC-AUC 0.9852 (N = 508; 95% CI 0.975–0.993), Ia vs CC 0.9805 (N = 436), Locked Test 0.9746 (n = 76) vs. DES `PROB_SNN` 0.9900 / 0.9893 / 0.9837 (DES is itself trained on simulations *with* host redshift).
* Best Ia-vs-CC transfer: GPResNet21_sim (0.9805); highest sim OOF ROC-AUC: M11_sim (0.99886).
* Sim OOF AUC is not a proxy for real-data performance: every model scores ≥ 0.969 on the 1.98M-row OOF set, but real All-Spec AUC ranges 0.633–0.985.
* The step-sequence SuperNNova recreations transfer worst (real All-Spec M1_sim 0.804, M2_sim 0.785, M3_sim 0.827), consistent with the sim-vs-real cadence shift below; the GP-grid models, which resample onto a fixed phase grid, keep most of their sim performance.
* Follow-up root-cause audit (`docs/DES_GAP_INVESTIGATION.md`): Zenodo 3265189 sims cover only rest-frame `[−18, +70] d` single-season, whereas DES crops real light curves to `[−30, +100] d` before `PROB_SNN`. Cropping real DES inputs to the sim support at inference time—using the exact saved 5-fold checkpoints with zero retraining—lifts `M6_sim` `0.6330 → 0.9748`, `M5_sim` `0.6887 → 0.9780`, `GPPatch_sim` `0.9750 → 0.9866`, `GPBiGRU_sim` `0.9827 → 0.9892`, and `M10_sim` `0.9828 → 0.9893` (Test `0.9869` vs. DES `PROB_SNN` `0.9837`; paired 95% CI vs. `PROB_SNN` spans 0).

## Training budget, design notes and deviations

* Per-fold epochs over the ~1.58M fit rows (chosen from a 200-step timing calibration, `artifacts/zenodo_3265189/logs/timing.json`): SuperNNova Baseline / MC-Dropout / +host-z 2 epochs (bs 4096); BBB 2 epochs (bs 2048, β = 0.1 tempered ELBO; its Python time-step Bayesian GRU is ~4–10× slower than cuDNN; OOF / real-DES predictions use T = 10 / T = 50 MC weight samples); masked SSL 2 epochs per fold (5 separate encoders); SSL-pretrained and scratch fine-tunes 1 supervised epoch each (equal supervised budget for M4 vs. M5/M6); GP-grid networks 2 epochs; GBDTs early-stopped on the ES rows.
* Every PyTorch process was hard-capped with `torch.cuda.set_per_process_memory_fraction` (≤ 2.0 GB; observed peaks in the per-model `peak_vram_reserved_mb`).
* Caches: `gp_grid.npy` keeps the project's 65-phase grid (−34…+94 d) so the ±4 d phase jitter / 3-crop TTA of Rounds 2–4 work unchanged (models see the central 61 phases −30…+90 d); the Transformer token cache stores scale-free `(flux/s0, fluxerr/s0, clean, detect)` + float32 Δt, and the exact `tokenize()` features / `g_obs` are rebuilt on the GPU from the *unmasked* tokens only (verified to 1e-5 vs. the CPU implementation, `tests/test_zenodo_3265189.py`).
* M4/M6 stage 2: 5-fold XGBoost on OOF latents `[z | g_obs]`; real DES is scored *paired* (XGB_k on the latent of fine-tuned model k, logit-averaged over k), exactly as the OOF rows are scored. Every fold has its own SSL encoder, so fold latents are not guaranteed to be aligned; the original project's fold-mean-latent scoring is kept only as the `lo_real_foldmean_raw` diagnostic (it changes real All-Spec AUC by < 0.03 for both M4 and M6). M5 is the linear head of the same SSL-pretrained fine-tunes.
* M8_sim = 0.5·M10_sim + 0.5·GP-GBDT; M11_sim = 0.5·GPPatch(+host-z) + 0.5·GP-GBDT(+host-z); GP-GBDT = logit mean of 3-class XGBoost (GPU) and LightGBM on 28 tabular + 73 vectorized GP-grid summary features (no Bazin least-squares fits). The 28 tabular columns include cadence-dependent counts (`log1p_nobs`, band fractions, baseline length), which is why the tabular/GBDT families degrade more on real data than the pure GP-grid networks.
* Caveat (host-z models): in Zenodo 3265189 `HOSTGAL_SPECZ` is missing for 45% of SN Ia but only 28% of CC sims, whereas 502/508 real spectroscopic objects have a host spec-z; the 50% train-time redshift dropout reduces but cannot remove this simulation-specific missingness shortcut.
* Cadence shift (explains the weak sim→real transfer of the step-sequence SuperNNova RNNs): real DES-SN5YR light curves have median 100 clean epochs vs. 60 in the sims, median 29 vs. 21 nightly steps, 5th-percentile step Δt 0.87 d vs. 0.17 d and 3.13 vs. 2.75 bands per visit. Real DES-SN5YR forced-photometry light curves span median 180.7 d (q90 = 358.0 d) with max single-step Δt q90 = 201.1 d (inter-season gaps), whereas Zenodo 3265189 single-season sims span median 107.9 d (q90 = 146.8 d) with max single-step Δt q99 = 25.0 d; windowing real DES light curves to `t_anchor + [-30, +100] d` before `snn_steps` lifts `M1_sim` from 0.8044 to 0.9006 All-Spec ROC-AUC (0.7340 → 0.8666 Ia vs. CC), confirming the multi-season tail effect while showing that `GPResNet21_sim` (0.9852 All-Spec, 0.9805 Ia vs. CC) still beats windowed `M1_sim` by +0.085 ROC-AUC without needing a manual seasonal window cut. Models that read the raw visit sequence learn the simulated cadence; GP-grid models resample every light curve onto a fixed phase grid and are largely cadence-invariant. The same shift reaches the Transformer token window: 84% of real light curves fill all 80 tokens vs. 15% of sims (median token span 133 d vs. 101 d). The SSL-pretrained fine-tunes (M5/M6) are consistently weak on real data in every fold (`real_per_fold_auc_all_spec`), i.e. masked-reconstruction pretraining on these simulations encodes the simulated token density/cadence even more strongly than scratch training (M4).
* AGN / SLSN / M-Star / TDE are absent from the simulations, so All-Spec metrics include classes the sim-only models have never seen; the Ia-vs-CC (N = 436) column isolates transfer on simulated classes.

## Results (ROC-AUC; τ = 0.5 error counts on real DES)

| Model | Key | Sim OOF AUC (N≈1.98M) | Real All-Spec AUC (N=508) [95% CI] | Real Ia vs CC AUC (N=436) | Real Test AUC (n=76) | Real Test SN-only AUC | Real Brier (508) |
|---|---|---|---|---|---|---|---|
| M1_sim SuperNNova Baseline BiGRU | `z32_snn_baseline_phot` | 0.98049 | 0.8044 [0.759, 0.851] | 0.7340 | 0.8441 | 0.7712 | 0.3313 |
| M2_sim SuperNNova MC-Dropout BiGRU | `z32_snn_mcdropout_phot` | 0.96885 | 0.7849 [0.739, 0.833] | 0.7150 | 0.8187 | 0.7406 | 0.3772 |
| M3_sim SuperNNova BBB BiGRU | `z32_snn_bbb_phot` | 0.97042 | 0.8271 [0.785, 0.870] | 0.7551 | 0.8769 | 0.7547 | 0.3810 |
| M1_sim_hostz SuperNNova Baseline BiGRU + host-z | `z32_snn_baseline_hostz` | 0.99122 | 0.7662 [0.714, 0.813] | 0.8612 | 0.7884 | 0.8491 | 0.4947 |
| M4_sim Scratch Transformer + XGBoost | `z32_tfx_scratch_xgb` | 0.99250 | 0.8626 [0.822, 0.900] | 0.8337 | 0.8605 | 0.7759 | 0.2861 |
| M5_sim SSL Transformer + Linear | `z32_tfx_pretrained_linear` | 0.99651 | 0.6887 [0.640, 0.737] | 0.6595 | 0.6850 | 0.6958 | 0.5089 |
| M6_sim SSL Transformer + XGBoost | `z32_tfx_pretrained_xgb` | 0.99686 | 0.6330 [0.586, 0.680] | 0.5993 | 0.6333 | 0.6344 | 0.4848 |
| M7_sim Tabular Summary + XGBoost | `z32_tab_xgb` | 0.98084 | 0.8944 [0.858, 0.926] | 0.8462 | 0.8884 | 0.7547 | 0.2930 |
| GPResNet21_sim GPResNet1D_21ch | `z32_gp_resnet21_phot` | 0.99573 | 0.9852 [0.975, 0.993] | 0.9805 | 0.9746 | 0.9410 | 0.0560 |
| GPPatch_sim GPPatchTransformer | `z32_gp_patch_tfm_phot` | 0.99529 | 0.9750 [0.959, 0.986] | 0.9667 | 0.9639 | 0.9151 | 0.0907 |
| GPBiGRU_sim GPBiGRUAttn | `z32_gp_bigru_phot` | 0.99622 | 0.9827 [0.972, 0.991] | 0.9762 | 0.9639 | 0.9127 | 0.0660 |
| GPGBDT_sim GP+Tabular XGB/LGBM (3-class) | `z32_gp_gbdt_phot` | 0.99621 | 0.9453 [0.920, 0.966] | 0.9171 | 0.8975 | 0.7335 | 0.1183 |
| GPPatch_sim_hostz GPPatchTransformer + host-z | `z32_gp_patch_tfm_hostz` | 0.99664 | 0.9708 [0.957, 0.983] | 0.9710 | 0.9680 | 0.9292 | 0.1074 |
| GPGBDT_sim_hostz GP+Tabular GBDT + host-z | `z32_gp_gbdt_hostz` | 0.99883 | 0.9484 [0.928, 0.966] | 0.9415 | 0.9229 | 0.8231 | 0.1926 |
| M10_sim 3-Arch GP-Neural blend | `z32_blend_gp_neural_3arch_phot` | 0.99618 | 0.9828 [0.972, 0.991] | 0.9772 | 0.9680 | 0.9245 | 0.0673 |
| M8_sim GP-Neural + GBDT hybrid | `z32_blend_gp_hybrid_phot` | 0.99690 | 0.9738 [0.958, 0.986] | 0.9613 | 0.9385 | 0.8373 | 0.0786 |
| M11_sim GPPatch + GBDT hybrid (host-z) | `z32_blend_gp_hybrid_hostz` | 0.99886 | 0.9700 [0.955, 0.982] | 0.9673 | 0.9541 | 0.8939 | 0.1338 |
| DES `PROB_SNNTRAINV19_z` (finite rows) | `prob_snn_main` | – | 0.9900 (n=506) | 0.9893 | 0.9837 (n=75) | 0.9820 | 0.0324 |
| M8 lc_only (real-adapted) | `r3_blend_gp_heavy_3fam_lc_only` | – | 0.9948 | 0.9926 | 0.9902 | 0.9811 | 0.0266 |
| M10* GP-Neural phot_all (real-adapted) | `r4_blend_gp_neural_3arch_phot_all` | – | 0.9934 | 0.9916 | 0.9926 | 0.9882 | 0.0296 |
| M11 des_matched (real-adapted) | `r4_blend_gp55_plus_joint5_des_matched` | – | 0.9964 | 0.9960 | 0.9926 | 0.9906 | 0.0230 |
| GPPatchTransformer lc_only (real-adapted) | `r4_gp_patch_tfm_lc_only` | – | 0.9913 | 0.9880 | 0.9918 | 0.9764 | 0.0389 |

Real-adapted references are trained on real DES Track A (their All-Spec values mix Train OOF with Val/Test fold-mean predictions) and are shown for context only.

## Real DES error counts by spectroscopic subtype (τ = 0.5, N = 508)

| Model | SNIa (n=353) | SNIa-pec (n=1) | CC_II (n=66) | CC_Ibc (n=16) | AGN (n=50) | SLSN (n=19) | M-Star (n=2) | TDE (n=1) |
|---|---|---|---|---|---|---|---|---|
| M1_sim | 168 FN | 1 FN | 15 FP | 6 FP | 4 FP | 2 FP | 0 FP | 0 FP |
| M2_sim | 202 FN | 1 FN | 13 FP | 5 FP | 3 FP | 2 FP | 0 FP | 0 FP |
| M3_sim | 212 FN | 1 FN | 10 FP | 4 FP | 0 FP | 1 FP | 0 FP | 0 FP |
| M1_sim_hostz | 248 FN | 1 FN | 1 FP | 1 FP | 10 FP | 8 FP | 0 FP | 0 FP |
| M4_sim | 143 FN | 1 FN | 7 FP | 5 FP | 2 FP | 5 FP | 0 FP | 0 FP |
| M5_sim | 256 FN | 1 FN | 4 FP | 2 FP | 2 FP | 1 FP | 0 FP | 0 FP |
| M6_sim | 241 FN | 1 FN | 6 FP | 2 FP | 5 FP | 1 FP | 0 FP | 0 FP |
| M7_sim | 155 FN | 1 FN | 6 FP | 5 FP | 0 FP | 1 FP | 0 FP | 0 FP |
| GPResNet21_sim | 28 FN | 1 FN | 4 FP | 0 FP | 1 FP | 1 FP | 0 FP | 0 FP |
| GPPatch_sim | 51 FN | 1 FN | 4 FP | 1 FP | 0 FP | 1 FP | 0 FP | 0 FP |
| GPBiGRU_sim | 33 FN | 1 FN | 3 FP | 2 FP | 1 FP | 1 FP | 0 FP | 0 FP |
| GPGBDT_sim | 49 FN | 1 FN | 6 FP | 7 FP | 3 FP | 3 FP | 0 FP | 0 FP |
| GPPatch_sim_hostz | 57 FN | 1 FN | 4 FP | 1 FP | 1 FP | 3 FP | 0 FP | 0 FP |
| GPGBDT_sim_hostz | 104 FN | 1 FN | 3 FP | 2 FP | 2 FP | 2 FP | 0 FP | 0 FP |
| M10_sim | 34 FN | 1 FN | 4 FP | 1 FP | 0 FP | 1 FP | 0 FP | 0 FP |
| M8_sim | 39 FN | 1 FN | 5 FP | 4 FP | 2 FP | 1 FP | 0 FP | 0 FP |
| M11_sim | 70 FN | 1 FN | 4 FP | 0 FP | 1 FP | 3 FP | 0 FP | 0 FP |
| DES PROB_SNN | 15 FN | 1 FN | 0 FP | 2 FP | 1 FP | 0 FP | 0 FP | 0 FP |
| M8 (real-adapted) | 13 FN | 1 FN | 1 FP | 3 FP | 0 FP | 0 FP | 0 FP | 0 FP |
| M10 (real-adapted) | 13 FN | 1 FN | 1 FP | 2 FP | 2 FP | 0 FP | 1 FP | 0 FP |
| M11 (real-adapted) | 14 FN | 1 FN | 2 FP | 1 FP | 2 FP | 0 FP | 0 FP | 0 FP |
| GPPatch (real-adapted) | 26 FN | 1 FN | 1 FP | 2 FP | 0 FP | 0 FP | 0 FP | 0 FP |

AGN, SLSN, M-Star and TDE are **not simulated** in Zenodo 3265189 (only Ia / II / Ibc), so the sim-only models have never seen these contaminant classes; their FP counts quantify the unmodeled-class gap, while the Ia-vs-CC columns measure transfer on the classes that are simulated.

## Ambiguous `SNIa?` objects (59, not in Track A)

| Model | mean P(Ia) | fraction P(Ia) ≥ 0.5 |
|---|---|---|
| M1_sim | 0.576 | 0.559 |
| M2_sim | 0.473 | 0.475 |
| M3_sim | 0.442 | 0.424 |
| M1_sim_hostz | 0.317 | 0.322 |
| M4_sim | 0.672 | 0.661 |
| M5_sim | 0.237 | 0.237 |
| M6_sim | 0.279 | 0.271 |
| M7_sim | 0.609 | 0.627 |
| GPResNet21_sim | 0.874 | 0.864 |
| GPPatch_sim | 0.849 | 0.864 |
| GPBiGRU_sim | 0.869 | 0.864 |
| GPGBDT_sim | 0.935 | 0.932 |
| GPPatch_sim_hostz | 0.835 | 0.814 |
| GPGBDT_sim_hostz | 0.845 | 0.847 |
| M10_sim | 0.865 | 0.864 |
| M8_sim | 0.900 | 0.881 |
| M11_sim | 0.869 | 0.898 |

## Files

* `docs/zenodo_3265189_summary.json` – every metric above (+ per-fold AUCs, bootstrap CIs, OOF subtype errors, train time, peak VRAM, and 500-point log-spaced-FPR 5-fold OOF ROC curves).
* `docs/zenodo_3265189_real_des_spec_preds.parquet` – 508-row real DES predictions of every Zenodo model, DES `PROB_SNN` and the real-adapted references (figures 12–14 render from this file on a fresh clone).
* Gitignored: `data/raw/zenodo_3265189/` (FITS + manifest), `data/processed/zenodo_3265189/` (memmaps), `artifacts/zenodo_3265189/` (checkpoints, per-fold predictions, OOF table, logs).

Compute: 3.38 h elapsed from cache build to the last fold prediction (2–6 GPU/CPU processes in parallel; summed per-run time 12.0 h, inflated by GPU time-sharing), plus 11.7 min download (704 s) and 10.9 min memmap build (652 s, 18 workers).

Reproduce:

```bash
.venv/bin/python scripts/download_zenodo_3265189.py
OMP_NUM_THREADS=1 .venv/bin/python scripts/build_zenodo_3265189.py --workers 18
.venv/bin/python scripts/train_zenodo_3265189.py --groups snn tf gp gbdt
.venv/bin/python scripts/train_zenodo_3265189.py --aggregate
.venv/bin/python scripts/build_presentation_plots.py --only 12 13 14
```
