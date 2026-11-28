# Project Report Guide — Results, Figures & Ready-to-Adapt Paragraphs

**Project:** Semi-Supervised Photometric Type Ia Supernova Classification on DECam / DES-SN5YR
**Authors:** Audrey Cole, Xander Hall, Daryna Yushchenko
**Source of every number:** `artifacts/benchmarks/{summary.csv, summary_all.csv, early_epoch.csv, metrics.json}`
(regenerate with the four commands in the README; seed 42 everywhere). Figures live in
`artifacts/benchmarks/figures/`. The executed answer key `notebooks/solutions/04_transformer_xgboost_and_benchmarks_solution.ipynb`
recomputes the headline table from scratch (see §0 below).

> **How to read the uncertainties.** The locked spectroscopic Test set has only **76 objects (53 Ia / 23 Non-Ia)**.
> Every Test number has a 1,000-resample stratified bootstrap 95% CI, and the CIs of the top models overlap heavily.
> The **5-fold out-of-fold (OOF) Train metrics (n = 356)** are the lower-variance comparison and should be quoted
> next to every Test number. τ* (the F1-optimal threshold) and all calibrators are fit on Val (n = 76) only.

> **Notebooks: assignments vs answer key.** `notebooks/0X_*.ipynb` are *student assignments* (unexecuted scaffolds,
> 16 exercises with `assert` self-checks). `notebooks/solutions/0X_*_solution.ipynb` are the *executed answer key*.
> Cite figures and numbers from the answer key, never from a student copy.

## 0. Where each report number is reproduced in the answer key

| report item | answer-key cell (exercise) | value reproduced |
|---|---|---|
| Label counts 354 / 154 / 60, Track A 356 / 76 / 76 | NB01 Ex 1.3, 1.4 | exact match with `catalog.parquet` |
| ~29% negative clean epochs | NB01 Ex 1.2 | 29.1% |
| SuperNNova M1 (Stage-4 checkpoint loaded into the student class) | NB02 Ex 2.2 bridge | Test ROC-AUC 0.920 |
| Unmasked-only scaling (no leakage) | NB03 Ex 3.2, 3.3 | masked peak ×100 ⇒ Δ visible = 0.0, bit-identical reconstruction |
| OOF latents from the 5 fold checkpoints | NB04 Ex 4.2 | match `oof_latents.npz` to 1e-4; OOF ROC-AUC 0.956, Test 0.980 |
| In-sample vs OOF latents | NB04 Ex 4.2 table | apparent Train ROC-AUC 1.000 vs 0.986; XGB-CV 0.999 vs 0.956 |
| Headline benchmark table (7 models + DES) | NB04 Ex 4.4 | equal to `summary.csv` to 1e-6 (ROC, PR, Pur@90, Brier, ECE, OOF ROC) |
| TreeSHAP additivity, mean-abs SHAP share in `z` | NB04 Ex 4.4 | max error 1.7e-6; 95% `z` / 5% `g_obs` |
| M1–M11 + DES comparison, paired ΔAUC vs DES (§16) | NB04 provided cell after Ex 4.4 | read from `summary.csv`; M1–M7 cross-checked against the student's `benchmark_table` to 1e-6 |

---

## 1. Answers to the four instructor questions (ARCHITECTURE §0)

### 1.1 Observed vs. simulated data: where each is used
* **All headline models are trained, validated and tested on observed DES-SN5YR DECam light curves**
  (19,706 SMP light curves; 19,699 have ≥1 clean epoch; 1,761,813 clean `griz` epochs after `PHOTFLAG & 1016 == 0`).
  The split is SNID-level, stratified on `(label, is_spec_non_ia, field_tier)`, into 13,794 / 2,956 / 2,956.
* **Self-supervised pretraining** uses only the 13,790 valid Train light curves, with labels ignored. A hash-selected 10%
  of Train (1,417 LCs) is the SSL early-stopping holdout, so 12,373 LCs are used for gradient updates. The pretraining
  script never reads Val or Test.
* **Supervised Track A** uses only spectroscopic truth: 356 / 76 / 76 objects. Track B adds about 13.4k
  photometrically labelled Train objects with confidence weights but is evaluated on the same 76-object spectroscopic Test set.
* **Simulations** (8,944 DES SNANA light curves: 2,829 Ia + 6,115 Non-Ia) are used only for the
  sim→real experiment. They are never mixed into real Val or Test.

### 1.2 Why masked-Transformer pretraining + XGBoost extends SuperNNova
Only 508 of 19,706 objects belong to the primary spectroscopic set (354 Spec Ia [`353 SNIa + 1 SNIa-pec`] + 154 Spec Non-Ia [`129` high-confidence + `25` uncertain `?`], excluding `60` ambiguous `SNIa?`/`SNI`). The SSL objective learns DECam cadence, colour evolution and noise from about 12k unlabeled real light curves. **Measured effect:** with the same 5-fold fine-tuning protocol and the same XGBoost head, starting from the SSL checkpoint instead of random init raises **OOF ROC-AUC 0.896 → 0.956 (0.949 for the strictly fold-decoupled paired ensemble) and OOF PR-AUC 0.944 → 0.977** (Test ROC-AUC 0.950 → 0.980). Both Transformers beat the SuperNNova recreation trained on the same 356 objects (OOF ROC-AUC 0.851). Even **frozen** SSL latents with no supervised weight updates reach OOF ROC-AUC 0.944 (Test 0.971).

### 1.3 Exact definition of the latent vector
`z(X) = LayerNorm(W_lat [h_CLS ‖ AttnPool(H_1:L) ‖ MeanPool(H_1:L)] + b_lat) ∈ R^64`, where `W_lat ∈ R^{64×384}`.
It is computed by `MaskedLightCurveTransformer.encode_latent()` in `src/decam_snia/models/transformer.py`.
`AttnPool` is `α_i ∝ V_i exp(vᵀ tanh(W_a h_i + b_a))` with `W_a ∈ R^{64×128}`. Train latents for XGBoost are
**out-of-fold**: 5 copies start from the identical SSL checkpoint with an identical head seed, and each Train object
is embedded by the copy that never saw it. Val and Test use the fold mean `z̄`.

### 1.4 Benchmarks and metrics
There are 7 controlled models plus DES references. Metrics: ROC-AUC, PR-AUC, purity/efficiency/F1 at τ = 0.5 and τ*,
purity at 90% and 95% efficiency, Brier, ECE (10 bins), bootstrap CIs, OOF metrics, predictive entropy and BALD MI
with OOD AUROC, shallow vs. deep strata, causal and peak-relative early-epoch truncation, Track B binary / 3-class /
`label_hd_strict`, the 59 `SNIa?` objects, and concordance with DES `PROB_SNN` / Möller+24.

---

## 2. Headline benchmark (Track A, `phot_only`: redshift-free and `mwebv`-free)

Test: n = 76, with [95% bootstrap CI]. OOF: 5-fold out-of-fold on Train, n = 356.

| # | Model | Test ROC-AUC | Test PR-AUC | Test Pur@90%Eff | Test F1(τ*) | Test Brier | Test ECE | OOF ROC-AUC | OOF PR-AUC | OOF Pur@90 | OOF Brier |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | SuperNNova Baseline BiGRU | 0.920 [0.86, 0.97] | 0.965 [0.94, 0.99] | 0.860 [0.81, 0.96] | 0.903 | 0.125 | 0.147 | 0.851 | 0.898 | 0.885 | 0.156 |
| M2 | SuperNNova MC-Dropout BiGRU (T=50) | 0.887 [0.77, 0.98] | 0.924 [0.84, 0.99] | 0.914 [0.85, 0.98] | 0.938 | 0.116 | 0.201 | 0.874 | 0.887 | 0.900 | 0.134 |
| M3 | SuperNNova BBB BiGRU (tempered ELBO β=0.1, T=50) | 0.887 [0.78, 0.97] | 0.901 [0.81, 0.98] | 0.897 [0.84, 0.96] | 0.920 | 0.197 | 0.323 | 0.788 | 0.867 | 0.813 | 0.230 |
| M4 | Scratch Transformer + XGBoost | 0.950 [0.88, 1.00] | 0.970 [0.92, 1.00] | 0.960 [0.90, 1.00] | 0.842 | 0.076 | 0.104 | 0.896 | 0.944 | 0.862 | 0.115 |
| M5 | Pretrained Transformer + Linear | 0.980 [0.94, 1.00] | 0.991 [0.97, 1.00] | 0.980 [0.93, 1.00] | 0.942 | 0.052 | 0.050 | 0.954 | 0.976 | 0.950 | 0.079 |
| **M6** | **Pretrained Transformer + XGBoost** | **0.980 [0.95, 1.00]** | **0.991 [0.98, 1.00]** | **0.980 [0.91, 1.00]** | **0.952** | 0.065 | 0.079 | 0.956 | 0.977 | 0.946 | 0.078 |
| M7 | Tabular Summary (28 features) + XGBoost | 0.963 [0.92, 0.99] | 0.984 [0.97, 1.00] | 0.942 [0.88, 1.00] | 0.911 | 0.077 | 0.108 | **0.963** | **0.981** | **0.957** | **0.068** |
| ref | DES SuperNNova `PROB_SNNTRAINV19_z` (sim-trained, uses host-z) | 0.984 (n=75) | 0.991 | 1.000 | 0.949 (τ=0.5) | 0.062 | 0.073 | — | — | — | — |
| ref | DES V19 / SCONE / SNIRF (tag 1.3), Möller+24 no-z | covers only Hubble-diagram (Ia) objects: 32/76 and 47/76 Test; efficiency at P>0.5 = 1.00 / 0.97 / — / — | | | | | | | | | |

Variants of M6 and controls (Test ROC / PR-AUC, OOF ROC / PR-AUC):
paired `(FineTuned_k → XGB_k)` ensemble 0.976 / 0.988, OOF 0.949 / 0.971 (best Test Brier, 0.049);
frozen SSL `z` + XGB 0.971 / 0.987, OOF 0.944 / 0.973; scratch + linear 0.962 / 0.981, OOF 0.903 / 0.947.

Figures: `roc_pr_test.png`, `roc_pr_oof_train.png`, `forest_test_{roc_auc,pr_auc,purity_at_eff90}.png`,
`reliability_test.png`, `reliability_oof_train.png`.

**Paragraph (results).** *On the locked spectroscopic Test set (53 SNe Ia, 23 non-Ia), the SSL-pretrained Transformer
with an XGBoost head (M6) reaches ROC-AUC 0.980 [0.95, 1.00], PR-AUC 0.991, and 98% purity at 90% efficiency. Our
SuperNNova recreation trained on the same 356 spectroscopic objects reaches 0.920 [0.86, 0.97]. The 5-fold OOF
Train metrics confirm the ordering (0.956 vs 0.851 ROC-AUC). Masked pretraining is the dominant ingredient: the same
architecture from random initialization gives 0.896 OOF ROC-AUC. The XGBoost head adds little over a linear head
(0.956 vs 0.954 OOF), and a well-regularized XGBoost on 28 hand-crafted, redshift-free light-curve features is
statistically indistinguishable from the deep hybrid on this small set (0.963 OOF ROC-AUC). DES's official SuperNNova
probability, trained on large simulations **with host redshift**, scores 0.984 on the same Test objects.*

**Honest interpretation for the report (using paired stratified bootstrap ΔROC-AUC on common SNIDs, B = 2,000):**
1. **SSL pretraining beats SuperNNova and Scratch significantly:** Using `paired_bootstrap_delta_auc`, M6 outperforms SuperNNova M1 by **+0.061 [+0.018, +0.117]** on Test (`n=76`) and **+0.105 [+0.058, +0.152]** on OOF (`n=356`) — and the strictly fold-decoupled `M6_paired` ensemble still beats M1 by **+0.057 [+0.006, +0.116]** on Test and **+0.098 [+0.055, +0.142]** on OOF. Against Scratch M4, M6 gains **+0.060 [+0.032, +0.092]** on OOF (`+0.030 [-0.012, +0.098]` on small-N Test).
2. **Deep hybrid vs. Tabular M7 and DES is statistical parity:** Do not infer equivalence or differences from overlapping marginal CIs alone; paired ΔROC-AUC confirms parity between M6 and M7 (**Test Δ = +0.017 [−0.010, +0.050]**, OOF `−0.007 [−0.028, +0.013]`) and between M6 and DES `PROB_SNN` on the `n=75` overlap (**Test Δ = −0.004 [−0.039, +0.029]**). We therefore claim statistical parity overall (while highlighting deep-field robustness in §5 as a hypothesis).
3. **XGBoost vs. Linear head:** Discrimination is identical (`Test Δ = 0.000 [−0.014, +0.016]`, OOF `+0.002 [−0.006, +0.011]`). XGBoost's benefits are TreeSHAP interpretability, native NaN handling and easy fusion of `g_obs` / host-z features.
4. **Aligned OOF vs. strictly decoupled paired OOF:** `M6` (`0.956` OOF) feeds out-of-fold latents `z_oof` into a second 5-fold XGBoost CV, introducing minor second-order fold coupling (`~+0.007` OOF vs. the end-to-end decoupled `M6_paired` `0.949` OOF, `0.976` Test, best Test Brier `0.049`, and zero-drift frozen SSL `0.944` OOF). Neither mechanism uses `Test` labels.

---

## 3. Ablations

| Question | Comparison | OOF ROC / PR-AUC | Test ROC / PR-AUC |
|---|---|---|---|
| SSL gain | M6 pretrained vs. M4 scratch | 0.956 / 0.977 vs. 0.896 / 0.944 | 0.980 / 0.991 vs. 0.950 / 0.970 |
| Fine-tuning vs. frozen SSL | OOF fine-tuned vs. frozen `z` (both + `g_obs` → XGB) | 0.956 / 0.977 vs. 0.944 / 0.973 | 0.980 / 0.991 vs. 0.971 / 0.987 |
| XGBoost vs. linear head | M6 vs. M5 | 0.956 / 0.977 vs. 0.954 / 0.976 | tie |
| Deep vs. hand-crafted | M6 vs. M7 | 0.956 / 0.977 vs. 0.963 / 0.981 | 0.980 / 0.991 vs. 0.963 / 0.984 |
| Aligned vs. paired ensemble | `z̄` → 1 XGB vs. 5 paired XGBs | 0.956 vs. 0.949 | 0.980 vs. 0.976 |
| `global` vs. `cosmo_quantile` (SNN M1) | | — | 0.933 vs. 0.920 (within noise) |
| BBB exact ELBO (β=1) vs. tempered (β=0.1) | | 0.667 vs. 0.788 | 0.792 vs. 0.887 |

**Feature ladder** (pretrained OOF latents → XGBoost; `feature_ladder.png`). OOF ROC-AUC: `z_only` 0.953,
`z + g_obs` 0.956, `z + g_obs + σ_z + r_recon` 0.952, `z + f_tab` 0.951, `z + g_obs + host-z` 0.955.
The latent already carries nearly all the information; extra features change OOF ROC-AUC by ≤ 0.005.

**Latent alignment** (`artifacts/transformer_xgb/latent_alignment.json`). Mean pairwise cosine similarity of the fold
latents on Val is 0.770 (min 0.579) for pretrained folds vs. 0.584 (min 0.232) for scratch folds. The shared SSL start
keeps fold coordinate systems roughly aligned. The paired ensemble removes the residual rotation risk and gives the
same accuracy.

**Why OOF latents (Notebook 04 §1).** XGBoost on in-sample latents from one full-Train fine-tune reaches apparent Train
ROC-AUC 1.000 (memorized). On OOF latents, apparent Train ROC-AUC is 0.986. Test is 0.970 vs. 0.980. The protocol's
value is mainly honest Train metrics and less over-fit trees; on this Test set the difference is within noise.

---

## 4. Context ablation: `phot_plus_hostz` and OzDES selection bias

Inputs: `hostgal_specz`, `hostgal_specz_err`, missing flag and `mwebv`, with 50% random redshift dropout on training
rows. `hostgal_photoz` is −999 for every object upstream.

| Model | phot_only Test PR-AUC | + host-z Test PR-AUC | OOF PR-AUC (phot_only → +host-z) |
|---|---|---|---|
| Tabular XGB | 0.984 | 0.982 | 0.981 → 0.981 |
| Pretrained TF + XGB | 0.991 | 0.991 | 0.977 → 0.975 |
| SNN Baseline | 0.965 | 0.962 | — |
| SNN MC-Dropout | 0.924 | 0.914 | — |

Host-z gives **no measurable gain** within Track A. **Selection bias paragraph:** *Host spectroscopic redshifts come from
OzDES, which preferentially targeted live transients and their hosts. 98.8% of spectroscopically typed objects have a
host spec-z, versus 31% of untyped class-0 objects. Photometric Ia (class 1) have one 99.6% of the time, because the DES
SuperNNova probability that defines class 1 (`PROB_SNNTRAINV19_z`) is a host-z model. Host-z availability is therefore
a proxy for "was followed up / was labelled". It would inflate performance in any setting that mixes typed and
untyped objects (e.g. Track B), and it would not transfer to future photometric-only samples. We therefore keep the
redshift-free, `mwebv`-free `phot_only` regime as the headline.* (`mwebv` is also excluded because E(B−V) is nearly
constant within each of the 10 DES fields, so it acts as a field proxy.)

---

## 5. Shallow vs. deep fields and sensitivity subsets (Test)

| Model | shallow ROC-AUC (n=58, 42 Ia) | deep ROC-AUC (n=18, 11 Ia) |
|---|---|---|
| M1 SNN Baseline | 0.961 | 0.688 |
| M2 SNN MC-Dropout | 0.946 | 0.636 |
| M3 SNN BBB | 0.920 | 0.584 |
| M4 Scratch TF + XGB | 0.994 | 0.805 |
| M5 Pretrained TF + Linear | 0.997 | 0.935 |
| M6 Pretrained TF + XGB | 0.996 | 0.961 |
| M7 Tabular XGB | 0.990 | 0.818 |

The deep-field stratum (C3/X3) has only 18 objects, so these numbers are noisy. Even so, every non-pretrained model
degrades on deep fields, where cadence and S/N differ most from the shallow majority. The SSL-pretrained models stay
above 0.93 there. This is consistent with SSL learning cadence-robust representations from the 12k unlabeled light
curves, which include about 4.1k deep-field objects. On the `strict_non_ia` subset (excluding `?` types) M6 has
ROC-AUC 0.979, and on `normal_ia_only` 0.980: no sensitivity to these label choices. Figure: `shallow_vs_deep_test.png`.

---

## 6. Calibration (Test; Platt / isotonic fit on Val)

| Model | raw Brier → Platt | raw ECE → Platt |
|---|---|---|
| M1 SNN Baseline | 0.125 → 0.109 | 0.147 → 0.104 |
| M2 SNN MC-Dropout | 0.116 → 0.088 | 0.201 → 0.071 |
| M3 SNN BBB | 0.197 → 0.100 | 0.323 → 0.090 |
| M5 Pretrained TF + Linear | 0.052 → 0.049 | 0.050 → 0.053 |
| M6 Pretrained TF + XGB | 0.065 → 0.057 | 0.079 → 0.068 |
| M7 Tabular XGB | 0.077 → 0.067 | 0.108 → 0.059 |

The Bayesian SNN variants are **under-confident** on 356 training objects (BBB is dominated by the KL/prior term), and
Val-fit Platt scaling repairs most of it. The pretrained Transformer is well calibrated out of the box (ECE 0.05).
Figures: `reliability_test.png`, `reliability_oof_train.png`.

---

## 7. Early-epoch (partial light-curve) classification (`early_epoch.csv`, `early_epoch_{roc,pr}_auc.png`)

Each Test light curve is truncated **before** featurization. Scale, anchor, pivots, `g_obs` and tabular features are
recomputed from the prefix only (unit-tested bit-for-bit against tampering with future epochs). Test ROC-AUC
(n_active = objects with ≥2 epochs; 74–76 of 76):

| horizon | M1 SNN | M2 MC | M3 BBB | M4 Scratch | M5 PT+Lin | M6 PT+XGB | M7 Tab |
|---|---|---|---|---|---|---|---|
| trigger + 3 d | **0.858** | 0.809 | 0.818 | 0.836 | 0.771 | 0.812 | 0.801 |
| trigger + 7 d | 0.833 | 0.801 | 0.823 | **0.857** | 0.795 | 0.854 | 0.829 |
| trigger + 14 d | 0.848 | 0.809 | 0.818 | 0.888 | 0.838 | **0.905** | 0.799 |
| trigger + 30 d | 0.863 | 0.804 | 0.821 | 0.882 | 0.910 | **0.953** | 0.901 |
| peak + 0 d | 0.875 | 0.831 | 0.837 | 0.881 | 0.874 | 0.898 | **0.919** |
| peak + 5 d | 0.893 | 0.843 | 0.831 | 0.894 | 0.917 | 0.942 | **0.943** |
| peak + 15 d | 0.887 | 0.847 | 0.840 | 0.887 | 0.898 | **0.943** | 0.924 |
| full | 0.920 | 0.879 | 0.898 | 0.950 | 0.979 | **0.980** | 0.963 |

*Paragraph:* *With only 3 days of data after the DES trigger, every model is around 0.81–0.86 ROC-AUC, and the
recurrent SuperNNova baseline is marginally best: it was trained on step sequences of any length. The pretrained
Transformer + XGBoost improves fastest as data accumulate (0.905 at +14 d, 0.953 at +30 d). Near peak, the tabular
model and M6 are best (0.94 at peak + 5 d). Note the median truncated light curve still has 24–42 epochs, because the
DES "trigger" often follows earlier sub-threshold epochs. The causal horizons are therefore not literally "3 days of
photometry".* The peak-relative cuts use `PEAKMJD` only to decide where to cut, never as an input.

---

## 8. Track B (semi-supervised, photometric labels) and 3-class

Test is the same 76 spectroscopic objects (no pseudo-labels in headline truth).

| Model | Test ROC-AUC | Test PR-AUC | Pur@90 | Brier |
|---|---|---|---|---|
| SNN Baseline — Track A (356 spec) | 0.920 | 0.965 | 0.860 | 0.125 |
| SNN Baseline — Track B binary (13,750 weighted) | **0.950** | 0.977 | 0.925 | 0.090 |
| SNN MC-Dropout — Track B binary | 0.949 | 0.977 | 0.911 | 0.082 |
| SNN BBB (β=1) — Track B binary | 0.831 | 0.878 | 0.806 | 0.184 |
| SNN Baseline — Track B 3-class (merged P1+P2) | 0.943 | 0.973 | 0.909 | 0.086 |
| SNN Baseline — Track B `label_hd_strict` | 0.950 | 0.978 | 0.906 | 0.103 |
| Frozen TF + XGB — Track A | 0.971 | 0.987 | 0.962 | 0.058 |
| Frozen TF + XGB — Track B binary | 0.969 | 0.986 | 0.980 | 0.066 |
| Frozen TF + XGB — Track B 3-class | 0.974 | 0.988 | 0.980 | 0.060 |
| Tabular XGB — Track B binary / 3-class / hd_strict | 0.966 / 0.966 / 0.954 | 0.985 / 0.985 / 0.980 | — | 0.066 / 0.063 / 0.082 |

* **Photometric labels help the data-hungry RNN** (Track A → B: 0.920 → 0.950), but do not help models that already
  have good representations (frozen SSL + XGB: 0.971 → 0.969). The SSL route reaches Track-B-level accuracy without
  using any DES-classifier pseudo-labels.
* **3-class confusion on the full Test split** (2,942 objects, `trackB_3class_confusion.png`): macro-F1 0.66 (frozen
  TF), 0.68 (tabular) and 0.63 (SNN). Spectroscopic Ia (class 2) are mostly recovered as class 2 (32–41 of 53). Most
  errors are 1↔0 and 1↔2. Class 1 vs. class 2 is largely a brightness / redshift selection effect (spectroscopic Ia
  are brighter and lower-z), which `cosmo_quantile` scaling deliberately hides. This is the spectroscopic selection
  bias studied by Möller+24.
* `label_hd_strict` (only HD-grade photometric Ia as class 1) gives essentially the same spectroscopic Test accuracy.

---

## 9. Uncertainty and OOD

OOD AUROC on Val+Test (25 rare AGN/SLSN/TDE/M-star vs. 127 SNe Ia + CC SNe; `uncertainty_by_group.png`):

| Score | rare vs. ID | untyped label-0 vs. ID |
|---|---|---|
| M2 MC-Dropout BALD MI | **0.652** | 0.368 |
| M2 MC-Dropout σ_p | 0.572 | 0.345 |
| M2 MC-Dropout entropy | 0.254 | 0.267 |
| M3 BBB MI | 0.433 | 0.421 |
| M5 Transformer MC (5 folds × 20 passes) MI | 0.255 | — |
| **SSL masked-reconstruction error (zero labels)** | 0.628 | **0.894** |

*Interpretation:* Track A trains on **all** spectroscopic non-Ia, including 30 Train AGN, so AGN are not truly OOD.
The classifiers are *confidently* non-Ia on them, so entropy has AUROC < 0.5. Only the epistemic BALD MI of
MC-Dropout carries some OOD signal (0.65). The label-free SSL reconstruction error is a strong anomaly score for the
faint/noisy untyped class-0 population (0.89 AUROC) and a modest one for AGN (0.63; 0.66 AGN vs. SNIa in Notebook 03).

---

## 10. The 59 `SNIa?` (SNTYPE 101) objects

Excluded from Track A truth and scored as a diagnostic. DES SNN: 93.1% have P > 0.5.

| Model | mean P(Ia) | frac P > 0.5 | frac P > 0.9 | agreement with DES SNN at 0.5 |
|---|---|---|---|---|
| M1 SNN Baseline | 0.813 | 0.898 | 0.559 | 0.862 |
| M5 PT + Linear | 0.953 | 0.966 | 0.898 | 0.914 |
| M6 PT + XGB | 0.875 | 0.932 | 0.746 | 0.879 |
| M7 Tabular | 0.792 | 0.881 | 0.424 | 0.828 |
| M3 BBB | 0.537 | 0.678 | 0.000 | 0.655 |

Our redshift-free models independently classify about 90–97% of the "probable Ia" spectra as Ia. This supports
treating most of them as Ia, while the 3–10% low-score objects are good candidates for spectral re-inspection.

---

## 11. Concordance with DES classifiers (all 2,676–2,942 Test objects, not only spectroscopic ones)

Track A models agree with DES `PROB_SNN` at the 0.5 threshold only about 50% of the time on the full Test split
(Spearman ρ ≈ 0.23–0.29). Track B models agree 85% of the time (ρ ≈ 0.50). On the 533 Möller+24 no-z objects (all
DES-HD Ia candidates), agreement at 0.5 is 0.85–0.96. *Interpretation:* models trained only on 356 bright
spectroscopic objects extrapolate poorly to the faint untyped population. This is a **spec→photometric domain shift**
analogous to sim→real. Track B (or SSL + photometric labels) is needed before applying the classifier survey-wide.
Figure: `des_concordance_scatter.png`.

---

## 12. Sim → Real

| Training data | Real spec Test ROC-AUC | PR-AUC | Brier | Sim holdout ROC-AUC |
|---|---|---|---|---|
| Real Track A (356 spectra), SNN Baseline | 0.920 | 0.965 | 0.125 | **0.671** (real → sim) |
| DES SNANA sims (7,155), SNN Baseline | 0.916 | 0.950 | 0.093 | 0.933 |
| DES SNANA sims, SNN MC-Dropout | 0.896 | 0.923 | 0.094 | 0.914 |
| *Real Train, SSL-pretrained Transformer + XGBoost (M6)* | *0.980* | *0.991* | *0.065* | — |

*Paragraph:* *A SuperNNova trained on 7,155 DES simulations transfers to real spectroscopic objects at ROC-AUC 0.916.
That is comparable to the same architecture trained on 356 real spectra, but well below its 0.933 sim-holdout
accuracy. The reverse direction (real-trained → sims) collapses to 0.671. The two domains are distinguishable, and
neither small real labels nor simulations alone suffice for the RNN. Masked pretraining on 12k unlabeled **real**
light curves sidesteps the domain shift and gives the best real-data accuracy (0.980).* Caveat: the simulation sample
has only one Ia shard and one CC shard, with no AGN/TDE/stellar contaminants.

---

## 13. Interpretability (TreeSHAP, `shap_bar_*.png`, `shap_beeswarm_*.png`)

* **M6:** 95% of mean |SHAP| comes from latent dimensions (top: z25, z38, z32, z09). `g_obs` contributes 5% (peak
  normalized z- and r-band flux are the top physical features). SHAP values sum to the margin within 2e-6.
* **M7 (tabular):** top features are `postpeak_excess` (late-time flux, flags AGN/slow transients), `peak_fnorm_z`,
  `rise_time`, `fwhm`, `frac_detect`, i−z peak colour, `decline_time` and `prepeak_baseline_rms`. These are physically
  sensible SN Ia vs. CC/AGN discriminants: rise/decline timescale, red-band secondary-maximum colour, and
  baseline/late-time variability. None is a survey-footprint shortcut; `field`, `ra/dec`, `mwebv`, host-z and DES
  probabilities are rejected by `validate_model_inputs`.

---

## 14. Self-supervised pretraining facts (Notebook 03)

* 884k parameters. 60 epochs in 5.6 min on the RTX 3080 (peak VRAM 880 MB, bf16 autocast, batch 128).
* SSL holdout loss 0.0100 vs. 0.0618 for a predict-zero baseline (6× lower).
* The unmasked-only scaling contract is unit-tested: boosting a masked peak ×100 leaves `s_lc`, `t_anchor`, every
  visible token and `g_obs` bit-for-bit identical.
* PCA / t-SNE of frozen latents already separate SNe Ia from most CC SNe and AGN with zero labels
  (`latent_2d_frozen_ssl.png`). UMAP is not installed in the environment, so PCA and t-SNE come from scikit-learn.

---

## 15. Caveats and deviations from ARCHITECTURE.md (state these in the report)

1. **Small Test set.** n = 76 (with 18 deep-field objects). Prefer OOF numbers for model ranking.
2. **XGBoost early stopping uses `logloss`, not `aucpr`.** On the 76-object Val set, `aucpr` saturated within 1–3 trees
   (the first run stopped M6 at 2 trees: OOF ROC-AUC 0.903). `aucpr` is still logged.
3. **Transformer fine-tuning early-stops on the spectroscopic Val split, not on fold k.** This keeps each OOF fold
   completely untouched by model selection.
4. **BBB uses a tempered ELBO (β = 0.1) for headline M3.** `scripts/train_supernnova.py` defaults Track A to `--bbb-kl-beta 0.1` (`M3`), automatically runs the exact β = 1.0 ablation as `snn_bbb_trackA_beta1` (Test ROC-AUC 0.792, OOF 0.667), and defaults Track B BBB (`--bbb-kl-beta-trackb`) to `1.0`.
5. **Aligned OOF vs. Paired-ensemble `XGB_k` & Val reuse.** `M6` (`0.956` OOF) fits XGBoost CV on `z_oof` where other folds' embeddings came from Transformers that trained with fold k (minor second-order coupling). `M6_paired` (`0.949` OOF, `0.976` Test, best Test Brier `0.049`) holds fold k out from *both* stages end-to-end; `tfx_frozen_xgb` (`0.944` OOF) has zero supervised coordinate drift. All 5 fold Transformers, XGBoost early stopping, τ*, and Platt/isotonic calibrators share the 76-object Val split (inducing mild Val optimism without touching Test).
6. **Spectroscopic certainty wording.** Track A Test (`n=76`) includes `4` `?`-tagged non-Ia negatives (`1770191 AGN?`, `1773124 SNIbc?`, `1329266 SNII?`, `1277717 SNII?`) alongside `19` strict non-Ia and `53` Spec Ia (`n=72` strict check gives `0.979` for M6 vs. `0.980` full).
7. **DES tag-1.3 and Möller+24 probabilities** only exist for Hubble-diagram (Ia-like) objects, so ROC-AUC is undefined
   for them on spectroscopic Test. Only `PROB_SNNTRAINV19_z` (75/76 coverage) is a full reference. It is sim-trained
   but uses host-z, so it is not a like-for-like comparison with our redshift-free models.
8. **Track B has no OOF metrics**, because a 5-fold Track B re-train was not run. Only Test numbers are reported.
9. Track B labels for class 1 come from DES's own SNN, so Track B partly distils that classifier.
10. **xgboost 3.2 CUDA build:** `multi:softprob` crashes when a CUDA driver is present but no GPU is visible. The wrapper
    falls back to one-vs-rest binary boosters automatically (with full multi-booster persistence via `.ovr_{c}.json`).

---

## 16. Rounds 1–4: strict-CV GP-grid models M8–M11 (`docs/ITERATION_LOG.md`, `artifacts/iterations/round_{1..4}.json`)

**Provenance.** Every number below is in `artifacts/benchmarks/summary.csv` / `summary_all.csv` / `metrics.json`,
produced by `scripts/run_benchmarks.py` after `scripts/register_round_models.py`. That script asserts that the
registered AUCs and calibrated Brier equal `round_{3,4}.json` to < 6e-6. No model was retrained for the benchmark,
and the `splits.json` SHA-256 (`6f3149bd…f9d7`) is unchanged. All 4 rounds × 3 regimes report **0 `FitAudit`
violations**.

### 16.1 Progression (pre-registered final model per round; Test scored once per round)

| round | key change | `lc_only` OOF / Val / **Test** | `phot_all` OOF / Val / **Test** | `des_matched` OOF / Val / **Test** |
|---|---|---|---|---|
| M6 / M7 (reference) | SSL Transformer + XGB / tabular XGB (`lc_only`) | 0.956 / 0.965 / **0.980** · 0.963 / 0.933 / **0.963** | — | — |
| R1 | physics-r2 2-D GP features, strict fold-decoupled CV, sim→real curriculum | 0.9917 / 0.9885 / **0.9869** | 0.9926 / 0.9910 / **0.9877** | 0.9926 / 0.9910 / **0.9877** |
| R2 | 5-class joint sim+real GBDTs, template bank, GP-ResNet1D | 0.9952 / 0.9959 / **0.9844** | 0.9956 / 0.9975 / **0.9828** | 0.9963 / 1.0000 / **0.9893** |
| R3 | `sd_scale`, 42-col shortcut drop, `tpl-r3.0`, `GPPatchTransformer` | 0.9960 / 0.9943 / **0.9902** (M8) | 0.9967 / 0.9951 / **0.9885** (M9) | 0.9968 / 0.9992 / **0.9918** |
| R4 | 79-col shortcut drop, 3-arch 21-ch GP family, `ZeroInitResidualHost` | 0.9952 / 0.9934 / **0.9893** | 0.9961 / 0.9943 / **0.9861** | 0.9969 / 0.9975 / **0.9926** (M11) |

R1 selected on mean(OOF, Val). R2–R4 selected on `argmax S = (356·OOF + 76·Val)/432` over six pre-registered
ensembles, frozen (UTC-timestamped) before Test.

### 16.2 Benchmark slots and selection honesty

| slot | source | OOF | Val | Test [95% CI] | Test PR-AUC | Test Pur@90 | Test Brier (raw / round-cal) | how it was chosen |
|---|---|---|---|---|---|---|---|---|
| **M8** | R3 `lc_only` `blend_gp_heavy_3fam` | 0.9960 | 0.9943 | **0.9902** [0.970, 1.000] | 0.9956 | 0.980 | 0.047 / 0.052 | pre-registered S-winner |
| **M9** | R3 `phot_all` `blend_balanced_3fam` | 0.9967 | 0.9951 | **0.9885** [0.966, 1.000] | 0.9948 | 0.980 | 0.050 / 0.055 | pre-registered S-winner |
| **M10** | R4 `phot_all` `blend_gp_neural_3arch` | 0.9932 | 0.9967 | **0.9926** [0.978, 1.000] | 0.9969 | 1.000 | 0.037 / 0.039 | **highest R4 `phot_all` Val AUC; not the S-winner (S = 0.9939 < 0.9958); promoted after R4 Test was seen** |
| **M11** | R4 `des_matched` `blend_gp55_plus_joint5` | 0.9969 | 0.9975 | **0.9926** [0.976, 1.000] | 0.9970 | 1.000 | 0.039 / 0.041 | pre-registered S-winner |
| ref | R4 `GPPatchTransformer` `lc_only` | 0.9901 | 0.9918 | **0.9918** [0.970, 1.000] | 0.9962 | 0.981 | 0.053 / 0.050 | single family member, not selected |
| ref | R4 `GPPatchTransformer` + host (`phot_all`) | 0.9908 | 0.9959 | **0.9951** [0.984, 1.000] | 0.9979 | 1.000 | 0.031 / 0.034 | single family member, not selected |
| ref | R4 `GPPatchTransformer` DES-matched | 0.9940 | 0.9951 | **0.9975** [0.990, 1.000] | 0.9990 | 1.000 | 0.039 / 0.034 | single family member, not selected |
| ref | R4 `lc_only` S-winner `blend_gp55_3fam` | 0.9952 | 0.9934 | 0.9893 [0.967, 1.000] | 0.9952 | 0.980 | 0.051 / 0.055 | pre-registered S-winner |
| ref | R4 `phot_all` S-winner `blend_gp50_3fam` | 0.9961 | 0.9943 | 0.9861 [0.961, 1.000] | 0.9938 | 0.963 | 0.044 / 0.050 | pre-registered S-winner |
| ref | R4 `des_matched` `blend_gp_neural_3arch` | 0.9962 | 0.9967 | 0.9959 [0.984, 1.000] | 0.9984 | 1.000 | 0.033 / 0.029 | not selected |
| ref | DES `PROB_SNNTRAINV19_z` (host-z, sim-trained) | 0.9914 (n=355) | 0.9889 | 0.9837 (n=75) | 0.9915 | 1.000 | 0.062 | external |

State these caveats in the report:
1. The **headline slots M8/M9 come from R3, not R4**. That choice, and M10's promotion, were made after both Test sets
   had been seen. Only the per-round pre-registered winners are clean blind-Test numbers. For `lc_only` and
   `phot_all`, R4's own winners (0.9893, 0.9861) score slightly lower on Test than R3's, while they are equal or
   better on OOF/Val. That is the expected noise level on 76 objects.
2. "Raw" Brier/ECE use the uncalibrated blend probability with τ* tuned on Val (the benchmark's convention). "Round-cal"
   is the per-fold `reg_zplatt` probability reported in `round_{3,4}.json`. AUCs are identical in both.
3. The `GPPatchTransformer` Test values are the highest single-model numbers in the project, but they were *observed*
   on Test. They were never selected by Test.

### 16.3 Paired bootstrap ΔROC-AUC vs DES `prob_snn_main` (common SNIDs, B = 2,000, seed 42)

| model | Train-OOF Δ (n=355) | Val Δ (n=76) | Test Δ (n=75) |
|---|---|---|---|
| M6 Pretrained TF + XGB | −0.036 [−0.060, −0.014] | −0.024 | −0.004 [−0.039, +0.029] |
| M7 Tabular XGB | −0.028 [−0.051, −0.009] | −0.056 | −0.017 [−0.065, +0.023] |
| **M8** | **+0.005 [+0.000, +0.011]** | +0.005 | +0.007 [−0.013, +0.032] |
| **M9** | **+0.005 [+0.001, +0.011]** | +0.006 | +0.006 [−0.016, +0.032] |
| **M10** | +0.002 [−0.003, +0.008] | +0.008 | +0.010 [−0.003, +0.031] |
| **M11** | **+0.006 [+0.000, +0.012]** | +0.009 | +0.009 [−0.002, +0.024] |
| ref `GPPatchTransformer` DES-matched | +0.003 [−0.004, +0.010] | +0.006 | +0.014 [+0.000, +0.036] |

(Full per-split CIs: `metrics.json → paired_delta_auc_vs_prob_snn_main`.) **Reading:** M1–M7 are significantly
*worse* than DES on Train OOF. M8, M9 and M11 are significantly *better* on Train OOF (CI lower bound ≥ 0), and all
M8–M11 have positive Test point estimates whose CIs include 0. The defensible claim is **parity-or-better with DES
`PROB_SNN` on Test and a small significant OOF gain**. This holds even though DES uses host-z and was trained on far
more simulations. `lc_only` M8 reaches it with no host or redshift information at all.

### 16.4 Train-OOF subtype errors at τ = 0.5 (calibrated probabilities)

| model | SNIa FN | CC_II | CC_Ibc | SLSN | AGN | M-Star | TDE |
|---|---|---|---|---|---|---|---|
| R1 `lc_only` final (`blend_joint_logit_mean`) | 5/248 | 1/50 | 5/11 | 0/14 | 2/30 | 1/2 | 0/1 |
| **M8** (R3 `lc_only`) | 8/248 | **0/50** | 3/11 | **0/14** | **0/30** | **0/2** | **0/1** |
| **M9** (R3 `phot_all`) | 8/248 | **0/50** | 2/11 | **0/14** | **0/30** | **0/2** | **0/1** |
| M10 (R4 `phot_all` 3-arch) | 12/248 | 0/50 | 1/11 | 0/14 | 1/30 | 1/2 | 0/1 |
| M11 (R4 `des_matched`) | 9/248 | 1/50 | 1/11 | 0/14 | 1/30 | 0/2 | 0/1 |
| DES `prob_snn_main` (Train) | 11/248 | 0/50 | 2/11 | 0/14 | 1/30 | 0/2 | 0/1 |

For the `lc_only` and `phot_all` pre-registered winners of R3 **and** R4, every non-SN and CC_II/SLSN false positive
is eliminated: **0/50 CC_II, 0/14 SLSN, 0/30 AGN, 0/2 M-Star, 0/1 TDE**. The remaining errors are CC_Ibc
contaminants (2–3/11) and faint/peculiar SNe Ia missed at τ = 0.5. Do not over-generalize this: M10 keeps 1 AGN and
1 M-Star FP, M11 keeps 1 CC_II and 1 AGN, and DES already had 0/50 CC_II and 0/14 SLSN.

### 16.5 Why the smooth 21-channel GP-grid neural models generalize better than the trees

Mean over all family members in each round (`round_{3,4}.json`, 3 regimes pooled):

| round | family | n | OOF | Val | Test | Test − OOF |
|---|---|---|---|---|---|---|
| R3 | GP-grid neural (`gp_*`) | 6 | 0.9920 | 0.9951 | **0.9906** | **−0.0014** |
| R3 | `joint5_*` sim+real GBDTs | 12 | 0.9936 | 0.9934 | 0.9825 | −0.0111 |
| R3 | `prior_*` real-only trees/kernels | 18 | 0.9932 | 0.9856 | 0.9775 | −0.0157 |
| R3 | sim prior (sim-only GBDTs) | 3 | 0.9903 | 0.9888 | 0.9677 | −0.0226 |
| R4 | GP-grid neural (`gp_*`) | 9 | 0.9923 | 0.9938 | **0.9906** | **−0.0017** |
| R4 | `joint5_*` sim+real GBDTs | 12 | 0.9937 | 0.9930 | 0.9814 | −0.0123 |
| R4 | `prior_*` real-only trees/kernels | 18 | 0.9933 | 0.9853 | 0.9814 | −0.0119 |
| R4 | sim prior (sim-only GBDTs) | 3 | 0.9911 | 0.9885 | 0.9664 | −0.0248 |

**Paragraph (interpretation).** *The trees fit the 356 Train objects as well as or better than the GP-grid networks
(OOF 0.993–0.994 vs 0.992). On the blind Test set, however, they lose 0.012–0.025 ROC-AUC, while the neural members
lose only ≈0.002. Three properties of the GP-grid models plausibly explain this.*

*First, input smoothness. The 2-D Matérn-3/2 GP posterior on a fixed `[10, 61]` phase grid, expanded to 21 channels
(μ, σ, colours, dμ/dt, certainty), turns irregular OzDES-era cadence and depth into a common continuous
representation. The σ/certainty channels tell the network where the light curve is unconstrained, instead of
letting it key on cadence counts and SNR moments. Those count/moment columns are exactly the survey-depth and
cadence features that a domain classifier uses to separate SNANA simulations from real spectroscopically selected
objects (domain AUC ≈ 0.99).*

*Second, physics pretraining. Stage-2 training on 8,944 sims with 8 auxiliary sim-truth targets (z, absolute peak
mags, A_V, SALT x1, c) anchors the embedding to stretch, colour and luminosity structure rather than to sim-specific
artefacts. Fine-tuning then needs only small real-data updates (sim replay, SWA, fixed epochs, no per-fold early
stopping).*

*Third, real-only host fusion. `ZeroInitResidualHost` starts exactly at the light-curve model and learns host
corrections only from real rows, so host information cannot learn sim-vs-real differences.*

*Trees, by contrast, make axis-aligned cuts on whichever columns separate the small real Train set best. That
includes residual selection proxies, which the 42/79-column shortcut drops reduced but could not remove entirely.*

Hedge this appropriately: per-model Test CIs are ±0.02–0.03, so the family-level pattern (consistent across 2 rounds
× 3 regimes, 15 neural vs 66 tree/kernel member fits) is the evidence, not any single pairwise Test comparison.

