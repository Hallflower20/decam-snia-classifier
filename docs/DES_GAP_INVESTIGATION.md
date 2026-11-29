# Why official DES-SN5YR `PROB_SNN` beats our Zenodo-3265189 sim-trained models, and what closes the gap

**Question.** The official DES-SN5YR classifier `PROB_SNNTRAINV19_z_TRAINDES_V19` scores All-Spec ROC-AUC 0.9900 (N = 506), Ia vs CC 0.9893 (N = 434) and Locked Test 0.9837 (n = 75) on our real spectroscopic Track A. Our models trained only on Zenodo 3265189 (N = 1,983,213) score lower: `GPResNet21_sim` 0.9852, `GPPatchTransformer_sim` 0.9750, `M4_sim` 0.8626, `M6_sim` 0.6330, `M1_sim` 0.8044, `M1_sim_hostz` 0.7662. Why, and what are we missing?

**Method.** I read the upstream code and configs (DES-SN5YR Pippin `D5yr_analysis.yml`, Pippin `SuperNNovaClassifier`, SuperNNova `make_dataset.py` / `data_utils.py` / `training_utils.py` / `conf.py` / `vanilla_rnn.py`) and the papers behind the official models (Möller+2022 "M22", Möller+2024 "M24"). I cross-matched every official DES probability file to the 508 objects and compared Zenodo 3265189, the DES-SN5YR `PIP_D5YR_SIM_V2` sims and real DES on raw FITS and on the exact cached model inputs. Then I ran **controlled ablations**:

* 4 inference-only ablation sets on the **saved 5-fold checkpoints** (bit-exact reproduction of the published predictions: max |Δp| < 6·10⁻⁷).
* 37 short single-fold trainings: 200k–400k Zenodo rows, or 8,050-row equal-N catalog swaps.

The compute was ≈ 35 GPU-minutes, ≤ 2.5 GB of VRAM in total and never more than 1.2 GB per process. No real light curve entered any fit, early stop or calibration. All numbers are in [`docs/des_gap_investigation.json`](des_gap_investigation.json). Scripts and raw JSON are in `artifacts/des_gap_investigation/`, which is gitignored.

---

## 0. Executive summary

1. **The dominant gap is an epoch-support (observation-window) mismatch, not the architecture and not redshift.**
   * **Our inputs.** We classify the whole 5-season SMP light curve. Real Track-A curves have a median span of 182 d, 47.5% are multi-season, and the median first epoch is **54 d before peak**.
   * **The Zenodo sims.** They were generated in a rest-frame window of only ≈ **[−18, +70] d**: 5th/95th percentiles of the first and last epoch are −18.2 and +69.7 d. At z < 0.2 that is observer-frame [−21, +82] d, and no sim has multiple seasons.
   * **What DES does.** DES classifies only epochs in **[−30, +100] d around a robust SNANA t₀** (M22 §3.1), i.e. inside its training-sim support.
   * **The fix, inference only.** Cropping real light curves to the training support, with the same 5-fold checkpoints and no retraining, lifts All-Spec AUC:
     * `M6_sim` **0.633 → 0.975**
     * `M5_sim` **0.689 → 0.978**
     * `M1_sim` 0.804 → 0.939
     * `M4_sim` 0.863 → 0.952
     * `GPPatch_sim` 0.975 → 0.987
     * `GPBiGRU_sim` 0.983 → 0.989
     * `GPResNet21_sim` 0.985 → 0.989
   * This closes **70–96% of the published gap to `PROB_SNN` for every phot-only model** (`GPPatch_sim_hostz` 52%, `M1_sim_hostz` 33%).
2. **The SSL Transformers "collapsed" because of ~20 days of pre-explosion baseline.** Extending the window start from −30 d to −50 d drops `M6_sim` from 0.970 to **0.661**. Adding the +100 → +250 d tail costs only 0.036. Masked-reconstruction pretraining memorised the simulated token support and density, so it is the *most* support-sensitive family. Once the input is in support, SSL helps: `M5_sim` 0.978 vs scratch `M4_sim` 0.952.
3. **After the support fix the remaining gap to `PROB_SNN` is small.**
   * Our best sim-only, phot-only models are the 3-arch GP blend (0.9893 / 0.9873 / Test 0.9869) and `GPBiGRU_sim` (0.9892 / 0.9868 / Test 0.9893), against `PROB_SNN` at 0.9900 / 0.9893 / 0.9837.
   * The paired-bootstrap ΔAUC CIs vs `PROB_SNN` include 0 for all three GP architectures and the blend (§1). On the Locked Test all of them are **above** `PROB_SNN` (point estimates +0.004 to +0.007).
   * The GP-patch **Transformer is within 0.0026 / 0.0018 of the CNN/RNN** once in support: 0.9866 / 0.9850.
4. **What is left** is concentrated in **bright, low-z (z < 0.2), high-S/N spectroscopic SNe Ia**. Zenodo sim Ia have median z 0.685 vs 0.331 for real spec-Ia, only 1.3% of them sit at z < 0.2 (real: 18%), and real spec-Ia are 0.53 dex brighter. This is a **spectroscopic-selection mismatch**, and class-independent brightness / z re-weighting of the training sims gives only small, setting-dependent gains (−0.007 … +0.010).
5. **Host redshift hurts our Zenodo models for three reasons, none of which is the network.**
   * Zenodo's z-driven host-z missingness: 45% of Ia vs 28% of CC lack a host-z, and P(Ia | missing) = 0.58 vs 0.40 otherwise.
   * Zenodo's extreme z-dependent class prior: P(Ia) is 0.16 at z < 0.2 and 0.74 at z > 0.8.
   * Unmodeled high-z AGN / SLSN, which a z-aware model accepts as Ia.

   Valid-z-only training, an explicit Hubble-residual feature and z matching push Ia-vs-CC to **0.9888** (= `PROB_SNN` 0.9893). All-Spec stays at 0.96–0.98 (≤ 0.981 for every host-z model) because high-z AGN / SLSN outrank some Ia once z is known: Ia-vs-SLSN AUC is 0.962 for `GPPatch_sim_hostz` vs 0.983 phot-only, and 0.48 for `M1_sim_hostz`. `PROB_SNN` avoids that in part because its `cosmo_quantile` normalization deliberately removes apparent brightness (M22 §3.3.1), and its TRAIN-SIM has an OzDES-like host-z efficiency (the 5YR PIP sims: 2–3% missing).
6. **The template catalog (SPCC vs V19 + 91bg/Iax, SALT2 vs SALT3, diffimg vs SMP noise) is *not* what limits our phot-only models.** At equal N = 8,050, Zenodo-trained GPResNet21 beats `PIP_D5YR_SIM_V2`-trained (0.9882 ± 0.0013 vs 0.9824 ± 0.0018). Realistic sims matter for the **host-z** model (+0.013 All-Spec with PIP).

---

## 1. Scoreboard: published vs. support-matched inference (same saved 5-fold checkpoints, no retraining)

All-Spec / Ia-vs-CC / Locked Test ROC-AUC (FN at τ = 0.5, N = 508).

| Model | Published (full multi-season LC) | DES-style `[-30, +100]` d window around PEAKMJD | z-aware sim-support window `[-18(1+z), +70(1+z)]` d | Δ All-Spec (z-aware − published) | gap to `PROB_SNN` after fix (All-Spec / Ia-vs-CC) |
|---|---|---|---|---|---|
| `M1_sim` SuperNNova BiGRU | 0.8044 / 0.7340 / 0.8441 (169) | 0.9079 / 0.8659 / 0.9130 (85) | 0.9386 / 0.9295 / 0.9221 (62) | **+0.1342** | −0.0514 / −0.0598 |
| `M1_sim_hostz` | 0.7662 / 0.8612 / 0.7884 (249) | 0.8145 / 0.9521 / 0.8753 (119) | 0.8406 / 0.9626 / 0.8983 (101) | +0.0744 | −0.1494 / −0.0267 |
| `M4_sim` scratch token TF + XGB | 0.8626 / 0.8337 / 0.8605 (144) | 0.9387 / 0.9267 / 0.9483 (66) | 0.9516 / 0.9612 / 0.9573 (68) | +0.0890 | −0.0384 / −0.0281 |
| `M5_sim` SSL token TF + linear | 0.6887 / 0.6595 / 0.6850 (257) | 0.9739 / 0.9673 / 0.9664 (66) | 0.9780 / 0.9781 / 0.9803 (45) | **+0.2893** | −0.0120 / −0.0112 |
| `M6_sim` SSL token TF + XGB | 0.6330 / 0.5993 / 0.6333 (242) | 0.9698 / 0.9638 / 0.9623 (71) | 0.9748 / 0.9784 / 0.9672 (54) | **+0.3418** | −0.0152 / −0.0109 |
| `GPResNet21_sim` | 0.9852 / 0.9805 / 0.9746 (29) | 0.9872 / 0.9832 / 0.9852 (26) | 0.9886 / 0.9860 / 0.9877 (25) | +0.0034 | −0.0014 / −0.0033 |
| `GPPatch_sim` (GP-patch Transformer) | 0.9750 / 0.9667 / 0.9639 (52) | 0.9855 / 0.9818 / 0.9828 (32) | 0.9866 / 0.9850 / 0.9861 (31) | **+0.0116** | −0.0034 / −0.0043 |
| `GPBiGRU_sim` | 0.9827 / 0.9762 / 0.9639 (34) | 0.9883 / 0.9844 / 0.9820 (27) | **0.9892 / 0.9868 / 0.9893 (25)** | +0.0065 | −0.0008 / −0.0025 |
| `M10_sim` 3-arch GP logit mean | 0.9828 / 0.9772 / 0.9680 (35) | 0.9882 / 0.9846 / 0.9844 (26) | **0.9893 / 0.9873 / 0.9869 (26)** | +0.0065 | −0.0007 / −0.0020 |
| `GPPatch_sim_hostz` | 0.9708 / 0.9710 / 0.9680 (58) | 0.9812 / 0.9835 / 0.9861 (40) | 0.9807 / 0.9861 / 0.9877 (36) | +0.0099 | −0.0093 / −0.0032 |
| **DES `PROB_SNN`** (with host-z; reference) | **0.9900 / 0.9893 / 0.9837 (16)** | – | – | – | – |

**Fraction of the published gap to `PROB_SNN` closed by the z-aware window:** M5 96%, M6 96%, GPBiGRU 89%, GPPatch 77%, M1 72%, GPResNet21 71%, M4 70%, GPPatch_hostz 52%, M1_hostz 33%.

**The z-aware window** uses each object's host spec-z (502/508 have one; the other 6 use [−20, +80] d) only to place the crop. That is a mild, flagged use of redshift for preprocessing. The DES-style `[-30, +100]` column uses no redshift. Both windows are centred on the header `PEAKMJD` (SNANA's peak estimate, which uses no label). Using our own label-free season anchor instead of `PEAKMJD` changes AUC by ≤ 0.001 (§7.1).

**Paired bootstrap** (2,000 stratified resamples) of ΔAUC vs `PROB_SNN` on the 506 objects with a finite `PROB_SNN`. See `docs/des_gap_investigation.json → paired_bootstrap` for every row.

| sim-only model (window) | Δ All-Spec vs `PROB_SNN` [95% CI] (n = 506) | Δ Ia-vs-CC [95% CI] (n = 434) | Δ Locked Test [95% CI] (n = 75) |
|---|---|---|---|
| `GPResNet21_sim` (published, full LC) | −0.0043 [−0.0125, +0.0032] | −0.0082 [−0.0207, +0.0032] | – |
| `GPPatch_sim` (published) | **−0.0147 [−0.0277, −0.0040]** | **−0.0223 [−0.0428, −0.0051]** | – |
| `GPBiGRU_sim` (published) | −0.0067 [−0.0155, +0.0011] | **−0.0123 [−0.0264, −0.0006]** | – |
| `M1_sim` (published) | **−0.1856 [−0.2334, −0.1426]** | **−0.2553 [−0.3242, −0.1893]** | – |
| `M6_sim` (published) | **−0.3582 [−0.4105, −0.3118]** | **−0.3912 [−0.4509, −0.3360]** | – |
| `GPPatch_sim` [−30, +100] | −0.0042 [−0.0109, +0.0024] | −0.0071 [−0.0168, +0.0015] | – |
| `GPBiGRU_sim` [−30, +100] | −0.0013 [−0.0067, +0.0039] | −0.0043 [−0.0113, +0.0025] | – |
| `M5_sim` [−30, +100] | **−0.0158 [−0.0281, −0.0052]** | **−0.0215 [−0.0382, −0.0067]** | – |
| `M6_sim` [−30, +100] | **−0.0197 [−0.0329, −0.0079]** | **−0.0250 [−0.0427, −0.0093]** | – |
| `GPResNet21_sim` z-aware | −0.0011 [−0.0077, +0.0054] | −0.0031 [−0.0117, +0.0058] | +0.0054 [−0.0134, +0.0284] |
| `GPPatch_sim` z-aware | −0.0030 [−0.0096, +0.0035] | −0.0039 [−0.0118, +0.0046] | +0.0038 [−0.0192, +0.0293] |
| `GPBiGRU_sim` z-aware | −0.0004 [−0.0057, +0.0050] | −0.0019 [−0.0082, +0.0047] | +0.0071 [−0.0075, +0.0276] |
| `M10_sim` 3-arch blend z-aware | −0.0004 [−0.0061, +0.0055] | −0.0015 [−0.0083, +0.0059] | +0.0046 [−0.0151, +0.0259] |
| `GPPatch_sim_hostz` z-aware | **−0.0091 [−0.0178, −0.0017]** | −0.0031 [−0.0112, +0.0052] | – |

Paired fix-vs-published deltas (same objects): `GPPatch_sim` z-aware **+0.0117 [+0.0038, +0.0221]** (Ia-vs-CC +0.0183 [+0.0049, +0.0343]); `GPBiGRU_sim` z-aware +0.0064 [+0.0009, +0.0134]; `GPResNet21_sim` z-aware +0.0035 [−0.0008, +0.0083]; `M6_sim` [−30, +100] **+0.3368 [+0.2918, +0.3830]**; `M5_sim` [−30, +100] +0.2852 [+0.2388, +0.3320]; `M1_sim` [−30, +100] +0.1035 [+0.0679, +0.1395]. Bold = CI excludes 0.

---

## 2. Ranked factors (largest → smallest measured ΔROC-AUC on real spectroscopic DES)

Each row is a controlled comparison, and the sign shows the effect of applying the fix. Separately trained single runs vary by about ±0.002–0.005 between seeds (catalog-swap seed sd = 0.0012–0.0053, and for the host-z small model 0.0111), so |Δ| < 0.005 from single runs is "within noise".

### (b) Preprocessing / windowing / host-z handling gaps (largest)

| rank | factor (fix applied) | model | Δ All-Spec | Δ Ia-vs-CC | evidence |
|---|---|---|---|---|---|
| b1 | Crop real LCs to the training-sim support (z-aware window) instead of feeding the full 5-season LC | `M6_sim` | **+0.342** | **+0.379** | A3 |
| b1 | ″ | `M5_sim` | +0.289 | +0.319 | A3 |
| b1 | ″ | `M1_sim` | +0.134 | +0.196 | A3 |
| b1 | ″ | `M4_sim` | +0.089 | +0.128 | A3 |
| b1 | ″ | `M1_sim_hostz` | +0.074 | +0.101 | A3 |
| b1 | ″ | `GPPatch_sim` | +0.0116 | +0.0183 | A3 |
| b1 | ″ | `GPPatch_sim_hostz` | +0.0099 | +0.0151 | A3 |
| b1 | ″ | `GPBiGRU_sim` | +0.0065 | +0.0106 | A3 |
| b1 | ″ | `GPResNet21_sim` | +0.0034 | +0.0055 | A3 |
| b1a | Component: pre-peak baseline epochs −50 … −30 d *present* (harm) | `M6_sim` / `M5_sim` / `M1_sim` / `GPPatch_sim` | −0.308 / −0.240 / −0.075 / −0.004 | −0.342 / −0.263 / −0.081 / −0.004 | A2 |
| b1b | Component: late epochs +100 … +250 d *present* (harm) | `M6_sim` / `M5_sim` / `M1_sim` / `GPPatch_sim` | −0.036 / −0.033 / −0.067 / −0.004 | −0.048 / −0.044 / −0.107 / −0.008 | A2 |
| b1c | Component: GP out-of-window RMS channel (ch 9) zeroed (sim-typical) only | `GPPatch_sim` / `GPBiGRU_sim` / `GPResNet21_sim` | +0.0075 / +0.0054 / +0.0027 | +0.0114 / +0.0084 / +0.0042 | A |
| b2 | Host-z: train on valid-host-z rows only (removes Zenodo's missing-not-at-random shortcut), GPPatch+z, 400k | GPPatch+z | +0.0005 (raw grid) / −0.0021 (windowed) | **+0.0122** / +0.0038 | D |
| b2 | Host-z: per-z-bin class balancing (kills the sim z-prior) on top of b2 | GPPatch+z | +0.0038 / −0.0012 | +0.0016 / −0.0032 | D |
| b2 | Host-z: SNN valid-only vs MNAR missingness (LSTM 4×64, windowed) | SNN+z | +0.0019 | −0.0063 | G |
| b3 | SuperNNova `cosmo` (per-LC max) vs `cosmo_quantile` normalization (our = M22 choice) | SNN GRU 2×32 | −0.032 (full LC) / −0.005 ([−30, +100]) | −0.053 / −0.014 | G |
| b4 | Time anchor: our label-free season anchor vs DES `PEAKMJD` | GP models | −0.0006 … −0.0009 | −0.0008 … −0.0012 | A |
| b5 | `PHOTFLAG` handling | – | 0 (equivalent: same bits 8…512 masked; sims never set them) | – | H3 |

### (a) Simulation-catalog gaps

| rank | factor | model | Δ All-Spec | Δ Ia-vs-CC | evidence |
|---|---|---|---|---|---|
| a0 | **Root cause of b1:** Zenodo's rest-frame generation window ≈ [−18, +70] d single-season, vs DES-SN5YR PIP [−40, +100] d and real multi-season SMP | all | (= b1) | (= b1) | H3c |
| a1 | Unmodeled contaminants (AGN, SLSN) for **host-z** models: All-Spec − Ia-vs-CC | `M1_sim_hostz`[win] / GPPatch+z+Δμ (8k, Zenodo) | −0.138 / −0.021 | – | H4b, F |
| a1 | ″ SuperNNova LSTM 4×64: + host-z (valid rows, z-balanced) vs no z, windowed | SNN | **−0.118** | +0.055 | G |
| a1′ | ″ for **phot-only** GP models after the window fix | `GPResNet21_sim`[win] | +0.004 (All-Spec ≥ Ia-vs-CC; Ia vs AGN AUC 0.994, vs SLSN 0.988) | – | H4b |
| a2 | Host-z realism (OzDES-like efficiency, V19 + peculiar Ia), equal N: PIP − Zenodo | GPPatch + z + Δμ (8k, 3 seeds) | **+0.0129** | −0.0013 | F |
| a3 | Spectroscopic selection: class-independent apparent-brightness matching of the training sims | GPResNet21 / GPPatch 400k e4, raw grid | +0.0036 / +0.0035 | +0.0088 / +0.0070 | C |
| a3 | ″ windowed grid | GPResNet21 / GPPatch 400k e4 | +0.0017 / +0.0042 | +0.0059 / +0.0066 | C |
| a3 | ″ GPPatch 400k e8, z-aware window | GPPatch | −0.0069 | −0.0030 | X |
| a4 | Redshift-distribution matching (class-independent) | GPPatch 400k e4 raw / windowed | +0.0052 / +0.0013 | +0.0098 / +0.0035 | C |
| a4 | ″ for the host-z+Δμ model | GPPatch+z+Δμ raw / windowed | +0.0047 / +0.0003 | +0.0045 / +0.0018 | D |
| a5 | Template / noise / cadence catalog swap at equal N (PIP − Zenodo), phot-only | GPResNet21 / GPPatch (8k, 3 seeds) | **−0.0058** / −0.0014 | −0.0055 / +0.0013 | F |

### (c) Transformer / GP architecture and training-budget gaps (smallest once inputs are in support)

| rank | factor | model | Δ All-Spec | Δ Ia-vs-CC | evidence |
|---|---|---|---|---|---|
| c1 | SuperNNova: M22 BiLSTM 4×64 + random-length truncation vs our BiGRU 2×32 (equal budget) | SNN 200k × 3 ep | +0.029 (full) / +0.030 (windowed) | +0.021 / +0.029 | G |
| c2 | Architecture deficit after the support fix (vs `GPBiGRU_sim`, z-aware window, 5-fold) | `M1_sim` / `M6_sim` / `M5_sim` / `GPPatch_sim` / `GPResNet21_sim` | −0.051 / −0.014 / −0.011 / −0.0026 / −0.0006 | −0.057 / −0.008 / −0.009 / −0.0018 / −0.0008 | A3 |
| c3 | Training budget 2 → 8 epochs | GPPatch 400k: windowed / raw grid | **+0.0094** / −0.0024 | +0.0080 / −0.0083 | E |
| c3 | ″ | GPResNet21 400k: windowed / raw grid | 0.0000 / −0.0031 | −0.0034 / −0.0084 | E |
| c4 | Late fusion + explicit Hubble-residual feature m_peak − μ(z) (GPPatch+z, valid rows) | GPPatch+z raw / windowed | −0.0014 / −0.0090 | **+0.0089** / −0.0022 | D |
| c5 | SSL pretraining vs scratch, *in support* | `M5_sim` (SSL + linear) vs `M4_sim` (scratch + XGB), z-aware window | +0.026 | +0.017 | A3 |

**Bottom line for the ranking.**

* **(b1) support matching is worth 0.003–0.34 AUC**, depending on how strongly a family reads the raw visit sequence: SSL token Transformer > SNN > scratch Transformer > GP-patch Transformer > GP-BiGRU > GP-CNN.
* **(a)** host-z realism and contaminants are worth ≈ 0.01–0.02 for host-z models, and selection matching ≤ 0.01.
* **(c)** budget and architecture are worth ≤ 0.01 for the GP family, and 0.03 for the SuperNNova recreation (≈ 0.01 for the token Transformers).

---

## 3. Upstream DES-SN5YR / SuperNNova pipeline vs ours (H1)

Sources: DES-SN5YR `7_PIPPIN_FILES/D5yr_analysis.yml` (CLASSIFICATION block), Pippin `classifiers/supernnova.py`, SuperNNova `conf.py` / `make_dataset.py` / `utils/data_utils.py` / `utils/training_utils.py` / `utils/experiment_settings.py` / `training/vanilla_rnn.py`, M22 (arXiv:2201.11142) and M24 (arXiv:2402.18690).

| item | upstream (official `PROB_SNN`) | ours (Zenodo pipeline) | verdict |
|---|---|---|---|
| Training sims | TRAIN-SIM ("TRAINDES_V19"): 4.5M generated, trimmed to **3.63M with 50% normal Ia / 50% non-Ia** (CC + SN1991bg + Iax). SALT2-JLA extended to UV/IR, G10 scatter; **V19 CC templates**; host library with mass/SFR rates; z 0.05–1.3; DES-5yr SIMLIB [M22 §3.2] | 1.98M SNN-2019 sims, 46% Ia. SALT2-JLA-B14 Ia; **SPCC NON1ASED** (IIP / IIn / IIL1 / IIL2 / Ib / Ic); no peculiar Ia / AGN / SLSN; DES_DIFFIMG.SIMLIB (SNANA v10_60d) | different (§5) |
| **Generation window** | 5YR PIP sims: `GENRANGE_TREST = [-40, +100]` (rest first/last epoch p5/p95 −43 / +97 d) | rest first/last epoch p5/p95 **−18.2 / +69.7 d**, median −15.9 / +52.5 d | **root cause** |
| **Observation window on data** | SNANA t₀ from "max flux in region of dense detections", then only epochs in **[−30, +100] d** are classified [M22 §3.1; SNN `photo_window_min/max` = −30 / +100] | whole 5-season LC. SNN: 64-step crop around the brightest step. Tokens: 80 epochs nearest the max-S/N epoch. GP: fit on [−150, +250] d around the max-flux S/N > 3 epoch, plus an out-of-window RMS channel | **missing (b1)** |
| Bad photometry | flagged epochs dropped (~6%) [M22]; SNN `phot_reject_list` = 8…512 | `PHOTFLAG & 1016 == 0` (same bits), 2.3% of Track-A epochs; sims set only bit 4096 | equivalent |
| Photometry | release `PROB_SNN` on SMP LCs (`3_CLASSIFICATION/README`); 5YR sims use an SMP-calibrated `FLUXERRMODEL` | real SMP vs Zenodo diffimg-like noise (sky-limited σ median 7.4 vs 9.0 real, 9.2 PIP) | different (minor at equal N, F) |
| Nightly pivot | epochs within **0.33 d** grouped, min-FLUXCALERR per band; missing band → 0 + one-hot of the 15 band combinations | **0.1 d**, min-FLUXCALERR; missing → 0 + 4 observed bits | minor |
| Normalization | **`cosmo_quantile`** (M22 §3.3.1, M24 §3; Pippin yml says `NORM: cosmo`, and SNN reports 99.33% accuracy for both): flux and err ÷ q99 of all entries incl. zero-filled bands | `cosmo_quantile` on observed entries | equivalent (b3) |
| Time feature | `delta_time`, global log-standardization | ln(Δt + 1e-5) standardized on fold-fit rows | equivalent |
| Redshift | `REDSHIFT: zspe` → raw `HOSTGAL_SPECZ`, `HOSTGAL_SPECZ_ERR` on every step (unnormalized; −9 if missing); sims carry an OzDES host-z efficiency (PIP: 2–3% missing) | M1: none. `_hostz`: (z, z_err, missing, 10·E(B−V)), 50% dropout. Zenodo host-z missing **45% Ia / 28% CC**. GP models fuse z **after pooling** (linear head) | different (b2, c4) |
| RNN | **BiLSTM 4 layers × 64**, dropout 0.05, mean pooling, output dropout [M22 §3.4.2; SNN default `layer_type=lstm`] | **BiGRU 2 × 32**, dropout 0.05, masked mean, no output dropout | different (c1) |
| Training | batch 1024 on 3.63M; lr 1e-3, non-cyclic; wd 1e-7; `nb_epoch` default 90; **random-length truncation** (`random_length=True`); 5-seed ensembles in M22 | batch 4096, lr 4e-3 cosine, wd 1e-4, **2 epochs (~770 steps per fold)**, no truncation augmentation, class-weighted CE, Platt calibration, 5-fold logit mean | different (c1) |
| Sample cuts | classified sample: ≥ 3 Real/Bogus detection nights, multi-season / AGN filter, host spec-z ∈ [0.05, 1.3], loose SALT2 sampling cuts [M22 §2.2–2.3] | all 508 Track-A objects (incl. 50 AGN, 19 SLSN, 2 M-stars, 1 TDE) | different evaluation population |

**On the Transformer- and GP-specific questions in the brief:**

* **Is s_peak stripped?** No. `gp_grid` channel 8 = log₁₀(s_peak) − 2 enters `make_21ch_gp_grid` as a global channel, so apparent brightness is visible to GPPatch / ResNet21 / BiGRU. The official SNN, by contrast, *deliberately removes* absolute flux (`cosmo_quantile`, "to avoid cosmological bias … avoid using distance information encoded in the apparent magnitudes", M22 §3.3.1). Its redshift gain therefore comes from z-conditioned colors and time-scales, not from a Hubble-diagram luminosity test.
* **Hubble residual.** With late fusion (ctx MLP after temporal pooling, then a linear head) the network can only add f(LC) + g(z). It cannot form m − μ(z). An explicit Δμ feature raises Ia-vs-CC by +0.009 (raw grid), but in Zenodo it is an almost perfect sim discriminator (sim ES AUC 0.9993 vs 0.9986) and transfers poorly to real DES: All-Spec −0.001 / −0.009 and more FNs. Luminosity is a fragile, sim-specific feature here.
* **(1 + z) time dilation of the observer-frame GP grid.** Not the failure mode. The residual FNs are at **low** z (z < 0.2), where dilation is smallest, not at high z. The z-aware window helps by matching the sims' rest-frame *support*, not by de-dilating.
* **The 2-epoch cap.** Yes for GPPatch, but only visible once inputs are in support: +0.009 windowed vs −0.002 raw for 2 → 8 epochs. The CNN does not benefit (0.000 / −0.003). More sim training increases reliance on sim-specific support features.
* **Peak-S/N anchor locking onto noise or the wrong season.** In 51/508 objects the GP t₀ is > 20 d from `PEAKMJD`. 40 of those are non-Ia (CC II, AGN, SLSN), and `GPResNet21_sim` rejects all 40 anyway; only 1 of the 11 Ia is an FN. Swapping our anchor for `PEAKMJD` changes AUC by ≤ 0.001 (A). This is not a material factor.
* **Does cropping throw away AGN variability?** No. After the [−30, +100] crop the phot-only GP models reject AGN *better* (`GPResNet21` Ia vs AGN AUC 0.992 → 0.994; `GPPatch` 0.989 → 0.993). The out-of-window channel was hurting real SNe Ia more than it helped against AGN, because sims almost never populate it (ch 9 = 0 for 58% of sims vs 1.4% of real objects).

---

## 4. What the official DES classifiers achieve on our 508 objects (H2)

| file | objects in Track A | composition | AUC computable? |
|---|---|---|---|
| `main/DES_classification.csv` `PROB_SNNTRAINV19_z_TRAINDES_V19` | 506 / 508 | 352 Ia + 154 non-Ia | yes (0.9900) |
| `tag_1_3/DES_classification.csv` (SCONE, SNIRF, SNN V19 / J17 / DESCC) | 243 | 241 Ia + 2 CC II (the HD sample) | no; efficiency only |
| `tag_1_3/DES_noredshift_classification_Moller2024.csv` (no-z SNN) | 320 | 319 Ia + 1 CC Ibc | no; the file *is* the no-z SNN > 0.5 sample (ensemble P ≥ 0.5017 in every row) |

Paired Ia efficiency (τ = 0.5) on the subsets where the official scores exist:

| subset | `PROB_SNN` (z) | SNN V19 | SCONE (z) | SNIRF | no-z SNN single | `GPResNet21_sim` (published → [−30, +100]) | `GPPatch_sim` (published → [−30, +100]) |
|---|---|---|---|---|---|---|---|
| HD (241 Ia) | 0.9917 (2 FN) | 0.9876 | **0.9627 (9 FN)** | 0.9793 | 1.000* | 0.9710 → **0.9917 (2 FN)** | 0.9004 → 0.9793 |
| M24 no-z sample (319 Ia) | 0.9842 (5 FN) | – | – | – | 0.9875* | 0.9404 → 0.9498 | 0.8809 → 0.9373 |

\* Biased upward: the no-z file is selected on its own ensemble score, and the HD sample is SALT-quality selected.

**Unbiased no-z vs with-z on real spectroscopic DES** (from M24 Table 3): the redshift-free SNN ensemble keeps **368 of 400** pre-processed spec-Ia at P > 0.5, i.e. **92.0%**. On our Track A, `PROB_SNN` with z keeps 336/352 = **95.5%**. Our support-matched sim-only GP models keep 91.0–92.7% ([−30, +100]: 32 / 27 / 26 FN for GPPatch / GPBiGRU / ResNet21) and 91.2–92.9% (z-aware: 31 / 25 / 25 FN). So **without redshift our models already match DES's own redshift-free SNN efficiency**, and host-z buys DES ≈ 3.5 points of Ia efficiency.

**SCONE** is the DES 2-D GP-heatmap CNN, closest in spirit to our GP-grid models, and is trained *with* z. On the HD subset it has 9 FN vs 2 for both `PROB_SNN` and our windowed sim-only `GPResNet21`.

---

## 5. Simulation domain gap: Zenodo 3265189 vs DES-SN5YR `PIP_D5YR_SIM_V2` vs real (H3)

Raw FITS, PHOTFLAG & 1016 == 0 epochs; medians unless noted. Zenodo: 2 Ia + 2 NONIa shards × 5,000 LCs. PIP: all 8,944. Real: Track A (507 matched in the release FITS).

| property | Zenodo 3265189 Ia / non-Ia | PIP_D5YR_SIM_V2 Ia / non-Ia | real Track A |
|---|---|---|---|
| Ia / CC model | SALT2.JLA-B14 / SPCC NON1ASED (7 subtypes) | SALT3.MODEL000 (P21 pops) / V19 CC + SNIax (130) + SN1991bg (100) | – |
| rest-frame window (first / last epoch p5–p95) | −18.2 / +69.7 d | −43.2 / +96.7 d | – |
| first epoch − PEAKMJD (obs.) | **−26.1 / −22.6 d** | −53.0 / −53.8 d | **−54.4 d** |
| … at z < 0.2 (median, p5) | **−17.6 (−21.4) d** | −38.9 (−48.4) d | – |
| last epoch − PEAKMJD (obs.) | +85.3 / +82.0 d | +81.9 / +78.9 d | +152.8 d |
| span; multi-season fraction | 109 / 102 d; 0% | 134 / 130 d; 0.2–0.7% | 182 d; **47.5%** |
| clean epochs | 60 / 60 | 85 / 84 | 100 |
| peak S/N | 12.5 / 11.5 | 10.7 / 8.4 | **44.0** (Ia 41.8) |
| log₁₀ peak FLUXCAL (S/N > 3) | 1.79 / 1.76 | 1.85 / 1.73 | **2.33** (Ia 2.31) |
| sky-limited FLUXCALERR (\|S/N\| < 2) | 7.4 / 6.8 | 9.2 / 8.6 | 9.0 |
| fraction of epochs with S/N < −3 (p95) | 0.019 / 0.047 | 0 / 0 | 0.022 (all-real 0.063) |
| PHOTFLAG bits used | 4096 only | 4096 only | 1, 2, 8, 32, 256, 512, 1024, 2048, 4096, 8192, 16384; 2.3% rejected |
| redshift (median); z < 0.2 fraction | **0.685 / 0.461**; 1.3% / 5.4% | 0.578 / 0.389; 3.3% / 13.3% | Ia **0.331**, CC II 0.139; 24.9% |
| host spec-z missing | **44.7% / 27.4%** | 2.9% / 1.9% | 1.2% |

**Cached model inputs** (200k random Zenodo rows vs Track A):

* **GP ch 8, log₁₀ s_peak − 2.** Sim Ia median −0.215 vs real Ia **+0.313**, i.e. **0.53 dex brighter**. More than 25% of real Ia are brighter than the sim-Ia 95th percentile.
* **GP ch 9 (out-of-window RMS).** Zero for 58% of sim Ia vs 1.4% of real Ia. In sims a non-zero ch 9 means CC (95th percentile 0.44 vs 0.25 for Ia); in real data it means "multi-season", which pushes real Ia toward CC.
* **GP posterior σ at peak.** Sim 0.084 vs real 0.039: real spec objects have about twice the relative S/N.
* **Zenodo z-dependent prior.** P(Ia) = 0.16 / 0.21 / 0.38 / 0.60 / 0.74 in z bins 0–0.2 / 0.2–0.4 / 0.4–0.6 / 0.6–0.8 / > 0.8. Real Track A has 70% Ia at z < 0.4.
* **Host-z missingness is z-driven, not class-driven.** At fixed z it is equal for Ia and CC (100%, 97%, 71/64%, 58/59%, 26/27% present). Because Ia sit at higher z, missing ⇒ Ia-ish: P(Ia | missing) = 0.58 vs 0.40.

---

## 6. Object-level forensics (H4)

### 6.1 Baseline (published predictions, τ = 0.5)

* `GPPatch_sim`'s 52 FNs are **bright, near, high-S/N, multi-season SNe Ia**.
  * Median peak S/N 82.6 vs 39.3 for true positives, z 0.22 vs 0.34, log₁₀ s_peak 2.62 vs 2.26.
  * Median out-of-window epoch fraction 0.48 vs 0.28.
  * FN rate 23/64 at z < 0.2 vs 4/85 at z 0.4–0.6; 27/95 at S/N > 80 vs 3/50 at S/N 10–20; 44/52 in shallow fields.
* Within real Ia, Spearman(logit, ·) for `GPPatch_sim`: z +0.38, peak S/N −0.34, log₁₀ s_peak −0.38, out-of-window fraction −0.41, n_seasons −0.33. For `GPResNet21_sim`: out-of-window fraction −0.47, n_seasons −0.39.
* FN overlap with `PROB_SNN`'s 16 FNs: 12 / 11 / 9 / 12 for GPPatch / GPResNet21 / M4 / M6. The extra FNs are ours alone.
* The stratified AUCs tell the same story. `GPPatch_sim` scores 0.9816 on single-season objects vs 0.9709 on ≥ 2 seasons. `PROB_SNN` scores 0.9915 vs 0.9882.

### 6.2 After the support fix ([−30, +100] d, same checkpoints)

| model | FN (∩ `PROB_SNN` FN) | FP | FN rate z < 0.2 | FN rate S/N > 80 | Ia vs CC II / Ibc / AGN / SLSN AUC |
|---|---|---|---|---|---|
| `PROB_SNN` | 16 | 3 (2 Ibc, 1 AGN) | 5/64 | 6/95 | 0.992 / 0.978 / 0.992 / 0.987 |
| `GPResNet21_sim` [win] | 26 (11) | 4 | 10/64 | 11/95 | 0.984 / 0.979 / 0.994 / 0.988 |
| `GPBiGRU_sim` [win] | 27 (11) | 5 | 9/64 | 11/95 | 0.987 / 0.976 / 0.994 / 0.990 |
| `GPPatch_sim` [win] | 32 (12) | 5 | 16/64 | 17/95 | 0.983 / 0.978 / 0.993 / 0.983 |
| `M5_sim` [win] | 66 (11) | 5 | 33/64 | 35/95 | 0.973 / 0.944 / 0.985 / 0.970 |
| `M1_sim_hostz` [win] | 119 (14) | **30 (15 AGN, 12 SLSN)** | **54/64** | 63/95 | 0.958 / 0.929 / **0.706 / 0.482** |

The remaining excess FNs are almost entirely **z < 0.2, S/N > 80** SNe Ia: the spectroscopic-selection and low-z support corner where Zenodo has 1.3% of its Ia. The z-aware window reduces them further: 25 FN for ResNet21 and BiGRU, 31 for GPPatch, 45 for M5.

---

## 7. Controlled ablations (H5): what each fix buys

### 7.1 Inference-only window scan (saved 5-fold checkpoints; All-Spec / Ia-vs-CC)

| window (d around `PEAKMJD`) | GPResNet21 | GPPatch | GPBiGRU | M4 | M5 | M6 | M1 | M1_hostz |
|---|---|---|---|---|---|---|---|---|
| [−20, +100] | 0.987 / 0.983 | 0.985 / 0.982 | 0.986 / 0.983 | 0.952 / 0.948 | 0.975 / 0.970 | 0.973 / 0.969 | 0.924 / 0.886 | 0.824 / 0.959 |
| [−30, +70] | 0.988 / 0.985 | 0.986 / 0.983 | 0.989 / 0.987 | 0.954 / 0.961 | 0.977 / 0.976 | 0.972 / 0.973 | 0.930 / 0.909 | 0.805 / 0.956 |
| **[−30, +100] (DES)** | 0.987 / 0.983 | 0.986 / 0.982 | 0.988 / 0.984 | 0.939 / 0.927 | 0.974 / 0.967 | 0.970 / 0.964 | 0.908 / 0.866 | 0.815 / 0.952 |
| [−30, +130] | 0.987 / 0.983 | 0.984 / 0.978 | 0.987 / 0.983 | 0.910 / 0.883 | 0.956 / 0.941 | 0.948 / 0.930 | 0.870 / 0.803 | 0.813 / 0.943 |
| [−30, +250] | 0.985 / 0.980 | 0.981 / 0.974 | 0.985 / 0.979 | 0.900 / 0.870 | 0.941 / 0.923 | 0.934 / 0.915 | 0.841 / 0.759 | 0.814 / 0.938 |
| [−40, +100] | 0.988 / 0.985 | 0.983 / 0.980 | 0.988 / 0.984 | 0.919 / 0.906 | 0.851 / 0.828 | 0.818 / 0.788 | 0.875 / 0.829 | 0.779 / 0.921 |
| [−50, +100] | 0.987 / 0.984 | 0.982 / 0.977 | 0.987 / 0.983 | 0.895 / 0.882 | 0.734 / 0.705 | **0.661 / 0.622** | 0.833 / 0.785 | 0.750 / 0.886 |
| [−100, +250] | 0.985 / 0.980 | 0.975 / 0.967 | 0.983 / 0.977 | 0.857 / 0.831 | 0.683 / 0.651 | 0.578 / 0.537 | 0.759 / 0.678 | 0.744 / 0.830 |
| **z-aware [−18(1+z), +70(1+z)]** | **0.989 / 0.986** | **0.987 / 0.985** | **0.989 / 0.987** | 0.952 / 0.961 | **0.978 / 0.978** | **0.975 / 0.978** | **0.939 / 0.930** | 0.841 / 0.963 |
| full LC (published) | 0.985 / 0.981 | 0.975 / 0.967 | 0.983 / 0.976 | 0.863 / 0.834 | 0.689 / 0.659 | 0.633 / 0.599 | 0.804 / 0.734 | 0.766 / 0.861 |

GP-only extras (A): zeroing ch 9 on the full LC gives GPPatch 0.9825 / 0.9781, GPBiGRU 0.9881 / 0.9846 and ResNet21 0.9879 / 0.9847. A [−50, +130] window around our own label-free season anchor gives 0.9768 / 0.9858 (GPPatch / ResNet21), against 0.9777 / 0.9864 around `PEAKMJD`.

### 7.2 Training ablations (fold-0 split of Zenodo; single runs; All-Spec / Ia-vs-CC (FN / FP))

| run | n_fit | epochs | sim ES AUC | real, cached grid | real, [-30,+100] grid | real, z-aware window |
|---|---|---|---|---|---|---|
| C_patch_400k_e4_bright | 400,000 | 4 | 0.9903 | 0.9786 / 0.9750 (37/5) | 0.9846 / 0.9839 (36/4) | – |
| C_patch_400k_e4_random | 400,000 | 4 | 0.9943 | 0.9751 / 0.9680 (58/6) | 0.9804 / 0.9773 (46/6) | – |
| C_patch_400k_e4_zmatch | 400,000 | 4 | 0.9934 | 0.9803 / 0.9778 (29/7) | 0.9817 / 0.9808 (31/4) | – |
| C_resnet21_400k_e4_bright | 400,000 | 4 | 0.9923 | 0.9865 / 0.9840 (31/2) | 0.9864 / 0.9850 (33/1) | – |
| C_resnet21_400k_e4_random | 400,000 | 4 | 0.9951 | 0.9829 / 0.9752 (27/7) | 0.9847 / 0.9791 (33/6) | – |
| D_patch_hz_mnar | 400,000 | 4 | 0.9960 | 0.9684 / 0.9632 (63/8) | 0.9788 / 0.9801 (39/7) | – |
| D_patch_hz_valid | 400,000 | 4 | 0.9986 | 0.9689 / 0.9754 (55/9) | 0.9767 / 0.9839 (43/6) | – |
| D_patch_hz_valid_dmu | 400,000 | 4 | 0.9993 | 0.9675 / 0.9843 (78/3) | 0.9677 / 0.9817 (51/2) | – |
| D_patch_hz_valid_dmu_bright | 400,000 | 4 | 0.9989 | 0.9734 / 0.9864 (43/5) | 0.9697 / 0.9834 (34/4) | – |
| D_patch_hz_valid_dmu_zmatch | 400,000 | 4 | 0.9992 | 0.9722 / 0.9888 (41/5) | 0.9680 / 0.9835 (36/3) | – |
| D_patch_hz_valid_zbal | 400,000 | 4 | 0.9987 | 0.9727 / 0.9770 (44/8) | 0.9755 / 0.9807 (28/8) | 0.9766 / 0.9832 (33/5) |
| D_patch_hz_valid_zmatchbal | 400,000 | 4 | 0.9982 | 0.9612 / 0.9671 (65/6) | 0.9689 / 0.9771 (43/5) | 0.9685 / 0.9775 (41/3) |
| E_patch_400k_e2 | 400,000 | 2 | 0.9920 | 0.9709 / 0.9653 (31/10) | 0.9725 / 0.9691 (32/8) | – |
| E_patch_400k_e8 | 400,000 | 8 | 0.9952 | 0.9685 / 0.9570 (37/9) | 0.9819 / 0.9771 (28/6) | – |
| E_resnet21_400k_e2 | 400,000 | 2 | 0.9940 | 0.9854 / 0.9806 (22/6) | 0.9856 / 0.9818 (31/6) | – |
| E_resnet21_400k_e8 | 400,000 | 8 | 0.9958 | 0.9823 / 0.9722 (26/9) | 0.9856 / 0.9784 (29/5) | – |
| X_patch_400k_e8_bright | 400,000 | 8 | 0.9926 | 0.9786 / 0.9761 (32/7) | 0.9823 / 0.9811 (27/4) | 0.9777 / 0.9785 (30/3) |
| X_patch_400k_e8_random | 400,000 | 8 | 0.9952 | 0.9685 / 0.9570 (37/9) | 0.9819 / 0.9771 (28/6) | 0.9846 / 0.9815 (27/5) |
| X_patch_hz_valid_dmu_zmatch_e8 | 400,000 | 8 | 0.9993 | 0.9728 / 0.9861 (44/5) | 0.9700 / 0.9832 (37/2) | 0.9634 / 0.9815 (38/4) |

`E_patch_400k_e8` and `X_patch_400k_e8_random` are the same configuration and seed, and reproduce to all digits, which confirms the harness is deterministic.

### 7.3 Catalog swap at equal N (8,050 fit + 894 ES, identical 32% Ia mix, binary, 60 epochs; mean ± sd over 3 seeds)

| source / arch | n seeds | sim ES AUC | real All-Spec (cached grid) | real Ia-vs-CC (cached grid) | real All-Spec ([-30,+100]) | real Ia-vs-CC ([-30,+100]) | FN (cached) |
|---|---|---|---|---|---|---|---|
| PIP_D5YR_SIM_V2 / resnet21 | 3 | 0.9831 | 0.9824 ± 0.0018 | 0.9788 ± 0.0021 | 0.9787 ± 0.0014 | 0.9750 ± 0.0012 | 30 |
| PIP_D5YR_SIM_V2 / patch | 3 | 0.9805 | 0.9791 ± 0.0053 | 0.9786 ± 0.0033 | 0.9722 ± 0.0043 | 0.9736 ± 0.0017 | 28 |
| PIP_D5YR_SIM_V2 / patch_hz_dmu | 3 | 0.9877 | 0.9803 ± 0.0019 | 0.9875 ± 0.0005 | 0.9734 ± 0.0028 | 0.9825 ± 0.0006 | 29 |
| Zenodo 3265189 / resnet21 | 3 | 0.9917 | 0.9882 ± 0.0013 | 0.9843 ± 0.0012 | 0.9881 ± 0.0037 | 0.9853 ± 0.0054 | 20 |
| Zenodo 3265189 / patch | 3 | 0.9896 | 0.9805 ± 0.0035 | 0.9773 ± 0.0040 | 0.9797 ± 0.0019 | 0.9767 ± 0.0035 | 37 |
| Zenodo 3265189 / patch_hz_dmu | 3 | 0.9953 | 0.9674 ± 0.0111 | 0.9888 ± 0.0019 | 0.9652 ± 0.0077 | 0.9837 ± 0.0010 | 49 |

### 7.4 SuperNNova settings (Zenodo fold-0, 200k rows, 3 epochs, batch 1024)

| run | sim ES AUC | full LC | [-30,+100] | z-aware window |
|---|---|---|---|---|
| G0_cq_gru2x32 | 0.9282 | 0.8463 / 0.8083 (216/15) | 0.8934 / 0.8663 (120/16) | 0.9101 / 0.8831 (99/15) |
| G1_cosmo_gru2x32 | 0.9230 | 0.8142 / 0.7556 (167/18) | 0.8883 / 0.8520 (108/20) | 0.9047 / 0.8778 (97/15) |
| G3_cq_lstm4x64_randlen | 0.9457 | 0.8748 / 0.8295 (184/11) | 0.9233 / 0.8954 (98/9) | 0.9275 / 0.8934 (97/12) |
| G4_cq_lstm4x64_randlen_hostz_mnar | 0.9764 | 0.8277 / 0.9060 (199/11) | 0.8476 / 0.9378 (128/26) | 0.8677 / 0.9459 (116/23) |
| G5_cq_lstm4x64_randlen_hostz_valid | 0.9906 | 0.7968 / 0.8656 (194/17) | 0.8495 / 0.9315 (114/23) | 0.8737 / 0.9453 (104/23) |
| G6_cq_lstm4x64_randlen_hostz_valid_zmatch | 0.9845 | 0.7628 / 0.9175 (218/22) | 0.7717 / 0.9460 (130/37) | 0.7901 / 0.9518 (116/34) |
| G8_cq_lstm4x64_randlen_hostz_valid_zbal | 0.9867 | 0.7928 / 0.9292 (184/24) | 0.8058 / 0.9503 (99/32) | 0.8210 / 0.9544 (82/31) |

These runs are far below the upstream budget: sim ES AUC 0.93–0.99 vs ≥ 0.98 for M22's 3.6M × many epochs. Read them as equal-budget *directions*. The architecture gain (+0.03, c1) and the host-z failure mode on All-Spec (AGN / SLSN FPs, a1) are robust across all three evaluation windows.

---

## 8. Recommendations: making a sim-trained Transformer match or beat `PROB_SNN` (≥ 0.990)

Measured headroom: the support fix alone puts the 3-arch GP blend at 0.9893, `GPBiGRU_sim` at 0.9892 and the GP-patch Transformer at 0.9866 (all sim-only, no redshift in the network).

1. **Match the training support. This is mandatory and the cheapest win.** Pick either option:
   * **Preprocessing (what DES does).** Classify only epochs inside the training sims' generation window, around a robust dense-detection t₀:
     * Zenodo 3265189 sims: the z-aware `[-18(1+z), +70(1+z)]` d window. If no z is available, use the DES `[-30, +100]` (or `[-30, +70]`) window.
     * TRAIN-SIM-like sims: `[-30, +100]` d.

     Make it a single `support_window()` step applied before `snn_steps`, `tf_tokens` and `gp_grid`.
   * **Training-side.** Train on sims whose generation window covers real data (PIP-style `GENRANGE_TREST = [-40, +100]`, ideally with simulated pre- and post-season noise epochs). Add SNN-style random-length *and* random-start window augmentation, and pre-explosion noise-epoch injection, so the encoder is support-invariant. For masked SSL pretraining this is essential: the SSL encoder is the most support-sensitive component.
2. **Remove or re-define sim-absent features.** Drop the GP out-of-window RMS channel (ch 9), or compute it identically on single-season sims and real data. It is worth +0.0075 for GPPatch even without a crop.
3. **Train the GP-patch Transformer longer, but only after (1).** 2 → 8 epochs gives +0.009 on in-support inputs (and is harmful otherwise). Then ensemble it with the CNN and BiGRU: the 3-arch logit mean is 0.9893 / 0.9873 / Test 0.9869.
4. **Host-z done right, for the des_matched regime.**
   1. Train only on valid-host-z rows, with class-independent z dropout. This removes Zenodo's MNAR shortcut: +0.012 Ia-vs-CC.
   2. Neutralize the sim's z-dependent class prior (per-z-bin class balance, or a realistic rate prior). The measured effect is small (±0.004), so do not rely on this alone.
   3. Use early fusion or an explicit Δμ only with realistic CC luminosity functions (V19 / Li11-revised). Otherwise prefer the DES choice of a brightness-free `cosmo_quantile` input plus z.
   4. Add AGN / SLSN / TDE simulations, or an explicit multi-season / OOD gate, before trusting All-Spec. Contaminants cost host-z models 0.02–0.14 All-Spec.
   5. For the host-z model, prefer DES-SN5YR-like sims with an OzDES host-z efficiency (PIP vs Zenodo at equal N: +0.013 All-Spec).
5. **Model the spectroscopic selection when the target is the spec sample.** Use a SNANA `SEARCHEFF_SPEC` efficiency, or a class-independent brightness / z re-weighting (All-Spec +0.000 to +0.010 in 6 of 7 grid/budget settings, −0.007 in one). Also add more low-z (z < 0.2) training Ia, where Zenodo has 1.3% of its Ia and where the residual FNs live.
6. **Bring the SuperNNova recreation to the M22 configuration** (BiLSTM 4×64, random-length truncation, batch 1024, many epochs, 5-seed ensemble): +0.03 AUC at equal budget. Keep `cosmo_quantile`.

---

## 9. Caveats

* Inference-only ablations reuse the published 5-fold checkpoints (5-fold logit mean, per-fold Platt). Training ablations are single-fold and mostly single-seed (catalog swap: 3 seeds), so treat |Δ| ≲ 0.005 as noise.
* The z-aware window uses host spec-z (502/508) only for cropping; the DES `[-30, +100]` window uses none. Both are centred on SNANA's `PEAKMJD` from the release header, which uses no labels. Replacing it with our own season anchor changes AUC by ≤ 0.001.
* The `bright` / `zmatch` training runs use the **unlabeled** Track-A brightness / host-z histogram to define a class-independent selection weight. That is an explicit, flagged unsupervised covariate-shift correction; no labels are used.
* N = 508 / 436 / 76. A ΔAUC of 0.003 is ≈ 1–3 objects. The paired bootstrap CIs in §1 are the honest error bars.
* `PIP_D5YR_SIM_V2` is a single 8,944-object data-like realization, not the official 3.63M TRAIN-SIM. The Zenodo record `12720778` (`DES-SN5YR-1.2.zip`) central directory was not inspected: the upstream GitHub tree already lists `1_SIMULATIONS/` (now `PIP_D5YR_DOV_SIM_NOMINAL_DATADESSIM_{IA,CC}-0001…0025`, i.e. Dovekie-recalibrated versions), and the shards on disk sufficed.
* The official release scores the SMP light curves, but M22's published sample used diffimg photometry; the model is the same TRAINDES_V19 SNN.

---

## 10. Reproduction

Scratch code and per-experiment JSON live in `artifacts/des_gap_investigation/` (gitignored). Nothing under `data/processed/*`, `splits.json`, `artifacts/zenodo_3265189/preds/*` or `docs/zenodo_3265189_*` was modified.

```bash
cd artifacts/des_gap_investigation
../../.venv/bin/python h2_official_des.py && ../../.venv/bin/python h2b_subsets.py      # H2
../../.venv/bin/python h3_domain_stats.py && ../../.venv/bin/python h3b_raw_compare.py && ../../.venv/bin/python h3c_support_vs_z.py   # H3
../../.venv/bin/python h4_forensics.py                                                  # H4 (baseline)
../../.venv/bin/python expA_gp_inference.py && ../../.venv/bin/python expB_seq_inference.py   # A, B (inference-only)
../../.venv/bin/python h4b_postfix_forensics.py                                         # H4 (after the fix)
../../.venv/bin/python expA2_windows.py && ../../.venv/bin/python expA3_restwin.py && ../../.venv/bin/python expA3_save_grid.py
DGI_VRAM_FRAC=0.12 ../../.venv/bin/python expT_train.py --exp "E_*" "C_*" "D_*" "F_*" "X_*"   # C, D, E, F, X
DGI_VRAM_FRAC=0.10 ../../.venv/bin/python expG_snn.py                                    # G
../../.venv/bin/python ranking.py && ../../.venv/bin/python aggregate.py && ../../.venv/bin/python tables.py
```

Runtime ≈ 35 min on an RTX 3080 at ≤ 2.5 GB VRAM in total.
