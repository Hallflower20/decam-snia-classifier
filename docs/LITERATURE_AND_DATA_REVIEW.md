# Literature Review & DECam / DES-SN5YR Data Discovery

**Project:** `decam-snia-classifier`  
**Scope:** Foundational photometric SN Ia classification literature (SuperNNova, Masked Light-Curve Transformers, GBDT Hybrids), official DES-SN5YR / DES-Dovekie data products, exact public data access mechanics, DECam instrumental/photometric caveats (from read-only inspection of `../DECAM_FOLLOWUP_COSMOLOGY`), and label taxonomy design (`0 = Non-SN Ia`, `1 = Photometric SN Ia`, `2 = Spectroscopic SN Ia`).

---

## 1. SuperNNova Literature & Methodology

### 1.1 Foundational & DES-5YR Papers
1. **Möller & de Boissière (2020)**, *"SuperNNova: an open-source framework for Bayesian, neural network-based supernova classification"*, *MNRAS*, 491(3), 4277–4293 ([arXiv:1901.06384](https://arxiv.org/abs/1901.06384); codebase: `supernnova/SuperNNova`).
   - Introduces end-to-end photometric transient classification directly from multi-band flux time series using bidirectional Recurrent Neural Networks (RNNs) and Bayesian Neural Networks (BNNs), avoiding hand-crafted feature extraction or parametric template fitting.
   - Achieves $>96.92 \pm 0.09\%$ accuracy on simulated full light curves without redshift and up to $99.55 \pm 0.06\%$ with host-galaxy redshift (photometric or spectroscopic), and $>86.4\%$ (no $z$) / $>93.5\%$ (with $z$) on partial early light curves up to 2 days before maximum light.
2. **Möller et al. (2022)**, *"The Dark Energy Survey 5-year photometrically identified Type Ia Supernovae"*, *MNRAS*, 514(4), 5159–5177 ([arXiv:2201.11142](https://arxiv.org/abs/2201.11142)).
   - Applies SuperNNova ensembles trained on realistic DES-SN5YR SNANA simulations (using host-galaxy spectroscopic redshifts) to the DES 5-year sample, identifying 1,863 SNe Ia and 1,484 cosmology-grade SNe Ia across $0.07 < z < 1.14$ (with simulation accuracies $>98\%$). Demonstrates BNN uncertainty estimates for flagging out-of-distribution (OOD) transients.
3. **Möller et al. (2024)**, *"The Dark Energy Survey 5-yr photometrically classified type Ia supernovae without host-galaxy redshifts"*, *MNRAS*, 533(2), 2073–2088 ([arXiv:2402.18690](https://arxiv.org/abs/2402.18690); repo: `anaismoller/DES5YR_SNeIa_nohost`).
   - Extends SuperNNova to **redshift-free, host-independent** classification using purely photometric light curves (single model and 5-model ensemble), extracting **2,298 high-quality SNe Ia** from DES-5YR—including **$>700$ events lacking host spectroscopic redshifts** (biased toward higher $z$, fainter hosts, bluer/broader light curves). Directly relevant to surveys like Rubin/LSST and archival DECam searches where host `z_spec` is unavailable for the vast majority of transients.

### 1.2 Input Feature Engineering (`supernnova/data/make_dataset.py`, `data_utils.py`)
SuperNNova converts irregular SNANA multi-band photometry into dense time-step sequences without interpolating across long seasonal gaps:
- **Raw time-series inputs:** `MJD`, calibrated flux `FLUXCAL`, uncertainty `FLUXCALERR`, and filter/passband `BAND` (`FLT`, e.g., `g, r, i, z`).
- **Temporal step feature (`delta_time` / $\Delta t$):** Computed as $\Delta t_i = \text{MJD}_i - \text{MJD}_{i-1}$ per light curve with $\Delta t_0 = 0$.
- **Near-simultaneous observation grouping (pivoting):** Observations within a short window ($\Delta t \le 0.1\text{ d}$, i.e., same night/visit) are grouped into a single time step (if a filter is observed multiple times in the same group, SuperNNova selects the measurement with the smallest `FLUXCALERR`). The table is pivoted into a wide per-step vector:
  $$x_t = \Big[\underbrace{\text{FLUXCAL}_{g,r,i,z}}_{\text{4 bands}},\; \underbrace{\text{FLUXCALERR}_{g,r,i,z}}_{\text{4 bands}},\; \Delta t_t,\; \text{one-hot}(\text{observed filter combo}_t),\; \text{static context}\Big]$$
- **Passband encoding:** Rather than only encoding a single filter ID per scalar measurement, the pivoted row records both per-filter flux/error slots (missing bands at step $t$ filled/carried forward or zeroed depending on mode) and a categorical/one-hot indicator of which filter subset was actually observed at time step $t$ (e.g., `g`, `gr`, `griz`).
- **Optional static / contextual metadata** (appended/repeated across time steps):
  - **Milky Way extinction:** `MWEBV` (Galactic $E(B-V)$ reddening along the line of sight).
  - **Host-galaxy redshift (optional):** `HOSTGAL_SPECZ`, `HOSTGAL_SPECZ_ERR`, `HOSTGAL_PHOTOZ`, `HOSTGAL_PHOTOZ_ERR`. SuperNNova also supports random redshift dropout during training (`-1` sentinel) so one model can classify objects with or without available host redshifts.

### 1.3 Normalization Schemes (`supernnova/utils/training_utils.py`)
Because calibrated fluxes span multiple orders of magnitude and include negative sky-noise excursions, normalization strongly affects both optimization stability and cosmological selection bias. SuperNNova implements five modes:

| Mode | Exact Mathematical Formulation | Physical Quantities Preserved / Removed | Primary Use Case |
|---|---|---|---|
| `none` | Raw `FLUXCAL`, `FLUXCALERR`, $\Delta t$ | Preserves all raw amplitude and noise scales | Debugging only; unstable gradients |
| `global` | Clip to $[x_{\min}, \infty)$; $x_{\log} = \ln(x - x_{\min} + 10^{-5})$; $x_{\text{norm}} = (x_{\log} - \mu_{\text{global}}) / \sigma_{\text{global}}$, sharing one $(x_{\min}, \mu, \sigma)$ across **all bands** for `FLUXCAL` and one across all bands for `FLUXCALERR` (with $x_{\min}$ clipped at $-2000$); same log-z-score for $\Delta t$ | Preserves **both** relative inter-band colors **and** absolute apparent brightness across the sample | General transient classification (default in Möller & de Boissière 2020; stabilizes training and slightly improves raw accuracy) |
| `perfilter` | Same offset log-standardization as `global`, but computes separate $(x_{\min,b}, \mu_b, \sigma_b)$ per passband $b$ | Compresses dynamic range per band, but **distorts inter-band flux ratios / colors** if band distributions differ | Ablation baseline |
| `cosmo` | Per light curve, divide **all** `FLUXCAL` and `FLUXCALERR` columns jointly by that light curve's single peak value across all filters: $\tilde{f}_{t,b} = f_{t,b} / \max_{t',b'}(f, \sigma_f)$ and $\tilde{\sigma}_{t,b} = \sigma_{t,b} / \max_{t',b'}(f, \sigma_f)$. Time $\Delta t$ still uses global log-standardization. | **Preserves** light-curve shape, inter-band color ratios, and per-epoch S/N; **removes absolute apparent peak flux** | **DES-SN5YR official cosmology classification** (`D5yr_analysis.yml`: `NORM: cosmo`). Prevents the classifier from exploiting apparent brightness–redshift correlations (Hubble residual shortcut) that would bias cosmological parameter inference |
| `cosmo_quantile` | Identical to `cosmo`, but divides by the **99th percentile** (`np.quantile(..., 0.99)`) of the light curve's flux/error array instead of `.max()` | Same cosmological invariance as `cosmo`, plus **robustness against single-epoch cosmic-ray or subtraction-artifact flux spikes** | Recommended `cosmo` variant on real uncleaned or difference-imaging DECam data |

> **Design implication for `decam-snia-classifier`:** Because `cosmo` / `cosmo_quantile` removes apparent magnitude information, a `cosmo`-normalized model relies purely on temporal morphology, color evolution, and S/N structure. Comparing `global` (or signed-$\operatorname{asinh}$ flux) against `cosmo_quantile` is an essential ablation: `global` can boost raw classification AUC when apparent brightness distinguishes luminous SNe Ia from fainter core-collapse SNe at known $z$, whereas `cosmo_quantile` tests redshift- and brightness-invariant physical shape classification.

### 1.4 Model Variants in SuperNNova
All three variants share a bidirectional recurrent backbone (default in `supernnova/conf.py`: 2 layers, `hidden_dim=32`, bidirectional GRU or LSTM, learning rate $10^{-3}$, batch size 128, sequence-mean pooling across valid time steps followed by a linear classification head):

1. **Baseline Deterministic Bidirectional RNN (`VanillaRNN`, GRU/LSTM):**
   - Standard PyTorch bidirectional GRU/LSTM with point-estimate weights and standard dropout (`dropout=0.05`) active **only** during training.
   - Fast and accurate on in-distribution simulated data, but suffers from **softmax overconfidence** (predicted probabilities concentrated near 0 and 1 even on misclassified or OOD transients) and yields no epistemic uncertainty.

2. **Variational Bayesian RNN — Bayes-by-Backprop (`BayesianRNN`, Blundell et al. 2015; Fortunato et al. 2017):**
   - Places a factorized diagonal Gaussian variational posterior $q(w \mid \theta) = \mathcal{N}(\mu, \sigma^2)$ over every weight and bias in the recurrent (`BayesGRU`/`BayesLSTM`) and output (`BayesLinear`) layers, parameterized by unconstrained $(\mu, \rho)$ with $\sigma = \operatorname{softplus}(\rho) + 10^{-5}$.
   - Uses the **reparameterization trick** $w = \mu + \epsilon \odot \sigma$, $\epsilon \sim \mathcal{N}(0, I)$, sampling a single weight realization per forward pass and **reusing it across all time steps** of the sequence (Fortunato et al. 2017) for temporal consistency.
   - Uses the **Blundell et al. (2015) scale-mixture Gaussian prior**:
     $$P(w) = \pi\,\mathcal{N}(0, \sigma_1^2) + (1 - \pi)\,\mathcal{N}(0, \sigma_2^2)$$
     with defaults $\log \sigma_1 = -1.0$ ($\sigma_1 \approx 0.368$), $\log \sigma_2 = -7.0$ ($\sigma_2 \approx 9.12 \times 10^{-4}$), and $\pi = 0.75$ in `conf.py` (spike-and-slab-like sparsity prior).
   - Trained by minimizing the negative **Evidence Lower Bound (ELBO)** per mini-batch (`training_utils.py:492-493`):
     $$\mathcal{L}_{\text{ELBO}}(\theta) = \mathcal{L}_{\text{CE}}\!\left(y, \hat{y}(x; w)\right) + \frac{\operatorname{KL}\!\left(q(w \mid \theta) \,\|\, P(w)\right)}{M \cdot B}$$
     where $M$ is the number of mini-batches per epoch, $B$ is the batch size, and the Monte Carlo KL estimate is $\log q(w \mid \theta) - \log P(w)$ evaluated with `logsumexp`.

3. **MC-Dropout Variational RNN (`VariationalRNN`, Gal & Ghahramani 2016; Merity et al. 2017):**
   - Approximates Bayesian variational inference over RNN weights using **variational (time-locked) dropout**:
     - `LockedDropout`: draws one Bernoulli mask $(1, B, D)$ per sequence and expands it identically across all time steps $t=1,\dots,L$, avoiding corruption of recurrent hidden memory.
     - `WeightDrop`: applies a persistent dropout mask to recurrent hidden-to-hidden weight matrices (`weight_hh_l*`) for the duration of a forward pass.
   - Keeps dropout **enabled at inference time** (`mean_field_inference=False`) across $T$ stochastic forward passes (default $T=50$ in SuperNNova) to approximate the posterior predictive distribution.
   - Substantially easier to tune and faster to train than full Bayes-by-Backprop while still providing calibrated probabilities and epistemic uncertainty.

### 1.5 Evaluation Metrics & Uncertainty Diagnostics
Cosmological photometric classifiers require evaluation far beyond raw accuracy:
- **Purity (Precision) & Efficiency (Recall):**
  $$\text{Purity} = \frac{\text{TP}}{\text{TP} + \text{FP}}, \qquad \text{Efficiency} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
  In DES-SN5YR cosmology, core-collapse contamination (low purity) directly biases the Hubble diagram, so analyses track purity at fixed efficiency (e.g., purity at 90–95% efficiency) and contamination fraction as a function of redshift $z$.
- **ROC-AUC & PR-AUC:** Threshold-free discrimination; **PR-AUC** (average precision) is especially informative under severe class imbalance (e.g., realistic survey rates where non-Ia transients and AGN outnumber SNe Ia).
- **Probability Calibration:** Reliability diagrams (binned mean predicted probability vs. empirical fraction of positives), **Expected Calibration Error (ECE)**, and **Brier score** / negative log-likelihood (NLL). Well-calibrated probabilities $P_{\text{Ia}}$ are strictly required by downstream hierarchical Bayesian cosmology frameworks like BEAMS / BBC (Kunz et al. 2007; Kessler & Scolnic 2017; Vincenzi et al. 2024).
- **Predictive Entropy & Epistemic Uncertainty on OOD Transients:** Given $T$ posterior samples $\{p^{(t)}\}_{t=1}^T$ and predictive mean $\bar{p} = \frac{1}{T}\sum_t p^{(t)}$:
  - Total predictive entropy: $H(\bar{p}) = -\sum_c \bar{p}_c \log \bar{p}_c$
  - Epistemic uncertainty (Mutual Information / BALD score): $\text{MI} = H(\bar{p}) - \frac{1}{T}\sum_{t=1}^T H(p^{(t)})$
  - Posterior standard deviation: $\sigma_p = \operatorname{std}_t(p_{\text{Ia}}^{(t)})$
  - On out-of-distribution objects (e.g., AGN, TDEs, SLSNe, M-dwarf flares, artifacts, or shuffled/corrupted light curves), Bayesian models should exhibit markedly higher predictive entropy and MI than on in-distribution SNe Ia/CC, enabling automated OOD flagging.

---

## 2. Official DES-SN5YR & DES-Dovekie Data Release Papers and Products

### 2.1 Core Publications
1. **Sánchez et al. (2024)**, *"Light Curve and Ancillary Data Release for the Full Dark Energy Survey Supernova Program"*, *ApJ*, 975, 5 ([arXiv:2406.05046](https://arxiv.org/abs/2406.05046)).
   - Official data release of **19,706 Scene Modelling Photometry (SMP)** multi-band ($g, r, i, z$) light curves spanning all five DES-SN seasons (2013–2018) across the 10 DES-SN fields (8 shallow fields: C1, C2, E1, E2, S1, S2, X1, X2; 2 deep fields: C3, X3).
   - **Production pipeline:** Starting from $>31,000$ transient candidates discovered by the real-time Difference Imaging search pipeline (`DiffImg`, Kessler et al. 2015, with `autoScan` artifact rejection, Goldstein et al. 2015), DES re-measured single-season transient candidates using **Scene Modelling Photometry** (Brout et al. 2019a, ApJ 874, 106). SMP forward-models un-resampled single-exposure image stamps ($30\times 30$ px, $13$ px radius) per band as a static pixel-grid host galaxy plus a time-varying point source convolved with each exposure's PSFEx model, fixing SN flux to zero on reference epochs ($<-40\text{ d}$ or $>+300\text{ d}$ from DiffImg peak), solving one SN position per band, and inverse-variance combining same-night exposure fluxes.
   - **Ancillary updates from 3YR to 5YR:** Final Cut image reprocessing, Y3A2/Y6 FGCM calibration, forced tertiary-star positions with proper motions (eliminating 1–2 mmag bias), Bernstein et al. (2017) astrometric focal-plane model, error scaling derived from no-light epochs vs. host surface brightness (`DES-SN5YR_DES_FLUXERRMODEL_FAKE.DAT`), and differential chromatic refraction (DCR) + chromatic transmission correction tables (Lasker et al. 2019; Lee et al. 2023).
2. **Vincenzi et al. (2024)**, *"The Dark Energy Survey Supernova Program: Cosmological Analysis and Systematic Uncertainties"*, *ApJ*, 975, 86 ([arXiv:2401.02945](https://arxiv.org/abs/2401.02945)).
   - Details photometric classification (`SuperNNova` nominal `PROB_SNNV19`, plus `SNNJ17`, `SNNDESCC`, `SCONE`, `SNIRF`), SALT3 light-curve fitting, BEAMS/BBC bias corrections and core-collapse contamination modeling (`PROBCC_BEAMS`), host-galaxy matching (`HOST_DDLR`, `HOST_LOGMASS`, Wiseman et al. 2020; Qu et al. 2024), and the full systematic covariance budget.
   - Yields **1,635** photometrically classified DES SNe Ia ($0.10 < z < 1.13$) + **194** external low-$z$ anchor SNe Ia = **1,829** SNe Ia on the Hubble diagram.
3. **DES Collaboration (2024)**, *"The Dark Energy Survey: Cosmology Results with ~1500 New High-redshift Type Ia Supernovae Using the Full 5-year Dataset"*, *ApJL*, 973, L14 ([arXiv:2401.02929](https://arxiv.org/abs/2401.02929)).
   - Headline DES-SN5YR cosmological constraints from the 1,829-SN sample.
4. **Popovic et al. (2025a, 2026 — DES-Dovekie)**, *"Dovekie"* cross-calibration ([arXiv:2506.05471](https://arxiv.org/abs/2506.05471)) and *"The Dark Energy Survey Supernova Program: A Reanalysis of Cosmology Results and Evidence for Evolving Dark Energy with an Updated Type Ia Supernova Calibration"*, *MNRAS* ([arXiv:2511.07517](https://arxiv.org/abs/2511.07517)).
   - Replaces Fragilistic AB offsets with Dovekie cross-calibration (PS1 aperture magnitudes, Gaia spectra, DA white dwarfs; DES offsets shift by up to 12 mmag in $r, i, z$), retrains `SALT3.DOVEKIE`, fixes a numerical approximation in the Milky Way Fitzpatrick (1999) color law, and updates the photometric-uncertainty systematic weighting ($0.3 \to 1/\sqrt{9}$).
   - **Important for our project:** DES-Dovekie does **not** re-run SMP on the raw DECam images—the underlying `DES-SN5YR_DES_PHOT.FITS.gz` light-curve fluxes are identical (byte-size 66,106,516 bytes on both GitHub `main` and Zenodo `v1.2`), though `HEAD` received two metadata updates (`2025-04` filter naming and `2025-12` host magnitudes), and the Hubble-diagram sample updates to **1,820** SNe (**1,623 DES** + 197 low-$z$).

### 2.2 `FLUXCAL`, Negative Sky-Noise Fluxes, and `PHOTFLAG`
- **Zero-point convention:** All SNANA/DES-SN5YR light curves store calibrated linear flux `FLUXCAL` and uncertainty `FLUXCALERR` at AB zero point **27.5**:
  $$m_{\text{AB}} = 27.5 - 2.5 \log_{10}(\text{FLUXCAL})$$
  Equivalently, $\text{FLUXCAL} = 10^{-0.4(m_{\text{AB}} - 27.5)}$. One flux unit corresponds to 17 mmag (1.6%) at 23 mag, 6.9 mmag (0.63%) at 22 mag, and 2.7 mmag (0.25%) at 21 mag.
- **Why bare $\log_{10}(\text{FLUXCAL})$ is invalid:** Before explosion, after fading, and on faint high-$z$ epochs, background-subtracted scene-model / difference-image fluxes fluctuate symmetrically around zero due to sky and host noise, producing **zero and negative `FLUXCAL` values**. Taking bare $\log_{10}$ either produces `NaN`/`-inf` or forces censoring/dropping of non-detections—destroying crucial **pre-explosion baseline and upper-limit information** (e.g., distinguishing a newly rising SN Ia from a persistent AGN or a broad SLSN).
  - **Proper handling options:**
    1. **Linear flux space with per-LC `cosmo_quantile` scaling** (SuperNNova DES-SN5YR standard): naturally accepts negative fluxes and preserves zero baseline.
    2. **Signed inverse hyperbolic sine (`asinh` / Luptitudes, Lupton et al. 1999):** $\tilde{f} = \operatorname{asinh}(f / s)$ (where $s$ is a softening scale, e.g., median flux error or fixed flux scale), which is linear near $f=0$ (smoothly handling negative sky noise) and logarithmic for $|f| \gg s$ (compressing multi-decade dynamic range).
    3. **Shifted log-standardization:** $\ln(f - f_{\min} + \epsilon)$ as in SuperNNova's `global` mode (requires careful clipping if test-set negative outliers fall below training $f_{\min}$).
- **`PHOTFLAG` bitmask:** In SNANA/DES photometry (`1J` 32-bit integer):
  - `0`: valid forced measurement, non-detection (below search detection threshold).
  - Bit `4096` ($2^{12}$): `PHOTFLAG_DETECT` — significant detection epoch in the search pipeline.
  - Bit `2048` ($2^{11}$) combined with `4096` $\rightarrow$ **`6144`**: first trigger epoch (satisfied survey discovery trigger + detection).
  - Rejection mask (`PHOTFLAG_MSKREJ`, SNANA/Pippin standard **`1016`** = bits 3–9: $8+16+32+64+128+256+512$, covering bad/saturated/failed-fit/artifact epochs): epochs with `(PHOTFLAG & 1016) != 0` should be inspected or masked as poor-quality photometry. Always filter out `FLUXCALERR <= 0`, non-finite fluxes, and pathological `|FLUXCAL| >= 1e6` (in `DECAM_FOLLOWUP_COSMOLOGY`, 17 of 1,771,170 DES epochs failed this sanity cut).

### 2.3 Empirical Spectroscopic `SNTYPE` Census (Reconciled `HEAD` vs. `DES-SN5YR_DES.README`)
Exact counts verified directly from `DES-SN5YR_DES_HEAD.FITS.gz` (`NEVT_ALL = 19,706`; empirical non-null `HOSTGAL_SPECZ = 8,201` vs. README `NEVT_HOSTGAL_SPECZ = 8,302`; `HOSTGAL_PHOTOZ = -999` for all `19,706` rows) and reconciled against `0_DATA/DES-SN5YR_DES/DES-SN5YR_DES.README` (`data/processed/dataset_summary.json`):

> **Empirical Reconciliation (`19,679 − 32 + 59 = 19,706`):** The printed `SNTYPE:` table in `DES-SN5YR_DES.README` sums to **19,679** (27 short of `NEVT_ALL = 19,706`) due to exactly two discrepancies:
> 1. `SNTYPE = 39` (`SNIbc`) has **7** empirical rows in `HEAD` (README prints `39`, diff `−32`).
> 2. `SNTYPE = 101` (`SNIa?`, probable spectroscopic SN Ia) has **59** empirical rows in `HEAD` (omitted from the README summary table, diff `+59`).
>
> Consequently, DES-SN5YR contains **508** primary Track A spectroscopic objects (**354** Spec Ia + **154** Spec Non-Ia [**129** strict + **25** uncertain `?`]) plus **60** ambiguous spectroscopic objects (**59** `SNIa?` + **1** `SNI`) and **19,138** untyped photometric light curves (**97.12%**).

| `SNTYPE` | String Label | Empirical `HEAD` Count | README Count | Category | Notes |
|---:|---|---:|---:|---|---|
| `0` | `NO_TYPE` | 19,138 | 19,138 | Unlabeled (photometric only) | **97.12%** of all DES-SN5YR SMP light curves |
| `1` | `SNIa` | 353 | 353 | **Spectroscopic SN Ia** (`label=2`) | Primary gold-standard positive class |
| `4` | `SNIa-pec` | 1 | 1 | **Spectroscopic SN Ia** (`label=2`) | Peculiar SN Ia (`is_peculiar_ia=True`); `normal_ia_only` sensitivity check excludes it |
| `5` | `SNI` | 1 | 1 | Ambiguous Type I (`is_ambiguous_spec`) | No H in spectrum (Ia vs. Ibc unknown) — **excluded from Track A truth** |
| `101` | `SNIa?` | **59** | *(unlisted)* | Ambiguous `SNIa?` (`is_ambiguous_spec`) | Probable Ia (`+59` vs. README) — **excluded from Track A truth**; scored as astrophysics diagnostic |
| `23` | `SNIIb` | 5 | 5 | Core-collapse — Strict Non-Ia (`label=0`) | `is_spec_non_ia_strict=True` |
| `29` | `SNII` | 44 | 44 | Core-collapse — Strict Non-Ia (`label=0`) | `is_spec_non_ia_strict=True` |
| `32` | `SNIb` | 1 | 1 | Core-collapse — Strict Non-Ia (`label=0`) | `is_spec_non_ia_strict=True` |
| `33` | `SNIc` | 4 | 4 | Core-collapse — Strict Non-Ia (`label=0`) | `is_spec_non_ia_strict=True` |
| `39` | `SNIbc` | **7** | 39 | Core-collapse — Strict Non-Ia (`label=0`) | `−32` vs. README; `is_spec_non_ia_strict=True` |
| `41` | `SLSN-I` | 15 | 15 | Superluminous SN — Strict Non-Ia (`label=0`) | High-value OOD / rare transient class |
| `66` | `SLSN-II` | 1 | 1 | Superluminous SN — Strict Non-Ia (`label=0`) | |
| `80` | `AGN` | 49 | 49 | Non-SN Transient — Strict Non-Ia (`label=0`) | Major photometric contaminant; `PRIVATE(AGN_SCAN)` also in HEAD |
| `81` | `TDE` | 1 | 1 | Non-SN Transient — Strict Non-Ia (`label=0`) | Tidal disruption event (OOD) |
| `82` | `M-Star` | 2 | 2 | Non-SN Transient — Strict Non-Ia (`label=0`) | Galactic M-dwarf flare (OOD) |
| `122` | `SNIIn?` | 1 | 1 | Core-collapse? — Uncertain Non-Ia (`label=0`) | Uncertain (`?` = 100 + base code); `is_spec_non_ia_strict=False` |
| `129` | `SNII?` | 16 | 16 | Core-collapse? — Uncertain Non-Ia (`label=0`) | Uncertain spectroscopic typing (`is_spec_non_ia_strict=False`) |
| `139` | `SNIbc?` | 4 | 4 | Core-collapse? — Uncertain Non-Ia (`label=0`) | Uncertain spectroscopic typing (`is_spec_non_ia_strict=False`) |
| `141` | `SLSN-I?` | 3 | 3 | Superluminous SN? — Uncertain Non-Ia (`label=0`) | Uncertain spectroscopic typing (`is_spec_non_ia_strict=False`) |
| `180` | `AGN?` | 1 | 1 | Non-SN Transient? — Uncertain Non-Ia (`label=0`) | Uncertain spectroscopic typing (`is_spec_non_ia_strict=False`) |
| **Total** | | **19,706** | **19,679** | **568 typed (2.88%)** | **354 Spec Ia + 154 Spec Non-Ia (129 strict + 25 `?`) + 60 ambiguous (`59 SNIa?` + `1 SNI`)** |

### 2.4 Public `des-science/DES-SN5YR` Repository & Zenodo `12720778` Layout
**Critical Discovery — Version Divergence between GitHub `main` and Tag `1.3` / Zenodo `12720778`:**
The `des-science/DES-SN5YR` GitHub repository's `main` branch was updated in late 2025/2026 to host the **DES-Dovekie** reanalysis (Popovic et al. 2026), replacing several original Vincenzi et al. (2024) files. The original DES-SN5YR v1.2/1.3 release remains permanently archived at GitHub tag `1.3` (`e3493cb3b9`), tag `v1.2` (`95cf14c8e0`), and **Zenodo record `12720778`** (`DES-SN5YR-1.2.zip`, 1,534,568,826 bytes, MD5 `9019a6ddc569553bc323e9e1b68a55bf`, 888 zip members).

| Folder / File | GitHub `main` (DES-Dovekie) | GitHub Tag `1.3` & Zenodo `12720778` (`DES-SN5YR-1.2.zip`) | Key Schema / Columns Verified |
|---|---|---|---|
| `0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz` | **3,249,096 B** (updated 2025-04 filter names & 2025-12 host mags) | **2,929,622 B** (original 2024) | HDU 1 `Header`: **19,706 rows**, **99 columns** (`SNID`, `SNTYPE`, `NOBS`, `PTROBS_MIN`, `PTROBS_MAX`, `MWEBV`, `REDSHIFT_HELIO`, `REDSHIFT_FINAL`, `HOSTGAL_SPECZ`, `HOSTGAL_PHOTOZ`, `HOSTGAL_SB_FLUXCAL_{g,r,i,z}`, `PEAKMJD`, `MJD_TRIGGER`, `MJD_DETECT_{FIRST,LAST}`, `PRIVATE(AGN_SCAN)`, etc.) |
| `0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_PHOT.FITS.gz` | **66,106,516 B** | **66,106,516 B** (identical size) | HDU 1 `Photometry`: **1,798,736 rows**, **20 columns** (`MJD`, `BAND` [20A], `CCDNUM`, `IMGNUM`, `FIELD`, `PHOTFLAG`, `PHOTPROB`, `FLUXCAL`, `FLUXCALERR`, `PSF_SIG1/2`, `PSF_RATIO`, `SKY_SIG`, `SKY_SIG_T`, `RDNOISE`, `ZEROPT`, `ZEROPT_ERR`, `GAIN`, `XPIX`, `YPIX`) |
| `0_DATA/DES-SN5YR_DES/DES-SN5YR_DES.README` | 2,881 B (adds 2025-04 & 2025-12 changelog + AB offset note) | 2,387 B | Documents `NEVT_ALL=19706`, `NEVT_HOSTGAL_SPECZ=8302`, `SNTYPE` table, DCR+CHROM & FLUXERRMODEL notes |
| `1_SIMULATIONS/` | 25 DES-Dovekie mocks (`SNIa_SIMULATIONS`, `SNnonIa_SIMULATIONS`, SALT3.DOVEKIE + Vincenzi19 CC) | 25 DES-SN5YR mocks (`PIP_D5YR_SIM_V2_DATADESSIM_{IA,CC}-0001..0025`) | SNANA FITS with `SIM_TYPE_INDEX`, `SIM_MAGOBS`; ideal for optional simulation pretraining or OOD stress tests |
| `3_CLASSIFICATION/DES_classification.csv` | **266,032 B — 17,733 rows** (`SNID,PROB_SNNTRAINV19_z_TRAINDES_V19`); **2,833** have $P \ge 0.5$, **14,900** have $P < 0.5$ | **83,459 B — 1,635 rows** (`CID,CIDint,PROB_SCONE,PROB_SNIRFV19,PROB_SNNDESCC,PROB_SNNJ17,PROB_SNNV19`) | **Huge finding:** `main` gives SuperNNova probabilities for **17,733** DES SMP candidates (nearly the entire catalog!), whereas tag `1.3` only includes the 1,635 cosmology-cut SNe (but includes all 5 classifiers!) |
| `3_CLASSIFICATION/DES_noredshift_classification_Moller2024.csv` | **Absent on `main`** | **117,819 B — 3,547 rows** (`,CID,PROB_SNN_noz_singlemodel,PROB_SNN_noz_ensemble`) | Redshift-free SuperNNova probabilities from Möller et al. (2024) — must be fetched from tag `1.3` or Zenodo `12720778` |
| `4_DISTANCES_COVMAT/DES-SN5YR_HD+MetaData.csv` | **Absent on `main`** | **662,006 B — 1,829 rows** (1,635 DES `IDSURVEY=10` + 194 low-$z$) | Comma-separated CSV with SALT3 params, `PROB_SCONE`, `PROB_SNIRFV19`, `PROB_SNNDESCC`, `PROB_SNNJ17`, `PROB_SNNV19`, `PROBCC_BEAMS`, `MU` |
| `4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv` | **1,269,831 B — 1,820 rows** (1,623 DES `IDSURVEY=10` + 197 low-$z$) | **Absent on tag `1.3` / Zenodo `1.2`** | **Space-separated SNANA table** (`VARNAMES:` header + `SN:` row prefix!), includes `PROB_SCONE`, `PROB_SNIRFV19`, `PROB_SNNDESCC`, `PROB_SNNJ17`, `PROB_SNNV19`, `PROBCC_BEAMS`, `HOST_SBFLUXCAL_{g,i}`, `HOST_LOGMASS` |
| `6_DCR_CORRECTIONS/` | Present | Present (`DCRADJ_MAGCOR_v220929.csv`, `DCR_coord_table.csv`, `DCR_dictionary.csv`, etc.) | Per-epoch DCR coordinate & PSF-shape lookup tables (Lee et al. 2023) |

> **Upstream README Bug Note:** In tag `1.3`'s `3_CLASSIFICATION/README.md`, the text descriptions of `PROB_SNNDESCC` and `PROB_SNNJ17` are accidentally swapped (`PROB_SNNDESCC` is mislabeled "Jones et al 2017" and `PROB_SNNJ17` is mislabeled "DES data"). Cross-checking `7_PIPPIN_FILES/D5yr_analysis.yml` (lines 270–275) confirms the true mapping: `PROB_SNNDESCC` = SuperNNova trained on DES-CC templates, and `PROB_SNNJ17` = SuperNNova trained on Jones et al. (2017) templates.

---

## 3. Masked Transformer Pretraining & GBDT Hybrids for Irregular Astronomical Time Series

### 3.1 Key Literature
1. **ASTROMER** — Donoso-Oliva et al. (2023), *"ASTROMER: A transformer-based embedding for the representation of light curves"*, *A&A*, 670, A54 ([arXiv:2205.01677](https://arxiv.org/abs/2205.01677)).
   - Adapts BERT/RoBERTa-style self-supervised masked pretraining to irregular single-band astronomical light curves (pre-trained on millions of unlabeled MACHO light curves).
   - Injects continuous observation timestamps directly via sinusoidal **continuous-time positional encodings** (avoiding uniform-grid resampling) into multi-head self-attention encoder blocks.
   - Pretraining objective: randomly masks a fraction of photometric observations and minimizes masked reconstruction **RMSE / MSE** strictly over masked tokens:
     $$\mathcal{L}_{\text{masked}} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\sum_{l=1}^{L} m_{il}\left(x_{il} - \hat{x}_{il}\right)^2}$$
   - Downstream classifiers built on frozen or fine-tuned ASTROMER embeddings strongly outperform RNNs/LSTMs trained from scratch in **few-shot / label-scarce regimes** across surveys (MACHO, OGLE-III, ATLAS).
2. **ATAT (Astronomical Transformer for Time Series and Tabular Data)** — Cabrera-Vives et al. (2024), *A&A*, 689, A289 ([arXiv:2405.03078](https://arxiv.org/abs/2405.03078)).
   - Multimodal Transformer from the ALeRCE broker team, validated on multi-band irregular LSST/ELAsTiCC transient light curves.
   - Combines two specialized branches:
     1. **Light-Curve Transformer** with **Time Modulation (TM)** — a Fourier-based continuous-time modulation that injects exact per-band observation times $t_{j,b}$ directly into flux and flux-error token representations without forcing multi-band time-binning or imputation.
     2. **Tabular Transformer** with a **Quantile Feature Tokenizer (QFT)** for numeric/categorical metadata and engineered features.
   - Outperforms strong tree-based baselines (Balanced Hierarchical Random Forests on hundreds of engineered features) in macro F1 across dozens of transient/variable classes.
3. **RoBERTa / MAE-Style Pretraining for Multi-Band Irregular Transients & XGBoost (Chen & Guestrin 2016)** (KDD 2016, *"XGBoost: A Scalable Tree Boosting System"*):
   - **RoBERTa** (Liu et al. 2019) introduces dynamic per-epoch masking (changing masked positions each training epoch so a small corpus of ~19.7k unlabeled light curves yields vastly more distinct pretext tasks without overfitting) and drops Next-Sentence Prediction.
   - **MAE (Masked Autoencoders, He et al. 2022)** demonstrates high masking ratios (e.g., 25–50% or contiguous temporal span/band-drop masking) with an asymmetric encoder–decoder where the encoder only processes visible (or masked-token) observations and a lightweight decoder reconstructs masked `FLUXCAL` values weighted by inverse measurement variance ($1/\sigma^2$ or Huber/Gaussian NLL loss so high-noise epochs don't dominate gradients!).
   - **Gradient-Boosted Decision Trees (`XGBoost`)** remain uniquely strong on heterogeneous tabular astronomical features (summary colors, rise/decline rates, peak S/N, `MWEBV`, host `d_DLR`, host surface brightness, `PHOTFLAG` detection statistics), natively handle missing values (`NaN` for missing bands or missing host redshifts), resist overfitting on small spectroscopic datasets ($N = 508$ primary spectroscopic objects, $356$ in Train), and provide direct feature-importance / SHAP interpretability.

### 3.2 Why Masked Transformer Pretraining + XGBoost Is a Compelling Extension of SuperNNova
In real DECam/DES-SN5YR data, **97.12% of light curves (19,138 / 19,706) have no spectroscopic label (`SNTYPE = 0`)**, leaving only **508** primary spectroscopic objects (**354** spectroscopic SNe Ia [`353` `SNIa` + `1` `SNIa-pec`] and **154** spectroscopic non-Ia transients [`129` strict + `25` uncertain `?`]), plus **60** ambiguous spectra (`59` `SNIa?` + `1` `SNI`). Training a deep neural network from scratch strictly on the 356 Train spectroscopic light curves immediately overfits; conversely, training SuperNNova purely on SNANA simulations introduces **simulation-to-real domain shift** (unmodeled host-galaxy subtraction artifacts, AGN variability, DCR residuals, non-Gaussian flux errors, and imperfect core-collapse SED templates).

A **Masked Multi-Band Light-Curve Transformer + XGBoost Hybrid** directly solves this tension and addresses the core scientific questions typically raised in research/faculty reviews:

| Scientific / Methodological Challenge | SuperNNova Baseline Limitation | Masked Transformer + XGBoost Hybrid Solution |
|---|---|---|
| **Extreme spectroscopic label scarcity** (only 508 primary spec-typed real DECam transients; 356 in Train) | Must train on synthetic SNANA simulations (domain gap) or overfits on real spec-only data | **Inductive self-supervised pretraining** on **all valid Train real DECam light curves** (13,790 LCs: 12,373 SSL-train + 1,417 SSL-holdout, zero labels!) learns real DECam cadence, $griz$ color evolution, rise/decay physics, and real noise/artifact patterns before seeing a single label |
| **Irregular multi-band sampling & missing filters** | Pivots into fixed-width wide vectors per night; missing filters must be imputed/filled; sequential RNN bottleneck struggles over multi-season gaps | **Tokenized `(t, band, flux, flux_err)` sequence** with continuous-time Fourier/sinusoidal encoding (`ASTROMER`/`ATAT`-style); self-attention directly relates any two observations across bands and seasons without imputation |
| **Multimodal fusion (light curves + host/survey metadata)** | Repeats static scalars at every RNN timestep; awkward handling of missing host `z` or tabular summary statistics | **Hybrid representation:** concatenate frozen/fine-tuned Transformer pooled embeddings (`[CLS]` / attention-pooled latent vector) with physically interpretable light-curve & metadata features (rise/fall slopes, $g-r$/$r-i$/$i-z$ peak colors, pre-trigger baseline RMS, `MWEBV`, optional host features) into **XGBoost** (and/or an MLP/BNN head) |
| **Calibration, interpretability & OOD safety** | Vanilla RNN is overconfident; RNN latent states are opaque | **XGBoost + SHAP** gives direct physical interpretability (verifying the model uses Ia color/stretch physics rather than field/depth shortcuts), while **MC-Dropout / Bayesian RNN / Deep Ensembles** plus **Transformer reconstruction error** provide complementary epistemic uncertainty and OOD anomaly scores (flagging AGN, TDEs, SLSNe, M-stars) |
| **Fair benchmark & ablation rigor** | Comparing only one architecture makes it unclear whether gains come from architecture, SSL pretraining, or tabular features | Clean 4-way controlled comparison on identical splits & normalization: (1) Hand-crafted features + XGBoost, (2) SuperNNova Vanilla / MC-Dropout / Bayesian BiGRU, (3) Scratch vs. Masked-Pretrained Transformer, (4) Pretrained Transformer Embeddings + Tabular Features + XGBoost |

---

## 4. DECam / DES-SN5YR Exact Data Access, File Parsing & Instrumental Caveats

*(Synthesized strictly via read-only inspection of allowed documentation and utilities in `/home/hallflower/GitHub/DECAM_FOLLOWUP_COSMOLOGY` plus live inspection of `des-science/DES-SN5YR` and Zenodo `12720778`.)*

### 4.1 Exact Verified Download URLs & Access Patterns

#### A. Direct GitHub Raw URLs (`des-science/DES-SN5YR`)
1. **Light-curve FITS & README (latest `main`, includes 2025-04 `DES-g/r/i/z` band fix & 2025-12 host mag fix):**
   - `HEAD` (~3.25 MB): `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz`
   - `PHOT` (~66.11 MB): `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_PHOT.FITS.gz`
   - `README`: `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/0_DATA/DES-SN5YR_DES/DES-SN5YR_DES.README`
2. **Classification & Cosmology Metadata CSVs:**
   - **Full-catalog SuperNNova probabilities (`main`, 17,733 rows, `SNID,PROB_SNNTRAINV19_z_TRAINDES_V19`):**  
     `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/3_CLASSIFICATION/DES_classification.csv`
   - **DES-Dovekie Hubble-diagram metadata (`main`, 1,820 rows / 1,623 DES, space-separated `VARNAMES:`/`SN:` format, all 5 classifier probabilities):**  
     `https://raw.githubusercontent.com/des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/DES-Dovekie_Metadata.csv`
   - **Legacy DES-SN5YR 5-classifier cosmology probabilities (tag `1.3`, 1,635 rows):**  
     `https://raw.githubusercontent.com/des-science/DES-SN5YR/1.3/3_CLASSIFICATION/DES_classification.csv`
   - **Redshift-free Möller et al. (2024) SuperNNova probabilities (tag `1.3`, 3,547 rows — absent on `main`!):**  
     `https://raw.githubusercontent.com/des-science/DES-SN5YR/1.3/3_CLASSIFICATION/DES_noredshift_classification_Moller2024.csv`
   - **Legacy DES-SN5YR Hubble-diagram + metadata CSV (tag `1.3`, 1,829 rows / 1,635 DES, comma-separated):**  
     `https://raw.githubusercontent.com/des-science/DES-SN5YR/1.3/4_DISTANCES_COVMAT/DES-SN5YR_HD+MetaData.csv`

#### B. Zenodo Record `12720778` (`DES-SN5YR-1.2.zip`, 1.53 GB) via HTTP-Range Extraction
If fetching specific archived members (such as simulation mocks or frozen v1.2 artifacts) from Zenodo without downloading the entire 1,534,568,826-byte archive:
- **Direct archive URL:** `https://zenodo.org/api/records/12720778/files/DES-SN5YR-1.2.zip/content` (DOI: `10.5281/zenodo.12720778`, MD5: `9019a6ddc569553bc323e9e1b68a55bf`).
- **Critical User-Agent requirement:** As established in `../DECAM_FOLLOWUP_COSMOLOGY/scripts/des_correction_table_fetch.py`, requests to the Zenodo API/files endpoint MUST send a clean generic header such as `User-Agent: generic-client` (browser-spoofing `Mozilla/5.0` headers trigger HTTP `403` on Zenodo).
- **Seekable `HttpRangeFile` pattern:** Subclass `io.RawIOBase` using an initial `HEAD` request to obtain `Content-Length` and final redirect URL, then satisfy `zipfile.ZipFile` reads with `Range: bytes={pos}-{pos+n-1}` requests wrapped in `io.BufferedReader(..., buffer_size=1<<20)`. Reading the full central directory of all 888 members takes only **~206 KB** of HTTP traffic, after which individual members can be extracted and verified against CRC32 / SHA-256.

### 4.2 SNANA FITS Binary Table Parsing Rules & Traps
Verified from `0_DATA/README.md`, `DES-SN5YR_DES_{HEAD,PHOT}.FITS.gz` headers, and `../DECAM_FOLLOWUP_COSMOLOGY/scripts/des_sn_compare.py` (lines 64–160):
1. **`PTROBS_MIN` / `PTROBS_MAX` are 1-based inclusive pointers:**
   - For light curve $i$ in `HEAD`, its corresponding rows in `PHOT` (0-indexed Python/NumPy array) are strictly:
     ```python
     lc_phot = phot[ptrobs_min - 1 : ptrobs_max]
     ```
   - Verify `len(lc_phot) == NOBS` (or `ptrobs_max - ptrobs_min + 1 == NOBS`).
2. **`MJD == -777.0` sentinel boundary rows:**
   - SNANA writes a sentinel row with `MJD = -777.0` immediately after every light curve in `PHOT` to guard against pointer off-by-one bugs (`1,798,736` total rows in `PHOT` = ~1,779,030 real epochs + 19,706 sentinel rows).
   - Always assert no `-777.0` row leaks into a sliced light curve (`assert (lc_phot["MJD"] > 0).all()`), and drop `MJD == -777.0` if scanning `PHOT` globally.
3. **`BAND` string normalization:**
   - The `2025-04` update to `DES-SN5YR_DES_HEAD/PHOT.FITS.gz` changed `BAND` (`20A` fixed-width ASCII, right-padded with spaces!) from `'g', 'r', 'i', 'z'` to `'DES-g', 'DES-r', 'DES-i', 'DES-z'`.
   - Always `.strip()` decoded ASCII strings and normalize `'DES-g' -> 'g'`, `'DES-r' -> 'r'`, `'DES-i' -> 'i'`, `'DES-z' -> 'z'` (preserving exact passband identity while remaining backward-compatible with v1.2/simulation files).
4. **`SNID` formatting & joins:**
   - In `HEAD`, `SNID` is `16A` ASCII string (whitespace-padded, e.g. `'1246275         '`), whereas in `DES_classification.csv` / `DES-SN5YR_HD+MetaData.csv` it appears as integer `SNID` or `CID` / `CIDint`. Strip whitespace and cast consistently (e.g., `int(snid.strip())` for DES numeric IDs, or canonical stripped string ID) before joining across tables.
5. **Memory-safe streaming:**
   - Standard `astropy.io.fits` loads `PHOT` easily (~190 MB uncompressed for 1.8M rows), or use chunked binary-table `np.frombuffer` streaming with big-endian (`>`) to native (`=`) byte-order conversion (as in `des_sn_compare.py:89-155`) for zero-overhead column projection.

### 4.3 DECam `griz` Photometric & Instrumental Caveats (from `DECAM_FOLLOWUP_COSMOLOGY`)
Read-only inspection of `REVIEW_des_pipeline_literature_2026-11-21.md`, `README_des_cosmology_sample_export.md`, `REFERENCE_des_comparison_selections.md`, and `des_deep_downloads.md` reveals concrete DECam physical effects that directly affect photometric classification and future transfer from DES-SN5YR SMP light curves to general DECam difference-imaging pipelines:

1. **Scene Modelling Photometry (DES-SN5YR) vs. Difference Imaging (DiffImg / DECam archival pipelines):**
   - DES-SN5YR uses SMP on un-resampled single exposures (zero-flux window $<-40\text{ d}$ or $>+300\text{ d}$, per-band SN position, inverse-variance nightly flux average).
   - Archival DECam search/follow-up pipelines use image resampling, template coadds, difference imaging (SFFT/hotpants), and nightly pixel coadds. Key domain-shift effects between SMP and difference-imaging light curves include:
     - **Template light contamination & baseline offsets:** Seasonal templates can contain residual SN light or static baseline offsets ($\sim 0.5\text{–}4$ flux units, up to $\sim 20\text{–}30\text{ mmag}$ at 22 mag), shifting zero levels per season/band.
     - **Host surface-brightness anomalous scatter:** Both DiffImg and SMP show flux pull RMS rising to $3\text{–}5\times$ on bright host galaxies ($20\text{ mag/arcsec}^2$, strongest in $r, i, z$ and deep fields; minimal in $g$). DES inflates `FLUXCALERR` via an empirical surface-brightness error model (`DES-SN5YR_DES_FLUXERRMODEL_FAKE.DAT`), which means **a classifier trained only on nominal sky-noise errors will over-weight noisy bright-host epochs unless it learns from `FLUXCALERR` and/or host surface brightness**.
     - **Position-centring flux loss:** A fixed forced-photometry offset $\delta$ loses flux by $\exp(-\delta^2 / 4\sigma_{\text{PSF}}^2)$ (e.g., $11\text{–}15\%$ flux deficit at unrefined catalogue positions vs. refined centroids, median offset $0.32''$).
2. **Wavelength- & Band-Dependent Instrumental Effects (especially $g$ and $z$):**
   - **Differential Chromatic Refraction (DCR) & Lateral Color ($g, r$):** Displaces SN centroids relative to calibration stars by up to $0.05\text{–}0.10''$ in $g$ at high airmass or field edges (12–15 mmag per epoch if uncorrected) and alters PSF shape (Lee et al. 2023). Note that `DES-SN5YR_DES.README` states chromatic + DCR corrections are applied in the released FITS (`DES-SN5YR_DES_DCR+CHROM.DAT`), whereas Sánchez et al. (2024) §2.7 noted they were supplied as a separate table—a known documentation discrepancy; regardless, DCR scatter is $\sim 3\text{ mmag}$ rms, negligible for coarse classification shape unless a classifier overfits to mmag $g$-band residuals.
   - **Water vapor & fringing in $z$-band:** Atmospheric precipitable water vapor causes up to $\sim 6\text{–}10\text{ mmag}$ chromatic shifts in $z$, and baseline outliers occur $\sim 3\times$ more often in $z$ than in $g, r, i$.
   - **Brighter-fatter effect, tree rings ($\pm 20\text{ mmag}$), glowing CCD edges ($\pm 10\text{ mmag}$ within 40 px), bad CCDs/amps (CCD 31 S7 amp A 10% gain instability; CCD 61 dead), and pre-V4 CP amplifier nonlinearity:** On undithered DECam fields (all 10 DES-SN fields + COSMOS), static pixel-area errors act as a per-SN multiplicative scale factor.
   - **Calibration AB offsets (5–12 mmag across Y3/Y6/Fragilistic/Dovekie):** Note `DES-SN5YR_DES.README` explicitly states AB + Fragilistic offsets are **not** applied to the FITS `FLUXCAL` values.
3. **Actionable Implications for Classifier Design & Uncertainty Modeling:**
   - **Use `cosmo_quantile` (or robust per-LC scaling) and data augmentation:** Static per-SN multiplicative errors (tree rings, edge distortion, AB zeropoint shifts, position-offset scale loss) cancel completely under `cosmo_quantile` normalization. Adding mild per-band multiplicative jitter ($\sim 1\text{–}2\%$), small additive per-band baseline jitter, and random epoch/band dropout during training makes the classifier robust to transferring from DES-SN5YR SMP to difference-imaging DECam data!
   - **Never ignore `FLUXCALERR` or `PHOTFLAG`:** Because bright-host epochs and deep-vs-shallow fields have drastically different noise regimes (shallow vs. deep fields C3/X3 differ by $>1.5\text{ mag}$ in depth), `FLUXCALERR` (and S/N) must be first-class model inputs, and bad-photometry bits (`PHOTFLAG & 1016`) + seeing/outlier spikes must be filtered or explicitly flagged.
   - **Avoid field/depth shortcut leakage:** Deep fields (`C3`, `X3`) have higher cadence and deeper S/N (and higher high-$z$ SN Ia density) than shallow fields (`C1, C2, E1, E2, S1, S2, X1, X2`). **Do NOT pass `FIELD`, `RA`, `DEC`, `CCDNUM`, `XPIX`, `YPIX`, or `ZEROPT` as classifier input features**, and report metrics stratified by **shallow vs. deep fields** and **redshift / peak S/N bins** to verify the model is learning transient physics rather than survey footprint shortcuts!

---

## 5. Clean Label Taxonomy Mapping (`0`, `1`, `2`) & Anti-Leakage Protocol

To support our 3-class target taxonomy (`0 = Non-SN Ia`, `1 = Photometric SN Ia`, `2 = Spectroscopic SN Ia`) cleanly and scientifically without circular evaluation:

### 5.1 Exact Mapping from DES-SN5YR Public Tables (Empirical Verified Counts)

| Class ID | Class Name | Primary Source Rule (DES-SN5YR `HEAD` + `3_CLASSIFICATION` / `4_DISTANCES_COVMAT`) | Exact Empirical DES-SN5YR Counts | Edge Cases & Implemented Handling |
|---:|---|---|---:|---|
| **`2`** | **Spectroscopic SN Ia** | `SNTYPE in {1, 4}` in `DES-SN5YR_DES_HEAD.FITS.gz` (`353` `SNIa` + `1` `SNIa-pec`) | **354** | `is_peculiar_ia=True` flags `SNTYPE == 4` (`n=1`) so `normal_ia_only` sensitivity checks verify zero sensitivity. `SNTYPE in {5, 101}` (`1` `SNI` + `59` `SNIa?`, `n=60`) are flagged `is_ambiguous_spec=True` and **excluded from Track A spectroscopic truth** (with `SNIa?` scored separately as an astrophysics diagnostic) |
| **`1`** | **Photometric SN Ia** | `(SNTYPE == 0 OR is_ambiguous_spec)` **AND** `PROB_SNNTRAINV19_z_TRAINDES_V19 >= 0.5` in `main/DES_classification.csv` (`2,440` untyped + `54` ambiguous `SNIa?`/`SNI`). <br>• **Strict HD ablation (`label_hd_strict == 1`):** additionally requires membership in `DES-SN5YR_HD+MetaData.csv` (`1,635` DES) or `DES-Dovekie_Metadata.csv` (`1,623` DES) | **2,494** canonical (**1,337** under `label_hd_strict`) | Provenance (`label_source`, `prob_snn_main`, `prob_snn_v19`, `prob_snn_noz_ens`, `in_des_hd_*`) is stored on every row. Track B excludes `is_ambiguous_spec` from training so the `59` `SNIa?` objects remain a clean diagnostic |
| **`0`** | **Non-SN Ia** | **Two distinct strata (tracked separately via `is_spec_non_ia` and `is_spec_non_ia_strict`):** <br>• **Tier 0-Spec (Spectroscopic Non-Ia — `154` total):** `129` **strict** (`SNTYPE` $\in [20, 89]$: `61` CC + `16` SLSN + `49` AGN + `1` TDE + `2` M-Star) + `25` **uncertain `?`** (`SNTYPE` $\in [120, 189]$: `1` `SNIIn?`, `16` `SNII?`, `4` `SNIbc?`, `3` `SLSN-I?`, `1` `AGN?`). On the locked Test split (`n=76`: `53` Ia + `23` Non-Ia), `4` of the `23` negatives are uncertain `?` (`SNII?`/`SNIbc?`/`SLSN-I?`); `strict_non_ia` (`n=72`) is reported alongside primary Test metrics. <br>• **Tier 0-Phot (Photometric / Untyped Non-Ia — `16,704` total):** `14,728` untyped with `prob_snn_main < 0.5` + `1,970` untyped with missing `prob_snn_main` + `6` ambiguous (`is_ambiguous_spec`) with `< 0.5` or missing | **16,858** total (**154** spec [`129` strict + `25` `?`] + **16,704** phot/untyped/ambig) | Keep `spec_subtype` and `spec_subtype_group` (`CC_II`, `CC_Ibc`, `SLSN`, `AGN`, `TDE`, `M-Star`, `SNIa`, `SNIa-pec`, `SNIa_uncertain`, `SNI_ambig`, `Untyped`) for confusion matrices, sensitivity checks, and OOD entropy evaluation |

*(Empirical audit reconciliation verified in `data/processed/dataset_summary.json`: the README table sums to $19,679$, differing from `NEVT_ALL = 19,706` by $+27$ because `SNTYPE=39` (`SNIbc`) has `7` rows in `HEAD` vs. `39` in the README (`−32`) and `SNTYPE=101` (`SNIa?`) has `59` rows in `HEAD` omitted from the README (`+59`): $19,679 - 32 + 59 = 19,706$ with zero unmapped codes.)*

### 5.2 Critical Anti-Leakage & Evaluation Rules
1. **Never evaluate purely on `PROB_SNN`-derived labels without spectroscopic ground truth:** Class `1` (Photometric SN Ia) and Tier `0-Phot` labels originate from DES's own SuperNNova (`PROB_SNNTRAINV19_z_TRAINDES_V19`). Measuring accuracy against those labels alone tests **agreement with SuperNNova**, not physical truth.
2. **Primary Headline Evaluation = Spectroscopic Holdout (`is_spec_ia` vs. `is_spec_non_ia`):**
   - Stratify train/val/test splits cleanly by `SNID` (grouped by unique object, stratified jointly on `(label, is_spec_non_ia, field_tier)` into `70% / 15% / 15%` = `13,794 / 2,956 / 2,956` overall, yielding **Track A: `356 Train (248 Ia / 108 Non-Ia)`, `76 Val (53 Ia / 23 Non-Ia)`, `76 Test (53 Ia / 23 Non-Ia)`**).
   - Report **binary Ia vs. Non-Ia** metrics (`ROC-AUC`, `PR-AUC`, `Purity @ 90%/95% Efficiency`, `F1`, `ECE`, `Brier`) strictly on the **held-out spectroscopic test set** (`n=76`, alongside the `strict_non_ia` `n=72` subset excluding the `4` uncertain `?` Test negatives and `normal_ia_only` excluding `SNIa-pec`), where ground truth is independent of SuperNNova!
   - Also report **3-class (`0, 1, 2`)** metrics (macro F1, per-class precision/recall, confusion matrix) and check whether the classifier confuses `1` (Photometric SN Ia) and `2` (Spectroscopic SN Ia) — in fact, since `1` and `2` are physically both SNe Ia differing primarily by spectroscopic follow-up selection (brightness/redshift/host selection), analyzing the `1` vs. `2` separation explicitly diagnoses **spectroscopic selection bias** (the exact motivation behind Möller et al. 2024!).
3. **Zero Metadata Leakage & Upstream `HOSTGAL_PHOTOZ` Caveat:**
   - Never feed `SNTYPE`, `PROB_SNN*`, `PROB_SCONE`, `PROB_SNIRF*`, `PROBCC_BEAMS`, `SEARCH_TYPE`, `PRIVATE(AGN_SCAN)`, SALT3 fit parameters (`x0, x1, c, mB, FITPROB`), or `MU` as input features.
   - Explicitly separate **redshift-free, `mwebv`-free (`phot_only`)** headline experiments from **host-redshift-informed (`phot_plus_hostz`)** ablations. Because `HOSTGAL_PHOTOZ` is `-999` (`0 / 19,706` valid) in the released `HEAD` FITS (and `HOST_ZPHOT` is also absent in Dovekie), `phot_plus_hostz` evaluates `HOSTGAL_SPECZ` + `HOSTGAL_SPECZ_ERR` + missing indicator + `MWEBV` (with 50% train-time redshift dropout). Because OzDES host `z_spec` availability (`8,201 / 19,706` overall; `98.8%` of spec-typed and `99.6%` of `Class 1` vs. `31%` of untyped `Class 0`) is a strong proxy for follow-up targeting, `phot_only` remains the sole headline regime.
4. **SSL Pretraining Split Hygiene:**
   - Pretraining the Masked Light-Curve Transformer is **strictly inductive**: it reads only `split == "train"` valid light curves (`13,790` LCs, split internally by deterministic `SNID` hash into `12,373` SSL-train and `1,417` SSL-holdout for early stopping) with zero labels (`FLUXCAL`, `FLUXCALERR`, `MJD`, `BAND` only). Held-out `val` and `test` light curves are never read by pretraining.

---

## 6. Key References

- **Blundell, C., Cornebise, J., Kavukcuoglu, K., & Wierstra, D. (2015).** Weight Uncertainty in Neural Networks. *ICML 2015*, arXiv:1505.05424.
- **Brout, D., et al. (2019a).** First Cosmology Results Using Type Ia Supernovae from the Dark Energy Survey: Photometric Pipeline and Light-curve Data Release. *ApJ*, 874, 106 (arXiv:1811.02378).
- **Cabrera-Vives, G., et al. (2024).** ATAT: Astronomical Transformer for time series And Tabular data. *A&A*, 689, A289 (arXiv:2405.03078).
- **Chen, T., & Guestrin, C. (2016).** XGBoost: A Scalable Tree Boosting System. *KDD 2016*, arXiv:1603.02754.
- **DES Collaboration (2024).** The Dark Energy Survey: Cosmology Results with ~1500 New High-redshift Type Ia Supernovae Using the Full 5-year Dataset. *ApJL*, 973, L14 (arXiv:2401.02929).
- **Donoso-Oliva, C., et al. (2023).** ASTROMER: A transformer-based embedding for the representation of light curves. *A&A*, 670, A54 (arXiv:2205.01677).
- **Fortunato, M., Blundell, C., & Vinyals, O. (2017).** Bayesian Recurrent Neural Networks. arXiv:1704.02798.
- **Gal, Y., & Ghahramani, Z. (2016).** A Theoretically Grounded Application of Dropout in Recurrent Neural Networks. *NeurIPS 2016*, arXiv:1512.05287.
- **He, K., et al. (2022).** Masked Autoencoders Are Scalable Vision Learners. *CVPR 2022*, arXiv:2111.06377.
- **Kessler, R., et al. (2015).** The Difference Imaging Pipeline for the Transient Search in the Dark Energy Survey. *AJ*, 150, 172 (arXiv:1507.05137).
- **Lee, J., Acevedo, M., et al. (2023).** Differential Chromatic Refraction Corrections for DES-SN5YR. *AJ*, 165, 222 (arXiv:2304.01858).
- **Liu, Y., et al. (2019).** RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv:1907.11692.
- **Möller, A., & de Boissière, T. (2020).** SuperNNova: an open-source framework for Bayesian, neural network-based supernova classification. *MNRAS*, 491(3), 4277–4293 (arXiv:1901.06384).
- **Möller, A., et al. (2022).** The Dark Energy Survey 5-year photometrically identified Type Ia Supernovae. *MNRAS*, 514(4), 5159–5177 (arXiv:2201.11142).
- **Möller, A., et al. (2024).** The Dark Energy Survey 5-yr photometrically classified type Ia supernovae without host-galaxy redshifts. *MNRAS*, 533(2), 2073–2088 (arXiv:2402.18690).
- **Popovic, B., et al. (2025a).** Dovekie Cross-Calibration. arXiv:2506.05471.
- **Popovic, B., et al. (2026).** The Dark Energy Survey Supernova Program: A Reanalysis of Cosmology Results and Evidence for Evolving Dark Energy with an Updated Type Ia Supernova Calibration (DES-Dovekie). *MNRAS*, arXiv:2511.07517.
- **Sánchez, B. O., et al. (2024).** Light Curve and Ancillary Data Release for the Full Dark Energy Survey Supernova Program. *ApJ*, 975, 5 (arXiv:2406.05046).
- **Vincenzi, M., et al. (2024).** The Dark Energy Survey Supernova Program: Cosmological Analysis and Systematic Uncertainties. *ApJ*, 975, 86 (arXiv:2401.02945).
