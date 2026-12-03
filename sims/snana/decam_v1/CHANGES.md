# DECam-ELAsTiCC v1 — deviations from the public DES-SN5YR simulation inputs

Baseline ("upstream"): the maintained DES-SN5YR / Dovekie sim base files in
`$SNDATA_ROOT/sample_input_files/DES-SN5YR/base_files/sim/` of **SNDATA_ROOT_2026-11-03** (Zenodo record 23934400,
concept 4015325), which equal `des-science/DES-SN5YR` `7_PIPPIN_FILES/base_files/sim` (commit c9a4fca) except for the
P21→P23 GENPDF rename and `GENSIGMA_MWEBV_RATIO: 0.16` that current `snlc_sim.exe` requires; plus the Pippin GLOBAL
overrides of `1_SIMULATIONS/{SNIa,SNnonIa}_SIMULATIONS/config.yml` (cosmology, Dovekie KCOR, SALT3.DOVEKIE,
SIMSED_USE_BINARY 257). Phase 0b reproduces this baseline (see `DATA/snana/reports/phase0b.json`).

Software: SNANA `RickKessler/SNANA` b8c70e42 (v12_02g-76), built with cfitsio 4.7.0, system GSL 2.5
(GSL_INTERP_STEFFEN on) and embedded Python 3.11 (`/hildafs/projects/phy220048p/share/envs/snana-py`, USE_PYTHON on),
plus the two local patches in `patches/snana_decam_v1_local.patch` (below). PLAsTiCC model libraries v4 (Zenodo 6672739).

| tag | file(s) | upstream | v1 | why |
|---|---|---|---|---|
| V1-01 | survey | `KCOR_FILE $SNDATA_ROOT/kcor/DES/DES-SN5YR/...` | `$SNDATA_ROOT/kcor/Dovekie/calib_DES-SN5YR_DES.fits.gz` | Pippin GLOBAL override (Dovekie nominal) |
| V1-02 | survey | OMEGA_M 0.311 / OMEGA_L 0.689 | 0.315 / 0.685 | Pippin GLOBAL override |
| V1-03 | survey + models | `GENRANGE_TREST -40 100` | `GENRANGE_TREST -400 700` + **`GENRANGE_TOBS -60 300`** (observer frame) for 82 % of every product/model; **v1b:** 4 × 4.5 % in previous-season windows `_P230/_P270/_P310/_P350` = `GENRANGE_TOBS [-A, 385-A]` (replaces the v1 `_W2` = `-370 300`, which produced 3-season LCs) | real DES SMP light curves are windowed in the observer frame (no z dependence), ≤ 2 seasons, 47.5 % multi-season, ~9 % with previous-season epochs. Upstream is single-season by construction. `GENRANGE_TOBS` is parsed but ignored by upstream SNANA → local patch 1. Tuned on the 19,706 real candidates (see "Window tuning"). |
| V1-04 | survey | `GENRANGE_PEAKMJD 56535 58178` | `56480 58200` | SNe peaking just before Y1 / at the end of Y5 are present in the real catalogue (real PEAKMJD 0–100 % range 56520–58167) |
| V1-05 | survey | (no SNTYPE key) | `SNTYPE: 1 101` | survey type as in PIP_D5YR_SIM_V2 (1 = spec-confirmed, 101 = photometric); **not a label** |
| V1-06 | survey | SIMGEN_DUMP 40 vars | 43 vars (+ AV RV GALSNSEP) | host/dust diagnostics in the DUMP |
| V1-07 | survey | default FORMAT_MASK | `FORMAT_MASK: 32` | FITS explicitly (gzip done by run_snana_jobs.py) |
| V1-08 | survey | `APPLY_SEARCHEFF_OPT 5` (pipeline + **require** zHOST) | `1` (pipeline only) | upstream is the cosmology selection: no event without host spec-z is ever written, and since SNANA commit 019032ce (2025-10-15) hostless events always fail zHOST → 0 % host-z missing, 0 hostless. With `1` the zHOST map (`SEARCHEFF_zHOST_DES-SN5YR.DAT`) is still evaluated and recorded (`HOSTGAL_SPECZ = -9`, `SIM_REDSHIFT_FLAG 0`, `SIM_SEARCHEFF_MASK` bit 4 unset) → realistic missingness and hostless events (§4.5) |
| V1-09 | survey | ZP_FLUXCAL default (31.4 = nJy since SNANA 2026-04-26) | `ZP_FLUXCAL: 27.5` | real DES-SN5YR FLUXCAL and every repo loader use ZP 27.5 |
| V1-10 | ia | `GENMODEL SALT3.DES5YR` | `$SNDATA_ROOT/models/SALT3/SALT3.DOVEKIE` | Pippin override uses the private `$SDSS_USERS/BAP37/WHIMBREL/SALT3.DOVEKIE`; the public SNDATA_ROOT copy is byte-identical to `DES-SN5YR/2_LCFIT_MODEL/SALT3.DOVEKIE` (verified with cmp) |
| V1-11 | all SN models | `CUTWIN_SNRMAX` and `GENRANGE_REDSHIFT` in the survey include | moved into each model file | SNANA forbids duplicate keys; AGN/SLSN/TDE need different values |
| V1-12 | iax, 91bg, slsn, tde | `SIMSED_USE_BINARY 1`, `$PLASTICC_MODELS/SIMSED_BINARIES` | `257`, `.../SIMSED_BINARIES/config_DES_Dovekie` | Pippin GENOPT override; binaries built once, serially, before parallel jobs |
| V1-40 | slsn (new) | — | GENTYPE 41, SIMSED.SLSN-I-MOSFIT (PLAsTiCC v4), ELAsTiCC `SIMGEN_INCLUDE_SLSN-I-MOSFIT.INPUT` params, `DNDZ MD14 2.0E-8`, z 0.05–2.0, no WGTMAP | new contaminant (§4.4) |
| V1-41 | tde (new) | — | GENTYPE 81, SIMSED.TDE-MOSFIT, ELAsTiCC params, `DNDZ TDE 1.0E-6`, z 0.02–1.5, nuclear (`HOSTLIB_FIXRAN_RADIUS 0`) | new contaminant |
| V1-42 | agn (new) | — | GENTYPE 80, **SNANA built-in SED-based DRW AGN** (`GENMODEL: AGN AGN`, `gensed_AGN.py` via PySEDMODEL; our `AGN/AGN.INFO`), nuclear, z 0.05–2.0, open SNRMAX window, `DNDZ POWERLAW 1E-5 0` (shape only), count via NGENTOT_LC, one MJD window per job (`GENRANGE_MJD [T, T+360]`, `_W2`: `[T, T+670]`) | see "AGN model choice" |
| V1-43 | slsn, tde, agn | — | `HOSTLIB_STOREPAR: LOGMASS` | otherwise SIMGEN_DUMP LOGMASS aborts (no WGTMAP for these classes) |
| V1-50 | train/val plans | data-like rates | `DNDZ FLAT`, z 0.02–1.3 (Ia) / 0.02–0.9 (CC, Iax, 91bg) / SLSN 0.05–2 / TDE 0.02–1.5 / AGN 0.05–2; class-balanced NGEN | brief §5 (flat-ish z down to 0.02, M22-like balance) |
| V1-51 | speclike plans | `SEARCHEFF_SPEC_FILE ZERO` | `APPLY_SEARCHEFF_OPT 3` + `spec_eff/SEARCHEFF_SPEC_DECAM_V1_ENVELOPE_i.DAT` (loose envelope, true peak i) + exact post-hoc acceptance on the measured peak i mag (`scripts/sims/speclike_acceptance.py`); z capped (Ia 1.0, CC/Iax/91bg 0.6, TDE 1.0) where the target efficiency is ~0 | §4.6; never applied to train/val |

Not changed (kept exactly as upstream): SIMLIB, HOSTLIB, WGT maps, FLUXERRMODEL, SEARCHEFF_PIPELINE files, zHOST map,
P23(=P21) GENPDF, SALT3 late-time extrapolation, all V19 NON1A tables (WGT/MAGOFF/MAGSMEAR/SNTYPE), Iax/91bg
parameters, Ia/CC/Iax/91bg rates for the data-like products, `CUTWIN_NEPOCH 5`, `CUTWIN_SNRMAX 3 griz 2 -20 60`
(SN models), `CUTWIN_MWEBV`, `OPT_SETPKMJD 16`, LENSING map, smearing flags. `CUTWIN_NEPOCH/SNRMAX` were kept: the real
candidate selection is the DiffImg trigger already modelled by `SEARCHEFF_PIPELINE` (APPLY_SEARCHEFF_OPT bit 1) and
the real catalogue's minimum clean-epoch count (p1 = 7) is above 5.

## Local SNANA patches (`patches/snana_decam_v1_local.patch`, applied to b8c70e42)

1. `snlc_sim.c::set_SIMLIB_MJDrange` — if `GENRANGE_TOBS` max > min, keep only epochs with
   `GENRANGE_TOBS[0] <= MJD-PEAKMJD <= GENRANGE_TOBS[1]` (intersection with the rest-frame window). Inactive unless the
   key is given (Phase 0b is unaffected).
2. `gensed_AGN.py` — seed the AGN RNG with the snlc_sim `RANSEED` passed in ARGLIST (upstream hard-codes seed 0, i.e.
   every job/realization draws the identical AGN parameter sequence → train/test leakage).

## AGN model choice (verified on the installed stack)

* SNANA ships an SED-based AGN GENMODEL (`MODEL_AGN`, `src/gensed_AGN.py`, damped random walk with Suberlak+21 τ/SF∞,
  blue-galaxy Eddington-ratio distribution, optional changing-look). Being SED-based it integrates through the DES
  griz filters (no LSST→DECam colour terms). SNANA makes the flux a difference flux w.r.t. a template epoch 365 d
  before the first epoch (DIA-like). It needs `USE_PYTHON` (we built it) and an `AGN.INFO` (not shipped anywhere in
  SNANA/SNDATA_ROOT; ours: `cl_prob 1e-3`, `log10 M_BH ~ U(7, 9)`, the docstring defaults).
* The PLAsTiCC/ELAsTiCC `LCLIB_AGN-LSST.TEXT` is LSST-band only (ugrizY) and would need a colour mapping; it was
  downloaded but is **not used**.
* The AGN count has no rate model. First proxy (1,500 written per data-like realization, from the 1,642 real
  candidates with AGN_SCAN ≥ 2) gave a spec-like AGN/Ia ratio of 0.45 vs 0.14 in the real spec sample (49/353), so
  production uses **470 written AGN per realization** (calibrated on the pilot spec-like product; uncertain).
* AGN, SLSN and TDE have no HOSTLIB weight map (none public for DES), so hosts are drawn by redshift only; their
  host-z missingness at fixed z is higher than for Ia/CC (pilot TRAIN, 0.4<z<0.6: Ia 0.29, CC 0.44, AGN 0.60,
  SLSN 0.57, TDE 0.57). Missingness is therefore mildly class-informative at fixed z: store host-z for all rows
  (`SIM_REDSHIFT_HOST`) + the zHOST pass bit (`SIM_SEARCHEFF_MASK & 4`) and impose class-independent dropout at
  training time.
* Pilot AGN (360-d windows): 85 % of AGN with ≥ 5 epochs in two seasons change their season-mean r flux by > 3σ
  (median 12.8σ) — they vary across seasons as required.

## Window tuning (Ia, 4,000 generated per variant, vs all 19,706 real candidates with PEAKMJD defined)

| window (obs. days) | first−PEAKMJD med | span med | multi-season | n_clean med |
|---|---|---|---|---|
| real | −53.9 | 181.8 | 48.0 % | 97 |
| −215 … +300 | −105.6 | 376.9 | 62.0 % | 124 |
| −90 … +300 | −72.9 | 177.7 | 43.6 % | 111 |
| −60 … +300 (E) | −52.9 | 178.6 | 45.3 % | 103 |
| **E + 8 % of −370 … +300 (adopted)** | **−53.9** | **187.7** | **49.1 %** | 104 |

## Things that could not be matched / are substitutes

* SALT3.DOVEKIE: public copy used (identical to the DES-SN5YR repo copy); the private Pippin path is not public.
* PIP_D5YR_SIM_V2 (the on-disk comparison sample) used private inputs (DES_DIFFIMG SIMLIB, older HOSTLIB, kcor v6_1,
  SALT3.MODEL000, 3× higher V19 CC rates); the public Dovekie inputs are the reproducible baseline.
* M-dwarf flares: not included (LCLIB is LSST-band only and the ELAsTiCC flare library is 1 GB+; low priority).
* KN / ILOT / CaRT / PISN: excluded by decision.

## v1b changes (after the pilot-ingest review, 2026-12-01)

1. **AGN negative difference fluxes (class shortcut).** Upstream `gensed_AGN.py` uses the DRW state 365 d before the
   first epoch as the DIA reference and draws delta_m with std = SF_inf (for a DRW SF_inf = sqrt(2) sigma). Real
   spectroscopic DES AGN (SNTYPE 80, TRAIN split, N = 30) have median 82.5 % of epochs at S/N > 3 and almost none at
   S/N < -3 (per-LC fraction p95 0.084; 3 % of LCs > 0.1). Local patch adds two AGN.INFO keys; v1b uses
   `sf_scale 0.7071` (SF_inf -> sigma) and `ref_quantile 0.1` (reference SED = 10th percentile of the event's own SED
   series: a faint-state template). Grid of 7 variants evaluated with `scripts/sims/agn_compare.py`.
2. **AGN colour and support.** Host dust on the AGN SED (`GENTAU_AV 0.6`, AV <= 2) moves the variability colour
   g-r at peak from -0.53 to about -0.2 (real -0.14). AGN reference epochs are placed inside observing seasons with
   the SN window geometry ([t-60, t+300] or the previous-season windows), raising multi-season from 32 % to ~43 %
   (all 49 real spec AGN: 47 %, median span 180 d; the TRAIN-split subset of 30 has 60 % / 345 d).
3. **Previous-season windows.** Real LCs whose first epoch is in the previous season (9.3 %) have span 349-392 d and
   never reach the next season (fraction of all real LCs with span > 400 d: 5e-5). v1b replaces `_W2` by four fixed
   385-d windows [-A, 385-A], A = 230/270/310/350 d, 4.5 % each (window-tuning table below).
4. **SLSN/TDE "pre-explosion" flux is physical, not a clamp.** For SIMSED models SNANA's `SIM_MJD_EXPLODE` is a generic
   estimate (median PEAKMJD - 26 d) and not the MOSFiT t0. The MOSFiT SEDs start at phase ~2 d with 0.2 % (SLSN) /
   0.08 % (TDE) of peak flux and rise smoothly; SNANA returns zero true flux before the first SED phase. In the sanity
   sample the first non-zero true-flux epoch is a median 116 d (SLSN) / 44 d (TDE) before SIM_MJD_EXPLODE, the first
   4 non-zero epochs rise monotonically in 66 % / 76 % of LCs (the rest: onset during a season gap or first epoch at
   peak) and only 0.5 % / 0.9 % look flat-clamped. Validation should use the first non-zero SIM_MAGOBS epoch (or
   SIM_PEAKMJD - rise time) as t0 for SIMSED models.

Window tuning v1b (Ia, 4,000 generated per variant, vs 19,706 real; KS first/last/span):

| windows | first med | last med | span med | multi-season | prev-season | span > 400 d | KS f/l/s |
|---|---|---|---|---|---|---|---|
| real | -53.9 | 151.8 | 181.8 | 48.0 % | 9.3 % | 0.005 % | – |
| v1 (W1 + 8 % `-370 300`) | -53.9 | 172.7 | 187.7 | 49.1 % | 6.4 % | 28 % of W2 LCs had 3 seasons | – |
| W1 + 15 % P | -54.8 | 155.7 | 180.7 | 47.0 % | 8.5 % | 0 | 0.15/0.08/0.07 |
| **W1 + 18 % P (adopted)** | ~-55 | ~153 | ~180 | ~46.5 % | ~9.5 % | 0 | ~0.13/0.08/0.06 |
| W1 + 20 % P | -55.0 | 149.8 | 179.7 | 46.1 % | 10.1 % | 0 | 0.11/0.08/0.06 |

Shortening W1 to +285/+290 lowered the last epoch but broke the span distribution (KS 0.4) and the multi-season
fraction (38-44 %), so W1 stays at -60 +300. Clean epochs per LC remain ~104 vs 96 real: this follows from the SIMLIB
(3.7 vs 3.0 bands per night), not from the window.
