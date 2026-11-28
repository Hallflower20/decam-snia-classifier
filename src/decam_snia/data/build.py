"""End-to-end dataset build: raw DES-SN5YR files -> ``data/processed/`` tables, cache and manifest."""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd

from decam_snia import __version__
from decam_snia.data import catalog as C
from decam_snia.data.dataset import build_sequence_cache, save_sequence_cache
from decam_snia.data.download import SIM_PROVENANCE, load_manifest, sha256_file
from decam_snia.data.parser import parse_snana
from decam_snia.data.splits import assert_disjoint, make_splits, save_splits_json, split_breakdown

log = logging.getLogger(__name__)

LIGHTCURVE_COLUMNS = ["snid", "mjd", "band", "band_id", "fluxcal", "fluxcalerr", "photflag", "is_detect", "clean_flag"]

SIM_HEAD_COLUMNS = (
    "SNID", "SNTYPE", "NOBS", "PTROBS_MIN", "PTROBS_MAX", "MWEBV", "PEAKMJD", "MJD_TRIGGER",
    "MJD_DETECT_FIRST", "MJD_DETECT_LAST", "SIM_MODEL_NAME", "SIM_MODEL_INDEX", "SIM_TYPE_INDEX",
    "SIM_TYPE_NAME", "SIM_TEMPLATE_INDEX", "SIM_REDSHIFT_CMB", "SIM_PEAKMJD",
)

#: SIM_TYPE_INDEX (SNANA GENTYPE) values that are Ia sub-classes treated as *contaminants* (non-Ia)
#: in the DES-SN5YR CC simulations: 11 = SN Iax, 91 = SN 1991bg-like.
SIM_PECULIAR_IA_GENTYPES = {11: "SNIax", 91: "SNIa-91bg"}


def _clean_lightcurves(epochs: pd.DataFrame) -> pd.DataFrame:
    lc = epochs.loc[epochs["is_clean"]].copy()
    lc["clean_flag"] = np.float32(1.0)
    lc["fluxcal"] = lc["fluxcal"].astype(np.float32)
    lc["fluxcalerr"] = lc["fluxcalerr"].astype(np.float32)
    lc["band"] = lc["band"].astype(str)
    lc["band_id"] = lc["band_id"].astype(np.int8)
    lc["photflag"] = lc["photflag"].astype(np.int32)
    return lc


def _value_counts(s: pd.Series) -> dict:
    return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}


def label_counts(cat: pd.DataFrame) -> dict:
    out = {
        "total": int(len(cat)),
        "label": {str(k): int((cat["label"] == k).sum()) for k in (0, 1, 2)},
        "label_hd_strict": {str(k): int((cat["label_hd_strict"] == k).sum()) for k in (0, 1, 2)},
    }
    for c in ["is_spec_ia", "is_peculiar_ia", "is_spec_non_ia", "is_spec_non_ia_strict", "is_ambiguous_spec",
              "is_spec_labeled", "has_valid_lc", "in_des_hd_vincenzi24", "in_des_hd_dovekie", "in_moller2024",
              "in_main_classification"]:
        out[c] = int(cat[c].sum())
    out["label_by_category"] = {
        f"label={lab}": _value_counts(cat.loc[cat["label"] == lab, "label_source"]) for lab in (0, 1, 2)
    }
    out["ambiguous_spec_by_label"] = _value_counts(cat.loc[cat["is_ambiguous_spec"], "label"])
    out["ambiguous_spec_by_sntype"] = _value_counts(cat.loc[cat["is_ambiguous_spec"], "sntype"])
    out["spec_subtype_group"] = _value_counts(cat["spec_subtype_group"])
    out["track_a_spec_truth_by_split"] = {
        s: {
            "spec_ia": int(((cat["split"] == s) & cat["is_spec_ia"] & cat["has_valid_lc"]).sum()),
            "spec_non_ia": int(((cat["split"] == s) & cat["is_spec_non_ia"] & cat["has_valid_lc"]).sum()),
        }
        for s in ("train", "val", "test")
    }
    return out


# --------------------------------------------------------------------------------------------
# Simulation sample (C6)
# --------------------------------------------------------------------------------------------
def build_sim_sample(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    sim_root = raw_dir / "simulations"
    cats, lcs, members, audits = [], [], [], {}
    for shard, provenance in SIM_PROVENANCE.items():
        shard_dir = sim_root / provenance / shard
        heads = sorted(shard_dir.glob("*_HEAD.FITS.gz"))
        if not heads:
            raise FileNotFoundError(f"no simulation HEAD files in {shard_dir}; run with --include-sim-sample")
        for hp in heads:
            pp = hp.with_name(hp.name.replace("_HEAD.FITS.gz", "_PHOT.FITS.gz"))
            parsed = parse_snana(hp, pp, head_columns=SIM_HEAD_COLUMNS)
            model = hp.name[: -len("_HEAD.FITS.gz")]
            h = parsed.head
            is_ia_shard = provenance == "SNIa_SIMULATIONS"
            gentype = h["SIM_TYPE_INDEX"].astype(int).to_numpy()
            # Provenance and SIM_TYPE_INDEX must agree: Ia shard <-> GENTYPE 1 exclusively.
            if is_ia_shard and not (gentype == 1).all():
                raise AssertionError(f"{hp.name}: SNIa shard contains SIM_TYPE_INDEX != 1")
            if not is_ia_shard and (gentype == 1).any():
                raise AssertionError(f"{hp.name}: non-Ia shard contains SIM_TYPE_INDEX == 1")
            summ = C.summarize_lightcurves(parsed.epochs, len(h)).reset_index(drop=True)
            uid = [f"{shard}/{model}:{s}" for s in h["SNID"]]
            df = pd.DataFrame({
                "sim_uid": uid,
                "snid": h["SNID"].to_numpy(),
                "sim_shard": shard,
                "sim_provenance": provenance,
                "sim_model_file": model,
                "sim_model_name": h["SIM_MODEL_NAME"].astype(str).to_numpy(),
                "sim_type_index": gentype.astype(np.int32),
                "sim_type_name": h["SIM_TYPE_NAME"].astype(str).to_numpy(),
                "sim_template_index": h["SIM_TEMPLATE_INDEX"].astype(np.int32).to_numpy(),
                "sim_is_peculiar_ia_like": np.isin(gentype, list(SIM_PECULIAR_IA_GENTYPES)),
                "sim_sntype_observed": h["SNTYPE"].astype(np.int32).to_numpy(),  # NOT used for labels
                "label_binary": np.int8(1 if is_ia_shard else 0),
                "label": np.int8(2 if is_ia_shard else 0),
                "sim_redshift_cmb": h["SIM_REDSHIFT_CMB"].astype(np.float32).to_numpy(),
                "sim_peakmjd": h["SIM_PEAKMJD"].astype(np.float64).to_numpy(),
                "peakmjd": h["PEAKMJD"].astype(np.float64).to_numpy(),
                "mjd_trigger": h["MJD_TRIGGER"].astype(np.float64).to_numpy(),
                "mjd_detect_first": h["MJD_DETECT_FIRST"].astype(np.float64).to_numpy(),
                "mjd_detect_last": h["MJD_DETECT_LAST"].astype(np.float64).to_numpy(),
                "mwebv": h["MWEBV"].astype(np.float32).to_numpy(),
                "nobs_raw": h["NOBS"].astype(np.int32).to_numpy(),
            })
            for c in summ.columns:
                df[c] = summ[c].to_numpy()
            host = C.read_host_photometry(hp)  # same HEAD row order; photometric host imaging only
            assert (host["snid"].to_numpy() == df["snid"].to_numpy()).all()
            for c in C.HOST_PHOT_CATALOG_COLUMNS:
                df[c] = host[c].to_numpy()
            df["field_tier"] = np.where(df["field"].isin(C.DEEP_FIELDS), "deep", "shallow")
            cats.append(df)
            lc = _clean_lightcurves(parsed.epochs)
            lc["sim_uid"] = np.asarray(uid, dtype=object)[lc["head_row"].to_numpy()]
            lcs.append(lc[["sim_uid"] + LIGHTCURVE_COLUMNS])
            members.append(str(hp.relative_to(raw_dir)))
            members.append(str(pp.relative_to(raw_dir)))
            audits[model] = {k: v for k, v in parsed.audit.items() if k != "band_values_raw"}
    sim_cat = pd.concat(cats, ignore_index=True)
    sim_lc = pd.concat(lcs, ignore_index=True)
    if sim_cat["sim_uid"].duplicated().any():
        raise AssertionError("duplicate sim_uid")
    summary = {
        "ia_count": int((sim_cat["label_binary"] == 1).sum()),
        "non_ia_count": int((sim_cat["label_binary"] == 0).sum()),
        "non_ia_peculiar_ia_like_count": int(sim_cat["sim_is_peculiar_ia_like"].sum()),
        "sim_type_index_counts": _value_counts(sim_cat["sim_type_index"]),
        "sim_type_name_counts": _value_counts(sim_cat["sim_type_name"]),
        "n_epochs_clean": int(len(sim_lc)),
        "has_valid_lc": int(sim_cat["has_valid_lc"].sum()),
        "source_members": members,
        "label_rule": "label from shard provenance (SNIa_SIMULATIONS -> Ia, SNnonIa_SIMULATIONS -> Non-Ia), "
                      "cross-checked against SIM_TYPE_INDEX (==1 iff Ia); observed SNTYPE ignored",
        "fits_audit": audits,
    }
    return sim_cat, sim_lc, summary


# --------------------------------------------------------------------------------------------
# Main build
# --------------------------------------------------------------------------------------------
def build_dataset(
    raw_dir: str | os.PathLike = "data/raw",
    out_dir: str | os.PathLike = "data/processed",
    *,
    include_sim_sample: bool = False,
    seed: int = 42,
    threshold: float = C.PROB_THRESHOLD,
    strict_sntype_audit: bool = True,
) -> dict:
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("parsing SNANA HEAD/PHOT")
    parsed = parse_snana(raw_dir / "main/DES-SN5YR_DES_HEAD.FITS.gz", raw_dir / "main/DES-SN5YR_DES_PHOT.FITS.gz",
                         head_columns=C.CATALOG_HEAD_COLUMNS)
    head, epochs = parsed.head, parsed.epochs

    # Step 1: mandatory empirical SNTYPE audit BEFORE any label is assigned.
    sntype_audit = C.audit_sntypes(head["SNTYPE"].to_numpy(), head["SNID"].to_numpy(),
                                   raw_dir / "main/DES-SN5YR_DES.README", strict=strict_sntype_audit)

    log.info("reading metadata CSVs")
    main_clf = C.read_main_classification(raw_dir / "main/DES_classification.csv")
    tag_clf = C.read_tag_classification(raw_dir / "tag_1_3/DES_classification.csv")
    moller = C.read_moller2024(raw_dir / "tag_1_3/DES_noredshift_classification_Moller2024.csv")
    hd_v24 = C.read_hd_metadata(raw_dir / "tag_1_3/DES-SN5YR_HD+MetaData.csv")
    hd_dov = C.read_dovekie_metadata(raw_dir / "main/DES-Dovekie_Metadata.csv")

    lc_summary = C.summarize_lightcurves(epochs, len(head))
    cat = C.build_catalog(head, lc_summary, main_clf=main_clf, tag_clf=tag_clf, moller=moller,
                          hd_vincenzi=hd_v24, hd_dovekie=hd_dov, threshold=threshold,
                          allow_unknown_as_ambiguous=not strict_sntype_audit)

    # Photometric host imaging (phot_all regime). Attached *before* the split so the split RNG,
    # strata and assignments are unchanged (they depend only on label / is_spec_non_ia / field_tier).
    cat = C.attach_host_photometry(cat, C.read_host_photometry(raw_dir / "main/DES-SN5YR_DES_HEAD.FITS.gz"))

    res = make_splits(cat, seed=seed)
    cat["split"] = res.split.to_numpy()
    cat["cv_fold"] = res.cv_fold.to_numpy().astype(np.int8)
    cat["stratum"] = res.strata.to_numpy()
    assert_disjoint(cat)

    lightcurves = _clean_lightcurves(epochs)[LIGHTCURVE_COLUMNS].reset_index(drop=True)
    assert (lightcurves["mjd"] > 0).all() and not (lightcurves["mjd"] == -777.0).any()

    valid_snids = cat.loc[cat["has_valid_lc"], "snid"].to_numpy()
    cache = build_sequence_cache(lightcurves, valid_snids)

    # --- write outputs ------------------------------------------------------------------------
    paths = {
        "catalog.parquet": out_dir / "catalog.parquet",
        "catalog.csv": out_dir / "catalog.csv",
        "lightcurves.parquet": out_dir / "lightcurves.parquet",
        "sequences_cache.pt": out_dir / "sequences_cache.pt",
        "splits.json": out_dir / "splits.json",
    }
    cat.to_parquet(paths["catalog.parquet"], index=False)
    cat.to_csv(paths["catalog.csv"], index=False)
    lightcurves.to_parquet(paths["lightcurves.parquet"], index=False)
    save_sequence_cache(cache, paths["sequences_cache.pt"])
    save_splits_json(cat, res, paths["splits.json"])

    sim_summary = None
    if include_sim_sample:
        log.info("building simulation sample")
        sim_cat, sim_lc, sim_summary = build_sim_sample(raw_dir)
        paths["sim_sample_catalog.parquet"] = out_dir / "sim_sample_catalog.parquet"
        paths["sim_sample_lightcurves.parquet"] = out_dir / "sim_sample_lightcurves.parquet"
        sim_cat.to_parquet(paths["sim_sample_catalog.parquet"], index=False)
        sim_lc.to_parquet(paths["sim_sample_lightcurves.parquet"], index=False)

    raw_manifest = {k: v for k, v in load_manifest(raw_dir).items() if isinstance(v, dict)}
    zero_clean = cat.loc[~cat["has_valid_lc"], "snid"].astype(int).tolist()
    fits_audit = {k: v for k, v in parsed.audit.items()}
    fits_audit.update(zero_clean_epoch_snids=zero_clean, n_zero_clean_epoch=len(zero_clean),
                      lightcurve_rows=int(len(lightcurves)),
                      multi_field_objects=int((cat["n_fields"] > 1).sum()))
    summary = {
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "package_version": __version__,
        "split_seed": seed,
        "prob_threshold": threshold,
        "raw_files": raw_manifest,
        "fits_audit": fits_audit,
        "sntype_reconciliation": sntype_audit,
        "label_counts": label_counts(cat),
        "split_counts": {s: int((cat["split"] == s).sum()) for s in ("train", "val", "test")},
        "split_label_counts": {
            s: {str(k): int(((cat["split"] == s) & (cat["label"] == k)).sum()) for k in (0, 1, 2)}
            for s in ("train", "val", "test")
        },
        "cv_fold_counts": _value_counts(cat.loc[cat["split"] == "train", "cv_fold"]),
        "split_breakdown": split_breakdown(cat),
        "stratum_fallbacks": res.fallbacks,
        "field_counts": _value_counts(cat["field"]),
        "field_tier_counts": _value_counts(cat["field_tier"]),
        "metadata_coverage": {
            "prob_snn_main_non_null": int(cat["prob_snn_main"].notna().sum()),
            "hostgal_photoz_non_null": int(cat["hostgal_photoz"].notna().sum()),
            "hostgal_specz_non_null": int(cat["hostgal_specz"].notna().sum()),
            "dovekie_host_zphot_non_null": int(cat["dovekie_host_zphot"].notna().sum()) if "dovekie_host_zphot" in cat else 0,
            "peak_mjd_valid": int(cat["peak_mjd"].notna().sum()),
            "mjd_trigger_positive": int((cat["mjd_trigger"] > 0).sum()),
            "mjd_detect_first_positive": int((cat["mjd_detect_first"] > 0).sum()),
            "mjd_anchor_source": _value_counts(cat["mjd_anchor_source"]),
        },
        "sequence_cache": {"n_sequences": int(len(valid_snids)), "n_epochs": int(cache["mjd"].numel()),
                           "format_version": cache["format_version"]},
        "sim_sample_summary": sim_summary,
        "notes": [
            "label rule C1: SNTYPE {1,4} -> 2; {5,101} ambiguous -> prob_snn_main>=0.5 ? 1 : 0; 20-89 & 120-189 -> 0; "
            "0 -> prob_snn_main>=0.5 ? 1 : 0 (missing prob -> 0).",
            "PEAKMJD == 0.01 is an upstream placeholder; peak_mjd is NaN where PEAKMJD <= 50000, raw value kept in peakmjd.",
            "mjd_trigger / mjd_detect_first / mjd_detect_last keep raw HEAD values (<= 0 means undefined) so the causal "
            "anchor fallback (mjd_trigger > 0 else mjd_detect_first > 0 else mjd_first_clean) is explicit.",
            "HOSTGAL_PHOTOZ is -999 for every row in the released HEAD, so hostgal_photoz is entirely NaN.",
            "mwebv / hostgal_* / redshift_* / ra / dec / field are catalog-only metadata; phot_only datasets never read them.",
        ],
    }
    summary["output_files"] = {
        name: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for name, p in paths.items()
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, default=_json_default))
    return summary


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
