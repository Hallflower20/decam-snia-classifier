"""Data-pipeline tests: synthetic SNANA edge cases + integrity checks on built data/processed/ outputs."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from conftest import write_snana_pair
from decam_snia.data import catalog as C
from decam_snia.data.dataset import (
    FeatureLeakageError,
    LightCurveSequenceDataset,
    build_sequence_cache,
    causal_anchor,
    collate_sequences,
    load_sequence_cache,
    validate_feature_columns,
)
from decam_snia.data.download import (
    discover_sim_members,
    extract_zip_member,
    sha256_file,
)
from decam_snia.data.parser import (
    SNANAFormatError,
    build_row_index,
    clean_epoch_mask,
    normalize_band,
    normalize_bands,
    normalize_snid,
    parse_snana,
    read_phot,
    slice_lightcurve,
)
from decam_snia.data.splits import assert_disjoint, make_splits

REPO = Path(__file__).resolve().parents[1]
PROCESSED = REPO / "data" / "processed"


# ============================================================================================
# Synthetic SNANA parsing edge cases
# ============================================================================================
def test_snana_ptrobs_slicing_and_sentinel_guard(synthetic_snana, synthetic_objects):
    hp, pp = synthetic_snana
    parsed = parse_snana(hp, pp)
    a = parsed.audit
    assert a["head_rows"] == 3
    assert a["phot_rows"] == sum(len(o["epochs"]) for o in synthetic_objects) + 3
    assert a["sentinel_rows_detected"] == 3
    assert a["sentinel_leakage_count"] == 0
    assert a["sentinel_follows_every_slice"] is True
    # 1-based inclusive pointers: each slice has exactly NOBS rows and the right objects' epochs.
    counts = parsed.epochs.groupby("snid").size().to_dict()
    assert counts == {o["snid"]: len(o["epochs"]) for o in synthetic_objects}
    assert (parsed.epochs["mjd"] > 0).all()
    assert not (parsed.epochs["mjd"] == -777.0).any()
    first = parsed.epochs[parsed.epochs.snid == 1002].sort_values("mjd")
    assert first["mjd"].iloc[0] == 56600.0 and first["mjd"].iloc[-1] == 56604.0

    phot = read_phot(pp)
    head = parsed.head
    r0 = head.iloc[0]
    lc = slice_lightcurve(phot, r0.PTROBS_MIN, r0.PTROBS_MAX, r0.NOBS)
    assert len(lc) == r0.NOBS
    assert phot["MJD"].iloc[int(r0.PTROBS_MAX)] == -777.0  # sentinel immediately follows (0-based idx = max)
    # Off-by-one (treating PTROBS_MAX as exclusive end + 1) would pull the sentinel in -> must raise.
    with pytest.raises(SNANAFormatError):
        slice_lightcurve(phot, r0.PTROBS_MIN, r0.PTROBS_MAX + 1)
    with pytest.raises(SNANAFormatError):
        slice_lightcurve(phot, r0.PTROBS_MIN, r0.PTROBS_MAX, nobs=r0.NOBS + 1)
    mjd = phot["MJD"].to_numpy()
    with pytest.raises(SNANAFormatError):  # pointers shifted by one -> sentinel leaks into a slice
        build_row_index(mjd, head.PTROBS_MIN.to_numpy() + 1, head.PTROBS_MAX.to_numpy() + 1)


def test_missing_sentinel_is_detected():
    mjd = np.array([1.0, 2.0, 3.0, -777.0, 4.0, 5.0, 6.0])  # 2nd LC lacks its trailing sentinel row
    with pytest.raises(SNANAFormatError, match="sentinel"):
        build_row_index(mjd, np.array([1, 5]), np.array([3, 6]))
    _, _, audit = build_row_index(mjd, np.array([1, 5]), np.array([3, 6]), strict=False)
    assert audit.sentinel_follows_every_slice is False and audit.rows_outside_slices_non_sentinel == 1


def test_band_and_snid_normalization():
    for raw in ("DES-g   ", b"DES-g               ", "g", b"g   ", " G "):
        assert normalize_band(raw) == "g"
    names, ids = normalize_bands(np.array([b"DES-r   ", b"i", b"DES-z", b"g"]))
    assert names.tolist() == ["r", "i", "z", "g"] and ids.tolist() == [1, 2, 3, 0]
    for bad in ("Y", "DES-Y", "-", "u"):
        with pytest.raises(ValueError):
            normalize_band(bad)
    assert normalize_snid(b"1246275         ") == 1246275
    head = pd.DataFrame({"snid": [normalize_snid(s) for s in ["1246275    ", b"1246281 "]]})
    csv = pd.DataFrame({"CID": [1246281, 1246275], "p": [0.1, 0.9]})
    m = head.merge(csv, left_on="snid", right_on="CID", how="left")
    assert m["p"].tolist() == [0.9, 0.1]


def test_des_and_plain_band_files_parse_identically(tmp_path, synthetic_objects):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = parse_snana(*write_snana_pair(tmp_path / "a", synthetic_objects, band_style="DES"))
    b = parse_snana(*write_snana_pair(tmp_path / "b", synthetic_objects, band_style="plain"))
    pd.testing.assert_frame_equal(a.epochs, b.epochs)
    assert set(a.epochs["band"]) <= {"g", "r", "i", "z"}


def test_photflag_and_sanity_filtering(synthetic_snana):
    parsed = parse_snana(*synthetic_snana)
    ep = parsed.epochs
    clean = ep[ep.is_clean]
    # 1001: 3 kept (incl. negative flux), errs<=0 dropped; 1002: only PHOTFLAG==1 epoch kept; 1003: 1 kept
    assert clean.groupby("snid").size().to_dict() == {1001: 3, 1002: 1, 1003: 1}
    assert ((clean["photflag"] & 1016) == 0).all()
    assert (clean["fluxcalerr"] > 0).all()
    assert np.isfinite(clean["fluxcal"]).all() and (clean["fluxcal"].abs() < 1e6).all()
    neg = clean[clean.fluxcal < 0]
    assert sorted(neg["fluxcal"].tolist()) == [-3.5, -1.0]  # valid negative fluxes preserved, no NaN
    assert parsed.audit["epochs_dropped_photflag"] == 2
    assert parsed.audit["epochs_dropped_sanity"] == 3
    assert clean.loc[clean.photflag == 4096, "is_detect"].all()
    m = clean_epoch_mask([1, 1, 1, -777], [0, 1016, 4096 | 2048, 0], [-5.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
    assert m.tolist() == [True, False, True, False]
    # order within an object: stable by (mjd, band_id)
    e1 = ep[ep.snid == 1001]
    assert list(zip(e1.mjd, e1.band_id)) == sorted(zip(e1.mjd, e1.band_id))


def test_dovekie_varnames_sn_parser(tmp_path):
    p = tmp_path / "dov.csv"
    p.write_text(
        "# comment\n"
        "VARNAMES: CID CIDint IDSURVEY TYPE FIELD zHD PROB_SNNV19\n"
        "SN: 2004ef 0 64 1 VOID 0.03 -9\n"
        "SN: 1246275 1246275 10 0 C3 0.246 0.99\n"
        "SN: 1246281 1246281 10 1 X3 0.336 1.0\n"
    )
    raw = C.read_snana_varnames_table(p)
    assert raw.shape == (3, 7) and raw["zHD"].dtype.kind == "f"
    des = C.read_dovekie_metadata(p)
    assert des["snid"].tolist() == [1246275, 1246281] and des["snid"].dtype == np.int64
    bad = tmp_path / "bad.csv"
    bad.write_text("VARNAMES: A B\nSN: 1 2 3\n")
    with pytest.raises(ValueError):
        C.read_snana_varnames_table(bad)


def test_sntype_reconciliation_and_mapping(tmp_path):
    st = np.array([1, 4, 5, 101, 29, 80, 129, 180, 0, 0, 0, 0])
    prob = np.array([0.1, 0.2, 0.9, 0.3, 0.99, 0.99, 0.99, 0.99, 0.8, 0.2, np.nan, 0.6])
    in_hd = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0], bool)
    lab = C.assign_labels(st, prob, in_hd)
    assert lab["label"].tolist() == [2, 2, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1]
    assert lab["label_hd_strict"].tolist() == [2, 2, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]
    assert lab["is_peculiar_ia"].tolist() == [False, True] + [False] * 10
    assert lab["is_ambiguous_spec"].tolist() == [False, False, True, True] + [False] * 8
    assert lab["is_spec_non_ia"].tolist() == [False] * 4 + [True] * 4 + [False] * 4
    assert lab["is_spec_non_ia_strict"].tolist() == [False] * 4 + [True, True, False, False] + [False] * 4
    # Disjointness of spec flags
    f = lab[["is_spec_ia", "is_spec_non_ia", "is_ambiguous_spec"]].to_numpy().sum(axis=1)
    assert (f <= 1).all()
    # Unknown code -> fail loud (default) / ambiguous when allowed
    with pytest.raises(C.UnreconciledSNTypeError):
        C.assign_labels(np.array([0, 7]), np.array([0.1, 0.9]))
    lab2 = C.assign_labels(np.array([0, 7]), np.array([0.1, 0.9]), allow_unknown_as_ambiguous=True)
    assert lab2["is_ambiguous_spec"].tolist() == [False, True] and not lab2["is_spec_ia"].any()
    # README reconciliation
    rd = tmp_path / "README"
    rd.write_text("  - NEVT_ALL           = 5\n  SNTYPE:  # integer-SNTYPE, string-type, NEVT\n"
                  "    0:     NO_TYPE    3\n    1:     SNIa       1\n    39:    SNIbc      2\n\nDOCUMENTATION_END:\n")
    audit = C.audit_sntypes(np.array([0, 0, 0, 1, 101]), np.arange(5), rd)
    assert audit["total_rows"] == 5 and audit["readme_table_sum"] == 6 and audit["readme_sum_diff"] == -1
    assert audit["census"]["101"]["count"] == 1 and audit["census"]["39"]["count"] == 0
    assert set(audit["discrepancies_vs_readme"]) == {"39", "101"}
    with pytest.raises(C.UnreconciledSNTypeError):
        C.audit_sntypes(np.array([0, 3]), np.arange(2), rd)


def _toy_catalog(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "snid": rng.choice(10**7, n, replace=False),
        "label": rng.choice([0, 1, 2], n, p=[0.8, 0.15, 0.05]),
        "is_spec_non_ia": rng.random(n) < 0.05,
        "field_tier": np.where(rng.random(n) < 0.3, "deep", "shallow"),
    })


def test_split_anti_leakage_and_stratification():
    cat = _toy_catalog()
    cat.loc[cat.label != 0, "is_spec_non_ia"] = False
    res = make_splits(cat, seed=42)
    cat["split"], cat["cv_fold"] = res.split, res.cv_fold
    assert_disjoint(cat)
    s = {k: set(cat.snid[cat.split == k]) for k in ("train", "val", "test")}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
    assert (cat.loc[cat.split != "train", "cv_fold"] == -1).all()
    assert set(cat.loc[cat.split == "train", "cv_fold"]) == {0, 1, 2, 3, 4}
    frac = cat.split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.01 and abs(frac["val"] - 0.15) < 0.01
    for _, g in cat.groupby(["label", "is_spec_non_ia", "field_tier"]):
        if len(g) >= 40:
            assert abs((g.split == "train").mean() - 0.70) < 0.05
    # Deterministic and row-order independent
    res2 = make_splits(cat.sample(frac=1, random_state=3).drop(columns=["split", "cv_fold"]), seed=42)
    m = dict(zip(cat.snid, cat.split))
    shuffled = cat.sample(frac=1, random_state=3)
    assert all(m[sn] == sp for sn, sp in zip(shuffled.snid, res2.split.loc[shuffled.index]))
    # Feature allowlist guards
    validate_feature_columns(["mjd", "band_id", "fluxcal", "fluxcalerr", "clean_flag"])
    for bad in (["mwebv"], ["hostgal_photoz"], ["ra"], ["field"], ["ccdnum"], ["zeropt"], ["label"], ["prob_snn_main"],
                ["hostgal_specz"], ["sntype"]):
        with pytest.raises(FeatureLeakageError):
            validate_feature_columns(bad, "phot_only")
    validate_feature_columns(["fluxcal", "mwebv", "hostgal_photoz", "hostgal_specz"], "phot_plus_hostz")
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns(["fluxcal", "ra"], "phot_plus_hostz")
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns(["fluxcal", "redshift_final"], "phot_plus_hostz")


def test_gitignore_does_not_ignore_src_data_package():
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    if not (repo / ".git").exists():
        pytest.skip(".git directory absent")
    r_src = subprocess.run(["git", "-C", str(repo), "check-ignore", "src/decam_snia/data/__init__.py"],
                           capture_output=True, text=True)
    assert r_src.returncode == 1, f"src/decam_snia/data/ must NOT be git-ignored: {r_src.stdout}"
    # data/ may be a symlink to storage outside the repo; git refuses to look beyond a symlink, so check the link itself
    raw_path = "data" if (repo / "data").is_symlink() else "data/processed/catalog.parquet"
    r_raw = subprocess.run(["git", "-C", str(repo), "check-ignore", raw_path],
                           capture_output=True, text=True)
    assert r_raw.returncode == 0, "data/processed/ must stay git-ignored"


def test_sequence_cache_dataset_and_causal_truncation(synthetic_snana):
    parsed = parse_snana(*synthetic_snana)
    lc = parsed.epochs[parsed.epochs.is_clean].assign(clean_flag=np.float32(1.0))
    cat = pd.DataFrame({"snid": [1001, 1002, 1003], "label": [2, 0, 0],
                        "mjd_trigger": [56503.0, -9.0, -9.0], "mjd_detect_first": [56500.0, 56601.0, 0.0],
                        "mjd_first_clean": [56500.1, 56601.0, 56700.0]})
    anchor = causal_anchor(cat)
    assert anchor.tolist() == [56503.0, 56601.0, 56700.0]  # trigger > detect_first > first clean fallback
    cache = build_sequence_cache(lc, cat.snid.to_numpy())
    assert cache["offsets"].tolist() == [0, 3, 4, 5]
    ds = LightCurveSequenceDataset(cache, cat)
    assert len(ds) == 3 and ds[0]["length"] == 3
    batch = collate_sequences([ds[i] for i in range(3)])
    assert batch["t"].shape == (3, 3) and batch["mask"].sum().item() == 5
    assert batch["label"].tolist() == [2, 0, 0] and torch.isfinite(batch["fluxcal"]).all()
    assert (batch["fluxcal"] < 0).any()  # negative fluxes survive
    tr = LightCurveSequenceDataset(cache, cat, truncate_days=0.0)
    assert tr[0]["length"] == 2  # epoch at 56503.2 > trigger 56503.0 removed
    assert (tr[0]["t"] <= 0).all()
    # Changing post-cutoff flux leaves the truncated prefix bit-identical (no future leakage)
    cache2 = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in cache.items()}
    cache2["fluxcal"][2] = 1e5
    tr2 = LightCurveSequenceDataset(cache2, cat, truncate_days=0.0)
    assert torch.equal(tr[0]["fluxcal"], tr2[0]["fluxcal"])


def test_zip_member_crc_and_sim_discovery(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("R/1_SIMULATIONS/SNIa_SIMULATIONS/SHARD_A-0001/x_SNIaMODEL0-0001_HEAD.FITS.gz", b"head")
        zf.writestr("R/1_SIMULATIONS/SNIa_SIMULATIONS/SHARD_A-0001/x_SNIaMODEL0-0001_PHOT.FITS.gz", b"phot")
        zf.writestr("R/1_SIMULATIONS/SNIa_SIMULATIONS/SHARD_A-0001/SHARD_A-0001.README", b"doc")
        zf.writestr("R/1_SIMULATIONS/SNIa_SIMULATIONS/SHARD_A-0002/x_SNIaMODEL0-0002_HEAD.FITS.gz", b"other")
        zf.writestr("R/3_CLASSIFICATION/DES_classification.csv", b"CID,CIDint\n1,1\n")
    buf.seek(0)
    with zipfile.ZipFile(buf) as zf:
        found = discover_sim_members(zf.namelist(), "SHARD_A-0001")
        assert len(found["HEAD"]) == 1 and len(found["PHOT"]) == 1 and found["README"]
        with pytest.raises(FileNotFoundError, match="Available shards"):
            discover_sim_members(zf.namelist(), "SHARD_B-0001")
        entry = extract_zip_member(zf, "R/3_CLASSIFICATION/DES_classification.csv", tmp_path / "c.csv", url="x")
        assert entry["bytes"] == 15 and entry["sha256"] == sha256_file(tmp_path / "c.csv")
        assert not (tmp_path / "c.csv.tmp").exists()


# ============================================================================================
# Integration checks against the real built outputs (skipped when not built)
# ============================================================================================
needs_build = pytest.mark.skipif(not (PROCESSED / "dataset_summary.json").exists(),
                                 reason="run scripts/build_dataset.py first")


@pytest.fixture(scope="module")
def built():
    cat = pd.read_parquet(PROCESSED / "catalog.parquet")
    lc = pd.read_parquet(PROCESSED / "lightcurves.parquet")
    summary = json.loads((PROCESSED / "dataset_summary.json").read_text())
    return cat, lc, summary


@pytest.mark.integration
@needs_build
def test_catalog_counts_and_label_disjointness(built):
    cat, _, summary = built
    assert len(cat) == 19706 and cat["snid"].is_unique
    assert set(cat["label"].unique()) <= {0, 1, 2}
    assert cat["label"].value_counts().sum() == 19706
    # Spectroscopic flags are mutually exclusive and consistent with labels
    flags = cat[["is_spec_ia", "is_spec_non_ia", "is_ambiguous_spec"]].astype(int).sum(axis=1)
    assert (flags <= 1).all()
    assert (cat.loc[cat.label == 2, "is_spec_ia"]).all() and (cat.loc[cat.is_spec_ia, "label"] == 2).all()
    assert (cat.loc[cat.is_spec_non_ia, "label"] == 0).all()
    assert cat.loc[cat.label == 1, "sntype"].isin([0, 5, 101]).all()
    assert (cat.loc[cat.label == 1, "prob_snn_main"] >= 0.5).all()
    assert cat.loc[cat.is_ambiguous_spec, "sntype"].isin([5, 101]).all()
    assert (cat.loc[cat.is_spec_non_ia_strict, "sntype"] < 100).all()
    assert cat.loc[cat.is_spec_ia, "sntype"].isin([1, 4]).all()
    assert (cat.loc[cat.label_hd_strict == 1, "in_des_hd_vincenzi24"] | cat.loc[cat.label_hd_strict == 1, "in_des_hd_dovekie"]).all()
    # Census reconciles to exactly 19,706 rows
    rec = summary["sntype_reconciliation"]
    assert rec["total_rows"] == 19706 and sum(v["count"] for v in rec["census"].values()) == 19706
    assert rec["unmapped_sntypes"] == {}
    assert rec["readme_table_sum"] + rec["readme_sum_diff"] == 19706
    lcnt = summary["label_counts"]
    assert sum(lcnt["label"].values()) == 19706
    assert lcnt["is_spec_ia"] == int(cat.is_spec_ia.sum())
    # Required metadata / anchor columns (C4, C5)
    for col in ("mwebv", "hostgal_photoz", "mjd_trigger", "mjd_detect_first", "mjd_detect_last", "peakmjd",
                "peak_mjd", "field", "field_tier", "split", "cv_fold", "nobs_clean", "has_valid_lc"):
        assert col in cat.columns
    assert set(cat.field_tier) == {"deep", "shallow"}
    assert set(cat.loc[cat.field_tier == "deep", "field"]) <= {"C3", "X3"}


@pytest.mark.integration
@needs_build
def test_splits_zero_overlap_and_splits_json(built):
    cat, _, summary = built
    assert_disjoint(cat)
    sj = json.loads((PROCESSED / "splits.json").read_text())
    s = {k: set(v) for k, v in sj["snids"].items()}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
    assert len(s["train"] | s["val"] | s["test"]) == 19706
    for k in ("train", "val", "test"):
        assert s[k] == set(cat.loc[cat.split == k, "snid"])
    assert (cat.loc[cat.split != "train", "cv_fold"] == -1).all()
    assert set(cat.loc[cat.split == "train", "cv_fold"]) == {0, 1, 2, 3, 4}
    frac = cat.split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.005 and abs(frac["test"] - 0.15) < 0.005
    # each (label, is_spec_non_ia, field_tier) stratum present in every split
    for key, row in summary["split_breakdown"].items():
        if row["total"] >= 20:
            assert min(row["train"], row["val"], row["test"]) > 0, key


@pytest.mark.integration
@needs_build
def test_lightcurves_have_no_sentinels_and_are_clean(built):
    cat, lc, summary = built
    assert summary["fits_audit"]["sentinel_leakage_count"] == 0
    assert summary["fits_audit"]["sentinel_rows_detected"] == 19706
    assert (lc["mjd"] > 0).all() and not (lc["mjd"] == -777.0).any()
    assert ((lc["photflag"] & 1016) == 0).all()
    assert (lc["fluxcalerr"] > 0).all() and np.isfinite(lc["fluxcal"]).all() and (lc["fluxcal"].abs() < 1e6).all()
    assert (lc["fluxcal"] < 0).sum() > 0  # negative fluxes preserved
    assert set(lc["band"].unique()) == {"g", "r", "i", "z"}
    assert lc["snid"].nunique() == int(cat.has_valid_lc.sum())
    n = lc.groupby("snid").size()
    assert (n.reindex(cat.snid).fillna(0).astype(int).to_numpy() == cat.nobs_clean.to_numpy()).all()
    assert (cat.nobs_clean <= cat.nobs_raw).all()


@pytest.mark.integration
@needs_build
def test_sequence_cache_and_dataloader_batching(built):
    cat, lc, _ = built
    cache = load_sequence_cache(PROCESSED / "sequences_cache.pt")
    valid = cat.loc[cat.has_valid_lc, "snid"].to_numpy()
    assert np.array_equal(cache["snids"].numpy(), valid)
    assert cache["offsets"][-1].item() == len(lc) == cache["mjd"].numel()
    assert (cache["mjd"] > 0).all()
    train = cat.loc[(cat.split == "train") & cat.has_valid_lc]
    ds = LightCurveSequenceDataset(cache, cat, train.snid.to_numpy()[:256], label_col="label")
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_sequences)
    b = next(iter(loader))
    assert b["t"].shape[0] == 64 and b["mask"].shape == b["fluxcal"].shape
    assert b["lengths"].max().item() == b["t"].shape[1]
    assert torch.equal(b["mask"].sum(1), b["lengths"])
    assert torch.isfinite(b["fluxcal"]).all() and torch.isfinite(b["t"]).all()
    assert set(b["band_id"][b["mask"]].unique().tolist()) <= {0, 1, 2, 3}
    k0 = int(np.where(valid == b["snid"][0].item())[0][0])
    a, e = cache["offsets"][k0].item(), cache["offsets"][k0 + 1].item()
    assert torch.equal(b["fluxcal"][0, : e - a], cache["fluxcal"][a:e])
    # Causal early-epoch truncation never exceeds anchor + delta
    tr = LightCurveSequenceDataset(cache, cat, train.snid.to_numpy()[:64], truncate_days=5.0)
    assert all((tr[i]["t"] <= 5.0 + 1e-4).all() for i in range(len(tr)))


@pytest.mark.integration
@needs_build
def test_output_manifest_and_sim_sample(built):
    _, _, summary = built
    for name, meta in summary["output_files"].items():
        p = REPO / meta["path"] if not Path(meta["path"]).is_absolute() else Path(meta["path"])
        assert p.exists() and sha256_file(p) == meta["sha256"], name
    assert all("sha256" in v for v in summary["raw_files"].values())
    sim = summary["sim_sample_summary"]
    if sim is None:
        pytest.skip("built without --include-sim-sample")
    sc = pd.read_parquet(PROCESSED / "sim_sample_catalog.parquet")
    sl = pd.read_parquet(PROCESSED / "sim_sample_lightcurves.parquet")
    assert sim["ia_count"] > 0 and sim["non_ia_count"] > 0
    assert ((sc.sim_provenance == "SNIa_SIMULATIONS") == (sc.label_binary == 1)).all()
    assert ((sc.sim_type_index == 1) == (sc.label_binary == 1)).all()
    assert (sl["mjd"] > 0).all() and ((sl["photflag"] & 1016) == 0).all()
    assert set(sl.sim_uid) <= set(sc.sim_uid) and sc.sim_uid.is_unique
