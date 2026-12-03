"""SNANA simulation ingest (``decam_snia.data.snana_sim`` + ``scripts/build_snana_sims.py``).

Fast tests run on a tiny synthetic SNANA product tree (two GENVERSIONs with colliding SNIDs, an Ia model, an Iax
SIMSED model and a V19-like NON1ASED template model, adversarial survey ``SNTYPE`` values). Tests on real
production output skip when ``data/processed/snana_decam_v1`` (or the PIP sample build) is absent.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from decam_snia.data.dataset import FeatureLeakageError, validate_feature_columns
from decam_snia.data.snana_sim import (
    CLASS_INDEX,
    AugmentConfig,
    FitsTableStream,
    LabelMap,
    assign_split_sim,
    augment_tokens,
    build_label_map,
    class_from_name,
    discover_products,
    load_label_map_json,
    lc_window_summary,
    make_uid,
    pack_bandmask,
    parse_readme,
    process_file,
    read_head_table,
    resolve_labels,
    split_uid,
    stratified_folds,
    unpack_bandmask,
)

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.filterwarnings("ignore::astropy.io.fits.verify.VerifyWarning")  # HIERARCH ZP_FLUXCAL
SENT = -777.0

README_IA = """DOCUMENTATION:
  GENVERSION: {gv}

#                   NLC_GEN   NLC_WRITE  NSPEC_WRITE  CPU(minutes)
  STAT_SUMMARY:
  - TOTAL              100         {n}         0        0.1

  INPUT_FILES:
  - MASTER    master.input
  SNANA_VERSION:  v12_test

  GENTYPE_TO_NAME:   # GENTYPE-integer    (non)Ia   transient-Name     FITS-prefix
    1:  Ia       SALT3.DOVEKIE         SNIaMODEL00

  INPUT_KEYS_SNIaMODEL00:
    GENTYPE:                 1  # true type
    SNTYPE:                  1  101  # spec Type, photID type
    GENMODEL:                $SNDATA_ROOT/models/SALT3/SALT3.DOVEKIE
    RANSEED:                 12345
"""

README_CC = """DOCUMENTATION:
  GENVERSION: {gv}
  STAT_SUMMARY:
  - TOTAL              900         {n}         0        0.5
  GENTYPE_TO_NAME:   # GENTYPE-integer    (non)Ia   transient-Name     FITS-prefix
    11:  nonIa    SNIax                 NONIaMODEL00
    20:  nonIa    IIb+Ic+Ic-BL          NONIaMODEL01

  INPUT_KEYS_NONIaMODEL00:
    GENTYPE:                 11  # true type
    GENMODEL:                $PLASTICC_ROOT/model_libs_updates/SIMSED.SNIax
    RANSEED:                 777
  INPUT_KEYS_NONIaMODEL01:
    GENTYPE:                 20  # true type
    GENMODEL:                $SNDATA_ROOT/models/NON1ASED/NON1ASED.V19_CC_noHostXT
    NON1A_KEYS:              5 INDEX WGT MAGOFF MAGSMEAR SNTYPE
    NON1A:
    - 834 0.007841 0.05 0.72 21
    - 864 0.027069 0.75 0.70 25
    - 830 0.009919 -0.10 1.15 23
    - 812 0.009919 -0.10 1.15 32
    - 813 0.009919 -0.10 1.15 35
    RANSEED:                 778
"""


def _lc(rng, peak, amp, n_nights=18, start=-40.0, cad=7.0, multi_season=False):
    eps = []
    days = start + cad * np.arange(n_nights)
    if multi_season:
        days = np.concatenate([days, 250 + cad * np.arange(6)])
    for d in days:
        for b in "griz":
            t = peak + d + 0.01 * "griz".index(b)
            f = amp * np.exp(-0.5 * (d / 15.0) ** 2) * (1 if d > -25 else 0) + rng.normal(0, 3.0)
            eps.append((t, b, f, 3.0, 4096 if f > 15 else 0))
    return eps


def write_product(d: Path, gv: str, models: list[tuple[str, list[dict]]], readme: str, band_col: str = "BAND",
                  gz: bool = True, zp: float | None = 27.5) -> list[Path]:
    """Write ``<gv>/<gv>_<prefix>_{HEAD,PHOT}.FITS[.gz]`` (1-based inclusive pointers, -777 sentinels) + README."""
    pdir = d / gv
    pdir.mkdir(parents=True)
    heads = []
    n_tot = 0
    for prefix, objs in models:
        rows, head = [], []
        for o in objs:
            start = len(rows) + 1
            for (t, b, f, e, pf) in o["epochs"]:
                rows.append((t, b if band_col == "FLT" else f"DES-{b}", pf, f, e))
            end = len(rows)
            rows.append((SENT, "-", 0, 0.0, 0.0))
            head.append((o, start, end))
        n_tot += len(objs)
        H = lambda k, dflt=np.nan: [o.get(k, dflt) for o, _, _ in head]  # noqa: E731
        hcols = [
            fits.Column("SNID", "16A", array=[str(o["snid"]).ljust(16) for o, _, _ in head]),
            fits.Column("SNTYPE", "J", array=H("sntype", 101)),
            fits.Column("NOBS", "J", array=[e - s + 1 for _, s, e in head]),
            fits.Column("PTROBS_MIN", "J", array=[s for _, s, _ in head]),
            fits.Column("PTROBS_MAX", "J", array=[e for _, _, e in head]),
            fits.Column("MWEBV", "E", array=H("mwebv", 0.02)),
            fits.Column("PEAKMJD", "E", array=H("peakmjd")),
            fits.Column("HOSTGAL_SPECZ", "E", array=H("hostz", -9.0)),
            fits.Column("HOSTGAL_SPECZ_ERR", "E", array=H("hostz_err", 0.0001)),
            fits.Column("HOSTGAL_MAG_r", "E", array=H("hmag_r", 21.0)),
            fits.Column("HOSTGAL_NMATCH", "J", array=H("nmatch", 1)),
            fits.Column("SIM_TYPE_INDEX", "J", array=H("gentype")),
            fits.Column("SIM_TEMPLATE_INDEX", "J", array=H("template", 0)),
            fits.Column("SIM_REDSHIFT_CMB", "E", array=H("z")),
            fits.Column("SIM_DLMU", "E", array=H("dlmu", 41.0)),
            fits.Column("SIM_AV", "E", array=H("av", 0.1)),
            fits.Column("SIM_SALT2x1", "E", array=H("x1", -9.0)),
            fits.Column("SIM_SALT2c", "E", array=H("c", -9.0)),
            fits.Column("SIM_PEAKMJD", "E", array=H("peakmjd")),
            fits.Column("SIM_REDSHIFT_HOST", "E", array=H("z")),
            fits.Column("SIM_SEARCHEFF_MASK", "J", array=H("effmask", 5)),
        ] + [fits.Column(f"SIM_PEAKMAG_{b}", "E", array=H("pkmag", 22.0)) for b in "griz"]
        pcols = [
            fits.Column("MJD", "D", array=[r[0] for r in rows]),
            fits.Column(band_col, "20A" if band_col == "BAND" else "2A", array=[r[1] for r in rows]),
            fits.Column("PHOTFLAG", "J", array=[r[2] for r in rows]),
            fits.Column("FLUXCAL", "E", array=[r[3] for r in rows]),
            fits.Column("FLUXCALERR", "E", array=[r[4] for r in rows]),
            fits.Column("SIM_MAGOBS", "E", array=[25.0] * len(rows)),   # per-epoch truth: must never be read
        ]
        sfx = ".FITS.gz" if gz else ".FITS"
        hp, pp = pdir / f"{gv}_{prefix}_HEAD{sfx}", pdir / f"{gv}_{prefix}_PHOT{sfx}"
        prim = fits.PrimaryHDU()
        if zp is not None:
            prim.header["ZP_FLUXCAL"] = zp
        fits.HDUList([prim, fits.BinTableHDU.from_columns(hcols)]).writeto(hp)
        fits.HDUList([prim.copy(), fits.BinTableHDU.from_columns(pcols)]).writeto(pp)
        heads.append(hp)
    (pdir / f"{gv}.README").write_text(readme.format(gv=gv, n=n_tot))
    (pdir / f"{gv}.LIST").write_text("\n".join(h.name.replace(".gz", "") for h in heads) + "\n")
    return heads


def make_tree(tmp: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = tmp / "SIMOUT"
    root.mkdir()
    ia = [{"snid": 100 + i, "sntype": 1 if i % 2 else 101, "gentype": 1, "z": 0.1 + 0.08 * i, "peakmjd": 57000 + 30 * i,
           "x1": 0.5, "c": 0.02, "hostz": 0.1 + 0.08 * i if i % 3 else -9.0,
           "epochs": _lc(rng, 57000 + 30 * i, 120, multi_season=(i == 0))} for i in range(10)]
    write_product(root, "TEST_DECAM_V1_TRAIN_IA-0001", [("SNIaMODEL00", ia)], README_IA)
    iax = [{"snid": 100 + i, "sntype": 1, "gentype": 11, "template": 385, "z": 0.2 + 0.05 * i, "peakmjd": 57100 + 20 * i,
            "epochs": _lc(rng, 57100 + 20 * i, 80)} for i in range(5)]
    cc_t = [834, 864, 830, 812, 813, 864, 834, 830, 812, 864]
    cc = [{"snid": 105 + i, "sntype": 101, "gentype": 20, "template": t, "z": 0.05 + 0.04 * i, "peakmjd": 56800 + 25 * i,
           "epochs": _lc(rng, 56800 + 25 * i, 90, n_nights=12)} for i, t in enumerate(cc_t)]
    # one object with < 4 clean epochs (every epoch flagged by bit 8 of the 1016 reject mask) -> dropped
    bad = {"snid": 999, "sntype": 101, "gentype": 20, "template": 834, "z": 0.3, "peakmjd": 57000,
           "epochs": [(57000 + i, "g", 10.0, 3.0, 8) for i in range(6)]}
    write_product(root, "TEST_DECAM_V1_TRAIN_NONIA-0001", [("NONIaMODEL00", iax), ("NONIaMODEL01", cc + [bad])],
                  README_CC, band_col="FLT")
    return root


@pytest.fixture(scope="module")
def tree(tmp_path_factory) -> Path:
    return make_tree(tmp_path_factory.mktemp("snana"))


# --------------------------------------------------------------------------------------------- label map
def test_readme_parser_and_label_map_round_trip(tree):
    prods = discover_products(tree)
    assert [p.genversion for p in prods] == ["TEST_DECAM_V1_TRAIN_IA-0001", "TEST_DECAM_V1_TRAIN_NONIA-0001"]
    assert [f.prefix for f in prods[1].files] == ["NONIaMODEL00", "NONIaMODEL01"]
    r = parse_readme(prods[1].readme)
    assert r["models"]["NONIaMODEL01"].gentype == 20 and r["models"]["NONIaMODEL01"].non1a[830] == 23
    assert r["models"]["NONIaMODEL00"].ranseed == 777 and r["stat_summary"]["TOTAL"]["NLC_WRITE"] == 16
    lm = build_label_map(prods)
    lm2 = LabelMap.from_json(json.loads(json.dumps(lm.to_json())))
    assert lm2.gentypes == lm.gentypes and lm2.templates == lm.templates
    assert lm.gentypes[1]["class"] == "Ia" and lm.gentypes[11]["class"] == "Iax"
    assert lm.gentypes[20]["class"] is None          # template model: class only via the NON1A table
    L = resolve_labels(lm2, [1, 11, 20, 20, 20, 20, 20, 20, 77], [0, 385, 834, 864, 830, 812, 813, 999, 0])
    assert L["class_name"].tolist() == ["Ia", "Iax", "CC_II", "CC_II", "CC_II", "CC_Ibc", "CC_Ibc", "unresolved",
                                        "unresolved"]
    assert L["subtype"].tolist()[:7] == ["Ia", "Iax", "IIn", "II", "IIb", "Ib", "Ic-BL"]
    assert L["binary_ia"].tolist() == [1, 0, 0, 0, 0, 0, 0, -1, -1]
    assert L["class3"].tolist() == [0, -1, 1, 1, 1, 2, 2, -1, -1]
    assert L["template_sntype"].tolist()[2:7] == [21, 25, 23, 32, 35]


@pytest.mark.parametrize("schema", ["dict", "list"])
def test_label_map_json_schemas_and_conflicts(tmp_path, tree, schema):
    if schema == "dict":
        d = {"gentypes": {"1": {"name": "SALT3", "class": "Ia"}, "42": {"class": "SLSN", "name": "SLSN-I-MOSFIT"},
                          "59": "AGN-DRW", "88": {"class": "Mdwarf"}},
             "templates": {"20": {"834": {"sntype": 21, "subtype": "IIn"}, "999": 32}},
             "template_sntype_names": {"25": "IIP+IIL"}, "genversion_split": {"*_VAL*": "val"}}
    else:
        d = {"gentype_table": [{"gentype": 1, "class": "Ia"}, {"gentype": 42, "class": "SLSN"},
                               {"gentype": 59, "name": "AGN"}, {"gentype": 88, "class": "M-dwarf flare"}],
             "non1a_templates": [{"gentype": 20, "index": 834, "sntype": 21, "subtype": "IIn"},
                                 {"gentype": 20, "index": 999, "sntype": 32}]}
    p = tmp_path / "label_map.json"
    p.write_text(json.dumps(d))
    lm = build_label_map(discover_products(tree), p)
    assert lm.gentypes[42]["class"] == "SLSN" and lm.gentypes[59]["class"] == "AGN"
    assert lm.gentypes[88]["class"] == "Mdwarf"
    assert lm.template_lookup(20, 999) == 32 and lm.template_lookup(20, 830) == 23   # README table merged
    L = resolve_labels(lm, [42, 59, 88, 20], [0, 0, 0, 999])
    assert L["class_name"].tolist() == ["SLSN", "AGN", "Mdwarf", "CC_Ibc"]
    if schema == "dict":
        assert lm.split_rules == {"*_VAL*": "val"} and lm.template_name(25) == "IIP+IIL"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"gentypes": {"11": {"class": "Ia"}}}))       # Iax declared as normal Ia
    with pytest.raises(ValueError, match="Ia / non-Ia"):
        build_label_map(discover_products(tree), bad)


def test_class_from_name_is_conservative():
    assert class_from_name("SALT3.DOVEKIE") == "Ia" and class_from_name("SIMSED.SNIa-91bg") == "91bg"
    assert class_from_name("SNIax") == "Iax" and class_from_name("SIMSED.TDE-MOSFIT") == "TDE"
    assert class_from_name("SNII") == "CC_II" and class_from_name("SNIb") == "CC_Ibc"
    assert class_from_name("IIb+Ic+Ic-BL") is None and class_from_name("NON1ASED.V19_CC_noHostXT") is None
    assert class_from_name("") is None


def test_split_sim_rules():
    assert assign_split_sim("DECAM_V1_TRAIN_IA-0003") == "train"
    assert assign_split_sim("DECAM_V1_VAL_CC-0001") == "val"
    assert assign_split_sim("DECAM_V1_DATALIKE_R2") == "test_datalike"
    assert assign_split_sim("DECAM_V1_SPECLIKE-0001") == "test_speclike"
    assert assign_split_sim("PIP_D5YR_SIM_V2_DATADESSIM_CC-0001") == "upstream_datalike"
    assert assign_split_sim("DECAM_PHASE0B_IA-0002") == "phase0b"
    assert assign_split_sim("WHATEVER") == "unassigned"
    assert assign_split_sim("WHATEVER", {"WHAT*": "val"}) == "val"


# --------------------------------------------------------------------------------------------- uid
def test_uid_unique_and_invertible():
    gvs = ["DECAM_V1_TRAIN_IA-0001", "DECAM_V1_TRAIN_IA-0002", "DECAM_V1_TRAIN_NONIA-0001"]
    u = np.concatenate([make_uid(g, f, np.arange(1000)) for g in gvs for f in range(3)])
    assert len(np.unique(u)) == len(u) and (u >= 0).all()
    k, f, r = split_uid(make_uid(gvs[2], 5, [0, 7, 2**24 - 1]))
    assert (f == 5).all() and r.tolist() == [0, 7, 2**24 - 1]
    with pytest.raises(ValueError):
        make_uid(gvs[0], 128, [0])
    with pytest.raises(ValueError):
        make_uid(gvs[0], 0, [2**24])


# --------------------------------------------------------------------------------------------- FITS + sentinel
def test_stream_reader_matches_astropy(tree):
    hp = sorted(tree.rglob("*NONIaMODEL01_PHOT.FITS.gz"))[0]
    with FitsTableStream(hp) as s, fits.open(hp) as h:
        a = s.read(7)
        b = s.read(10**9)
        d = h[1].data
        assert s.pos == s.nrows == len(d)
        rows = np.concatenate([a, b])
        for c in ("MJD", "FLUXCAL", "FLUXCALERR", "PHOTFLAG"):
            assert np.allclose(s.column(rows, c, np.float64), np.asarray(d[c], np.float64))
        assert (s.column(rows, "FLT") == np.char.strip(np.asarray(d["FLT"]).astype(str))).all()
    H = read_head_table(sorted(tree.rglob("*NONIaMODEL01_HEAD.FITS.gz"))[0])
    assert H["_n"] == 11 and np.isnan(H["SIM_SALT2mB"]).all() and (H["FIELD"] == "").all()


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")


def _job(prod, f, lm, out, rps=4, **kw):
    return {"genversion": prod.genversion, "file_idx": f.file_idx, "head": f.head, "phot": f.phot, "prefix": f.prefix,
            "shard_dir": str(out), "rows_per_shard": rps, "label_map": lm.to_json(), "legacy_tf80": False,
            "with_grid": False} | kw


def test_process_file_sentinels_labels_and_restart(tree, tmp_path):
    prods = discover_products(tree)
    lm = build_label_map(prods)
    p = prods[1]
    f = p.files[1]
    out = tmp_path / "shards"
    st = process_file(_job(p, f, lm, out, expected_gentype=20))
    assert st["n_head"] == 11 and st["n_written"] == 10 and st["n_chunks"] == 3
    zs = [np.load(out / n) for n in st["shards"]]
    assert sum(int(z["n_short"]) for z in zs) == 1                # the all-flagged object is dropped
    cls = np.concatenate([z["class_name"] for z in zs])
    snt = np.concatenate([z["snana_sntype"] for z in zs])
    assert set(snt.tolist()) == {101.0} and set(cls.tolist()) == {"CC_II", "CC_Ibc"}   # SNTYPE 101 != Ia
    for z in zs:
        dt = z["tok_dt"]
        assert (dt >= 0).all() and np.isfinite(dt).all()
        mjd = np.repeat(z["tok_mjd0"], np.diff(z["tok_offsets"])) + dt
        assert (mjd > 0).all() and not np.isclose(mjd, SENT).any()
        assert int(z["n_sentinel_missing"]) == 0
        assert not any("magobs" in k.lower() for k in z.files)
    # restart: delete one shard, re-run -> only that shard is rebuilt and it is identical
    ref = dict(np.load(out / st["shards"][1]))
    (out / st["shards"][1]).unlink()
    st2 = process_file(_job(p, f, lm, out, expected_gentype=20))
    assert st2["chunks_done_before"] == 2
    new = np.load(out / st["shards"][1])
    for k in ref:
        assert _same(ref[k], new[k]), k
    # chunk-range jobs produce identical shards
    out3 = tmp_path / "shards3"
    for c in range(3):
        process_file(_job(p, f, lm, out3, expected_gentype=20, chunks=[c, c + 1]))
    for n in st["shards"]:
        a, b = np.load(out / n), np.load(out3 / n)
        assert all(_same(a[k], b[k]) for k in a.files)
    # README GENTYPE disagreeing with SIM_TYPE_INDEX is an error, not a silent relabel
    with pytest.raises(ValueError, match="SIM_TYPE_INDEX"):
        process_file(_job(p, f, lm, tmp_path / "x", expected_gentype=11))


def test_sentinel_inside_slice_raises(tmp_path):
    rng = np.random.default_rng(3)
    objs = [{"snid": 1, "gentype": 1, "z": 0.2, "peakmjd": 57000, "epochs": _lc(rng, 57000, 100)},
            {"snid": 2, "gentype": 1, "z": 0.3, "peakmjd": 57100, "epochs": _lc(rng, 57100, 100)}]
    heads = write_product(tmp_path, "BROKEN_TRAIN-0001", [("SNIaMODEL00", objs)], README_IA)
    with fits.open(heads[0]) as h:
        t = h[1].data.copy()
        t["PTROBS_MAX"][0] += 1                                       # pointer now covers the sentinel row
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(t)]).writeto(heads[0], overwrite=True)
    p = discover_products(tmp_path)[0]
    with pytest.raises(ValueError, match="sentinel|pointer"):
        process_file(_job(p, p.files[0], build_label_map([p]), tmp_path / "s", rps=10))


# --------------------------------------------------------------------------------------------- leakage + folds
@pytest.mark.parametrize("regime", ["lc_only", "phot_all", "des_matched"])
@pytest.mark.parametrize("col", ["sim_redshift_cmb", "SIM_PEAKMAG_r", "sim_template_index", "gentype", "template_index",
                                 "class_multi", "binary_ia", "snana_sntype", "SNTYPE", "split_sim", "uid",
                                 "genversion", "sim_mjd_explode", "subtype", "label_source"])
def test_truth_columns_rejected_everywhere(regime, col):
    with pytest.raises(FeatureLeakageError):
        validate_feature_columns(["n_clean", col], regime)


def test_stored_feature_channels_pass_leakage_check():
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_snana_sims as B
    res = B.leakage_check()
    assert res["lc_only"] > 100 and "hostgal_specz" in res["des_matched"]


def test_stratified_folds_class_x_z():
    rng = np.random.default_rng(0)
    n = 5000
    cm = rng.integers(0, 4, n)
    z = rng.uniform(0.01, 1.4, n)
    cm[:7] = -1
    grp = np.where(np.arange(n) < 4000, "train", "val")
    f = stratified_folds(cm, z, grp)
    assert (f[:7] == -1).all() and set(np.unique(f[7:])) == {0, 1, 2, 3, 4}
    zb = np.digitize(z, [0.2, 0.4, 0.6, 0.8, 1.0, 1.5])
    for g in ("train", "val"):
        m = (grp == g) & (cm >= 0)
        for c in range(4):
            for b in range(6):
                k = np.bincount(f[m & (cm == c) & (zb == b)], minlength=5)
                assert k.max() - k.min() <= 1
    assert np.array_equal(f, stratified_folds(cm, z, grp))           # deterministic


# --------------------------------------------------------------------------------------------- summaries + augmentation
def test_window_summary_definitions():
    t = np.array([57000.0, 57000.02, 57007.0, 57014.0, 57250.0, 57257.0])
    b = np.array([0, 1, 0, 0, 2, 3])
    f = np.array([10.0, 50.0, 100.0, 20.0, -12.0, 1.0])
    e = np.full(6, 3.0)
    s = dict(zip(["n_clean", "t_first_rel", "t_last_rel", "span", "n_season", "n_nights", "max_gap"],
                 lc_window_summary(t, b, f, e, f > 15, 57007.0)[:7]))
    assert s == {"n_clean": 6, "t_first_rel": -7.0, "t_last_rel": 250.0, "span": 257.0, "n_season": 2, "n_nights": 5,
                 "max_gap": 236.0}


def test_augmentations_off_by_default_and_seeded():
    rng = np.random.default_rng(1)
    n = 400
    dt = np.sort(rng.uniform(0, 300, n)).astype(np.float32)
    bm = pack_bandmask(rng.integers(0, 4, n), np.ones(n, bool), rng.random(n) < 0.3)
    f = rng.normal(50, 5, n).astype(np.float32)
    e = np.full(n, 3.0, np.float32)
    orig = [a.copy() for a in (dt, bm, f, e)]
    out = augment_tokens(dt, bm, f, e, AugmentConfig())
    assert all(np.array_equal(a, b) for a, b in zip(out[:4], orig))
    cfg = AugmentConfig(seed=7, photflag_bits=True, photflag_bit_rates={32: 0.5, 4096: 0.2}, outliers=True,
                        outlier_epoch_frac=0.1, fluxerr_rescale=True, fluxerr_scale=1.1)
    a1, a2 = augment_tokens(dt, bm, f, e, cfg), augment_tokens(dt, bm, f, e, cfg)
    assert all(np.array_equal(x, y) for x, y in zip(a1[:4], a2[:4]))
    assert all(np.array_equal(a, b) for a, b in zip((dt, bm, f, e), orig))     # inputs untouched
    band, clean, det = unpack_bandmask(a1[1])
    assert np.array_equal(band, unpack_bandmask(bm)[0])
    assert 0.35 < 1 - clean.mean() < 0.65 and ((a1[4] & 32) > 0).sum() == (~clean).sum()
    assert np.isclose(a1[3], 3.3).all() and (a1[2] / a1[3] < -2.5).mean() > 0.05


# --------------------------------------------------------------------------------------------- end-to-end build
def test_build_script_end_to_end(tree, tmp_path):
    out = tmp_path / "proc"
    cmd = [sys.executable, str(ROOT / "scripts" / "build_snana_sims.py"), "--sim-root", str(tree), "--out", str(out),
           "--workers", "1", "--rows-per-shard", "4", "--chunks-per-job", "2", "--no-real", "--sample-tag", "fixture",
           "--label-map", str(tmp_path / "absent.json"), "--sim-inputs", str(tmp_path / "absent"),
           "--phase0b-json", str(tmp_path / "absent.json")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    cat = pd.read_parquet(out / "catalog.parquet")
    assert len(cat) == 25 and cat["uid"].is_unique
    assert cat["raw_snid"].duplicated().any()                         # SNIDs collide across GENVERSIONs
    assert set(cat["split_sim"].astype(str)) == {"train"}
    assert (cat.groupby("class_name", observed=True).size().to_dict()
            == {"CC_II": 7, "CC_Ibc": 3, "Ia": 10, "Iax": 5})
    assert (cat.loc[cat["class_name"] == "Ia", "snana_sntype"].isin([1, 101])).all()
    assert (cat["binary_ia"] == (cat["class_name"] == "Ia")).all()
    off = np.load(out / "tok_offsets.npy")
    assert off[-1] == len(np.load(out / "tok_flux.npy")) and (np.diff(off) == cat["tok_len"]).all()
    assert cat.loc[cat["raw_snid"] == "100", "n_season"].max() == 2   # full multi-season LC kept (no cropping)
    assert cat["tok_len"].max() > 80 and (cat["tok_len"] == cat["n_clean"]).all()
    aux = np.load(out / "aux_targets.npy")
    ia = (cat["class_name"] == "Ia").to_numpy()
    assert np.isfinite(aux[ia, 6]).all() and np.isnan(aux[~ia, 6]).all()      # x1 only for Ia
    assert np.allclose(aux[:, 0], cat["sim_redshift_cmb"], equal_nan=True)
    for name, shape in (("snn_steps", (25, 64, 13)), ("gp_grid", (25, 10, 65)), ("tab_feats", (25, 101)),
                        ("hostz", (25, 4))):
        assert np.load(out / f"{name}.npy", mmap_mode="r").shape == shape
    hz = np.load(out / "hostz.npy")
    assert ((hz[:, 2] == 1) == (cat["hostz_missing"] == 1)).all()
    m = json.loads((out / "manifest.json").read_text())
    assert m["counts"]["unresolved_label_rows"] == 0 and m["merge"]["n_short"] == 1 and not m["failures"]
    assert all(v["sha256"] for e in m["products"] for v in e["files"].values())
    assert m["seeds"]["ranseed_by_product_model"]["TEST_DECAM_V1_TRAIN_NONIA-0001"]["NONIaMODEL01"] == 778
    assert set(cat["cv_fold"]) <= {0, 1, 2, 3, 4}
    # restart: a second run reuses every shard and reproduces the catalog
    r2 = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r2.returncode == 0 and "0 new LCs" in r2.stdout
    pd.testing.assert_frame_equal(cat, pd.read_parquet(out / "catalog.parquet"))


# --------------------------------------------------------------------------------------------- real outputs (skip if absent)
REAL_OUTS = [ROOT / "data" / "processed" / "snana_decam_v1", ROOT / "data" / "processed" / "snana_pip_d5yr_sim_v2"]


@pytest.mark.integration
@pytest.mark.parametrize("d", REAL_OUTS, ids=lambda p: p.name)
def test_built_sim_products(d):
    if not (d / "catalog.parquet").exists():
        pytest.skip(f"{d} not built")
    cat = pd.read_parquet(d / "catalog.parquet", columns=["uid", "class_multi", "cv_fold", "tok_len", "label_source",
                                                         "binary_ia", "split_sim"])
    assert cat["uid"].is_unique
    off = np.load(d / "tok_offsets.npy", mmap_mode="r")
    assert len(off) == len(cat) + 1 and (np.diff(off) == cat["tok_len"].to_numpy()).all()
    assert (cat.loc[cat["class_multi"] >= 0, "cv_fold"] >= 0).all()
    assert ((cat["binary_ia"] == 1) == (cat["class_multi"] == CLASS_INDEX["Ia"])).all()
    m = json.loads((d / "manifest.json").read_text())
    assert not m["failures"]


@pytest.mark.integration
def test_upstream_pip_readme_labels():
    rd = sorted((ROOT / "data" / "raw" / "simulations").rglob("PIP_D5YR_SIM_V2_DATADESSIM_CC-0001.README"))
    if not rd:
        pytest.skip("PIP_D5YR_SIM_V2 sample not downloaded")
    r = parse_readme(rd[0])
    gts = sorted({m.gentype for m in r["models"].values()})
    assert gts == [11, 20, 91]
    ntempl = sum(len(m.non1a) for m in r["models"].values())
    assert ntempl > 50
    lm = build_label_map(discover_products(rd[0].parent))
    assert lm.gentypes[11]["class"] == "Iax" and lm.gentypes[91]["class"] == "91bg"
    codes = {s for t in lm.templates.values() for s in t.values()}
    assert codes <= {21, 23, 25, 32, 33, 35}


README_DIRECT = """DOCUMENTATION:
  OVERVIEW:
    SURVEY:       DES
    SNANA_VERSION: v12_02g-76-gb8c70e42
  INPUT_KEYS:
    GENVERSION:              {gv}
    GENTYPE:                 11  # true type
    GENMODEL:                $PLASTICC_ROOT/model_libs_updates/SIMSED.SNIax
    RANSEED:                 4242
  GENTYPE_TO_NAME:  # GENTYPE:  [non]Ia   type
    11:  nonIa    SNIax
{tail}"""


def test_direct_snana_readme_empty_list_and_incomplete(tmp_path):
    """Layout written by a bare snana.exe run: README with OVERVIEW / INPUT_KEYS (no prefix) / OUTPUT_SUMMARY,
    an empty .LIST, uncompressed FITS; a job still running (no OUTPUT_SUMMARY) is skipped."""
    rng = np.random.default_rng(5)
    objs = [{"snid": i, "gentype": 11, "template": 3, "z": 0.3, "peakmjd": 57000 + i, "epochs": _lc(rng, 57000 + i, 90)}
            for i in range(3)]
    done = "  OUTPUT_SUMMARY:\n    CPU_MINUTES:       0.65\n    NGENLC_TOT:        300    # x\n    NGENLC_WRITE:      3    # y\n"
    for gv, tail in (("DECAM_V1_TRAIN_IAX-0001", done), ("DECAM_V1_TRAIN_IAX-0002", "")):
        write_product(tmp_path, gv, [("X", objs)], README_DIRECT.replace("{tail}", tail), gz=False)
        (tmp_path / gv / f"{gv}.LIST").write_text("")
        for f in (tmp_path / gv).glob("*_X_*"):
            f.rename(f.with_name(f.name.replace("_X_", "_")))
    r = parse_readme(tmp_path / "DECAM_V1_TRAIN_IAX-0001" / "DECAM_V1_TRAIN_IAX-0001.README")
    assert r["genversion"] == "DECAM_V1_TRAIN_IAX-0001" and r["snana_version"] == "v12_02g-76-gb8c70e42"
    assert r["stat_summary"]["TOTAL"]["NLC_WRITE"] == 3 and r["models"][""].ranseed == 4242
    prods = discover_products(tmp_path)
    assert [len(p.files) for p in prods] == [1, 0] and "not finished" in prods[1].missing[0]
    assert len(discover_products(tmp_path, include_incomplete=True)[1].files) == 1
    lm = build_label_map(prods)
    st = process_file(_job(prods[0], prods[0].files[0], lm, tmp_path / "s", rps=10, expected_gentype=11))
    z = np.load(tmp_path / "s" / st["shards"][0])
    assert z["class_name"].tolist() == ["Iax"] * 3


# --------------------------------------------------------------------------------------------- v1 pilot additions
def _one_product(tmp, gv, zp, scale=1.0, effmask=5):
    rng = np.random.default_rng(11)
    objs = [{"snid": i, "gentype": 1, "z": 0.3, "peakmjd": 57000 + i, "effmask": effmask, "x1": 0.1, "c": 0.0,
             "epochs": [(t, b, f * scale, e * scale, pf) for t, b, f, e, pf in _lc(rng, 57000 + i, 100)]}
            for i in range(3)]
    write_product(tmp, gv, [("SNIaMODEL00", objs)], README_IA, zp=zp)
    p = [q for q in discover_products(tmp) if q.genversion == gv][0]
    return p, build_label_map([p])


def test_zero_point_rescaled_to_27p5(tmp_path):
    p1, lm1 = _one_product(tmp_path, "DV1_TRAIN_IA-0001", 27.5)
    s = 10 ** (0.4 * (31.4 - 27.5))
    p2, lm2 = _one_product(tmp_path, "PHASE0B_D5YR_DATADESSIM_IA-0001", 31.4, scale=s)
    z1 = np.load(tmp_path / "a" / process_file(_job(p1, p1.files[0], lm1, tmp_path / "a", rps=10))["shards"][0])
    st2 = process_file(_job(p2, p2.files[0], lm2, tmp_path / "b", rps=10))
    z2 = np.load(tmp_path / "b" / st2["shards"][0])
    assert st2["zp_fluxcal"] == 31.4 and float(z2["zp_fluxcal_raw"]) == 31.4
    assert np.allclose(z1["tok_flux"], z2["tok_flux"], rtol=1e-5) and np.allclose(z1["tok_fluxerr"], z2["tok_fluxerr"], rtol=1e-5)
    # no header: unknown product -> loud failure; a known 27.5 product (PIP_*) or an explicit assumption -> ok
    p3, lm3 = _one_product(tmp_path, "DV1_TRAIN_IA-0002", None)
    with pytest.raises(ValueError, match="ZP_FLUXCAL"):
        process_file(_job(p3, p3.files[0], lm3, tmp_path / "c", rps=10))
    assert process_file(_job(p3, p3.files[0], lm3, tmp_path / "c", rps=10, assume_zp_fluxcal=27.5))["zp_fluxcal"] == 27.5
    p4, lm4 = _one_product(tmp_path, "PIP_D5YR_SIM_V2_DATADESSIM_IA-0001", None)
    assert process_file(_job(p4, p4.files[0], lm4, tmp_path / "d", rps=10))["zp_fluxcal"] == 27.5


def test_zhost_eff_pass_decoding():
    from decam_snia.data.snana_sim import zhost_eff_pass
    assert zhost_eff_pass([1, 5, 13, 11, 15, np.nan]).tolist() == [0, 1, 1, 0, 1, -1]


def test_hostz_policies():
    from decam_snia.data.snana_sim import hostz_inputs
    n = 4000
    rng = np.random.default_rng(0)
    zt = rng.uniform(0.05, 1.2, n)
    cls = rng.integers(0, 2, n)
    miss = rng.random(n) < np.where(cls == 1, 0.5, 0.1)        # class-correlated, like the pilot Ia
    hostless = rng.random(n) < 0.05
    spec = np.where(miss | hostless, -9.0, zt)
    cat = pd.DataFrame({"hostgal_specz": spec, "hostgal_specz_err": np.where(spec > 0, 1e-4, -9.0), "mwebv": 0.02,
                        "sim_redshift_host": zt, "hostless": hostless})
    a, ma = hostz_inputs(cat, "as_simulated", return_missing=True)
    assert np.array_equal(ma, spec <= 0) and np.allclose(a[ma, 0], -1)
    b, mb = hostz_inputs(cat, "all_available", return_missing=True)
    assert np.array_equal(mb, hostless) and np.allclose(b[~mb, 0], zt[~mb], atol=1e-6)
    c, mc = hostz_inputs(cat, "missing_at_random", rate=0.2, seed=3, return_missing=True)
    extra = mc & ~hostless
    for k in (0, 1):                                            # class-independent at the requested rate
        assert abs(extra[(cls == k) & ~hostless].mean() - 0.2) < 0.03
    assert np.array_equal(mc, hostz_inputs(cat, "missing_at_random", rate=0.2, seed=3, return_missing=True)[1])
    with pytest.raises(ValueError):
        hostz_inputs(cat, "nonsense")


@pytest.mark.parametrize("col", ["sim_redshift_host", "sim_searcheff_mask", "sim_redshift_flag", "zhost_eff_pass",
                                 "speclike_weight", "speclike_accept", "sim_window", "zp_fluxcal_raw"])
def test_new_truth_columns_rejected(col):
    for regime in ("lc_only", "phot_all", "des_matched"):
        with pytest.raises(FeatureLeakageError):
            validate_feature_columns([col], regime)


def test_speclike_accept_and_tags_in_build(tmp_path):
    rng = np.random.default_rng(2)
    root = tmp_path / "SIMOUT"
    root.mkdir()
    for gv in ("DV1PILOT_SPECLIKE_IA_P270-0001", "DV1PILOT_DATALIKE_IA_R3-0001"):
        objs = [{"snid": 10 + i, "gentype": 1, "z": 0.2 + 0.1 * i, "peakmjd": 57000 + 9 * i, "effmask": 13 if i % 2 else 9,
                 "x1": 0.0, "c": 0.0, "epochs": _lc(rng, 57000 + 9 * i, 100)} for i in range(6)]
        write_product(root, gv, [("SNIaMODEL00", objs)], README_IA)
    pd.DataFrame({"SNID": [10, 11, 12, 13, 14], "m_true_i": 22.0, "weight": [0.1, 0.2, 0.3, 0.4, 0.5],
                  "accept": [1, 0, 1, 0, 1]}).to_csv(root / "DV1PILOT_SPECLIKE_IA_P270-0001" /
                                                     "DV1PILOT_SPECLIKE_IA_P270-0001.SPECLIKE_ACCEPT.csv", index=False)
    lm = tmp_path / "lm.json"
    lm.write_text(json.dumps({"genversion_split": {"DV1*_SPECLIKE_*": "test_speclike", "DV1*_DATALIKE_*": "test_datalike"}}))
    out = tmp_path / "proc"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_snana_sims.py"), "--sim-root", str(root), "--out",
                        str(out), "--workers", "1", "--no-real", "--no-grid", "--label-map", str(lm),
                        "--skip-arrays", "snn_steps,tab_feats", "--sim-inputs", str(tmp_path / "x")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    cat = pd.read_parquet(out / "catalog.parquet").set_index(["genversion", "raw_snid"]).sort_index()
    sp = cat.loc["DV1PILOT_SPECLIKE_IA_P270-0001"]
    assert sp["speclike_accept"].tolist() == [1, 0, 1, 0, 1, -1]          # SNID 15 has no CSV entry
    assert np.allclose(sp["speclike_weight"].to_numpy()[:5], [0.1, 0.2, 0.3, 0.4, 0.5]) and np.isnan(sp["speclike_weight"].iloc[5])
    dl = cat.loc["DV1PILOT_DATALIKE_IA_R3-0001"]
    assert (dl["speclike_accept"] == -1).all() and (dl["datalike_realization"] == 3).all() and (dl["sim_window"] == "main").all()
    assert (sp["sim_window"] == "P270").all() and set(cat["split_sim"]) == {"test_speclike", "test_datalike"}
    assert dl["zhost_eff_pass"].tolist() == [0, 1, 0, 1, 0, 1]
    assert {"sim_redshift_host", "sim_searcheff_mask", "hostless"} <= set(cat.columns)
    assert not (out / "snn_steps.npy").exists() and not (out / "tab_feats.npy").exists()
    m = json.loads((out / "manifest.json").read_text())
    assert m["merge"]["speclike_rows_without_accept_entry"] == {"DV1PILOT_SPECLIKE_IA_P270-0001": 1}


def test_genversion_tags_v1b():
    from decam_snia.data.snana_sim import parse_genversion_tags as T
    assert T("DV1_TRAIN_IA-0003") == {"sim_window": "main", "datalike_realization": -1}
    assert T("DV1_TRAIN_II_P310-0002") == {"sim_window": "P310", "datalike_realization": -1}
    assert T("DV1_DATALIKE_IA_P230_R4-0001") == {"sim_window": "P230", "datalike_realization": 4}
    assert T("DV1_DATALIKE_AGN_R2_T07-0001") == {"sim_window": "main", "datalike_realization": 2}
    assert T("DV1_DATALIKE_AGN_P350_R5_T00-0001") == {"sim_window": "P350", "datalike_realization": 5}
    assert T("DV1PILOT_TRAIN_IBC_W2-0001")["sim_window"] == "W2"


# --------------------------------------------------------------------------------------------- augmentation calibration
#: the production ingest (the augmentation defaults are calibrated on its test_datalike product)
PILOTB = ROOT / "data" / "processed" / "snana_decam_v1"


def test_augment_defaults_json_loaded():
    from decam_snia.data.snana_sim import AUGMENT_DEFAULTS_JSON, load_augment_defaults
    assert AUGMENT_DEFAULTS_JSON.exists()
    d = load_augment_defaults()
    cfg = AugmentConfig()
    assert not cfg.any()                                       # every flag OFF by default
    assert cfg.photflag_bit_rates == d["photflag_bit_rates"] and 2048 not in cfg.photflag_bit_rates
    assert 4096 not in cfg.photflag_bit_rates and cfg.outlier_epoch_frac == d["outlier_epoch_frac"]
    assert 0.5 < cfg.fluxerr_scale < 2.0


@pytest.mark.integration
def test_augment_defaults_reproduce_real_rates_on_pilot():
    """With the committed defaults switched ON, production data-like light curves acquire the real reject fraction, S/N < -3
    epoch fraction and sky-limited FLUXCALERR (tolerances: 0.3 pp, 0.3 pp, 5%)."""
    from decam_snia.data.snana_sim import AUGMENT_DEFAULTS_JSON
    if not (PILOTB / "catalog.parquet").exists():
        pytest.skip("production ingest not available")
    real = json.loads(AUGMENT_DEFAULTS_JSON.read_text())["real"]
    cat = pd.read_parquet(PILOTB / "catalog.parquet", columns=["split_sim"])
    rows = np.flatnonzero(cat["split_sim"].astype(str).to_numpy() == "test_datalike")
    off = np.load(PILOTB / "tok_offsets.npy")
    fl, er, bm = (np.load(PILOTB / f"tok_{n}.npy", mmap_mode="r") for n in ("flux", "fluxerr", "bandmask"))
    stored0 = np.asarray(bm[off[rows[0]]:off[rows[0] + 1]]).copy()
    cfg = AugmentConfig(seed=1, photflag_bits=True, outliers=True, fluxerr_rescale=True)
    rng = np.random.default_rng(1)
    rej, neg, faint, n_clean = 0, 0, [], 0
    n_all = 0
    for r in rows:
        a, b = off[r], off[r + 1]
        _, bmo, f, e, _ = augment_tokens(np.zeros(b - a), bm[a:b], fl[a:b], er[a:b], cfg, rng)
        _, clean, _ = unpack_bandmask(bmo)
        n_all += len(f)
        rej += int((~clean).sum())
        snr = f[clean] / e[clean]
        n_clean += int(clean.sum())
        neg += int((snr < -3).sum())
        faint.append(e[clean][np.abs(snr) < 2])
    assert abs(rej / n_all - real["reject_frac_mask1016"]) < 0.003
    assert abs(neg / n_clean - real["snr_lt_m3_frac_clean"]) < 0.003
    assert abs(np.median(np.concatenate(faint)) / real["skylim_fluxerr_median"] - 1) < 0.05
    assert np.array_equal(stored0, np.asarray(bm[off[rows[0]]:off[rows[0] + 1]]))    # stored arrays untouched


# --------------------------------------------------------------------------------------------- loader adapter
def test_snana_loader_on_the_fly_matches_stored(tree, tmp_path):
    """SnanaZData computes skipped arrays (snn_steps, tab_feats, 80-token tf_*) from the token store identically to
    the arrays the build stores, and exposes the ZData interface."""
    import shutil

    from decam_snia.data.snana_loader import SnanaZData
    full = tmp_path / "full"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_snana_sims.py"), "--sim-root", str(tree), "--out",
                        str(full), "--workers", "1", "--no-real", "--legacy-tf80", "--label-map", str(tmp_path / "x.json"),
                        "--sim-inputs", str(tmp_path / "x")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    lean = tmp_path / "lean"
    shutil.copytree(full, lean, ignore=shutil.ignore_patterns("shards"))
    for n in ("snn_steps", "tab_feats", "tf_tokens", "tf_dt", "tf_band", "tf_len", "tf_s0", "tf_t0"):
        (lean / f"{n}.npy").unlink()
    A, B = SnanaZData(full), SnanaZData(lean)
    assert A.N == B.N == 25 and set(np.unique(B.c3)) <= {0, 1, 2} and (B.y == (B.c3 == 0)).all()
    idx = np.arange(B.N)
    for n in ("snn_steps", "tf_tokens", "tf_dt", "tf_band", "tf_len", "tf_s0", "gp_grid", "hostz", "aux_targets"):
        assert np.allclose(np.asarray(A.mm[n][idx], np.float64), np.asarray(B.mm[n][idx], np.float64),
                           equal_nan=True, atol=1e-3), n
    ta, tb = np.asarray(A.mm["tab_feats"]), np.asarray(B.mm["tab_feats"])
    assert ta.shape == tb.shape == (25, 101) and np.allclose(ta, tb, equal_nan=True, rtol=1e-3, atol=1e-3)
    fit, es, te = B.split(0)
    assert len(np.intersect1d(fit, te)) == 0 and len(fit) + len(es) + len(te) == B.N
    C = SnanaZData(lean, tf_len=160)
    assert C.mm["tf_tokens"][idx].shape == (25, 160, 4) and int(np.asarray(C.mm["tf_len"][idx]).max()) > 80


def test_speclike_accepted_only(tmp_path):
    rng = np.random.default_rng(4)
    root = tmp_path / "SIMOUT"
    root.mkdir()
    for gv in ("DV1_SPECLIKE_IA-0001", "DV1_TRAIN_IA-0001"):
        objs = [{"snid": 10 + i, "gentype": 1, "z": 0.2 + 0.05 * i, "peakmjd": 57000 + 9 * i, "x1": 0.0, "c": 0.0,
                 "epochs": _lc(rng, 57000 + 9 * i, 100)} for i in range(8)]
        write_product(root, gv, [("SNIaMODEL00", objs)], README_IA)
    pd.DataFrame({"SNID": range(10, 18), "weight": 0.5, "accept": [1, 0, 0, 1, 0, 1, 0, 0]}).to_csv(
        root / "DV1_SPECLIKE_IA-0001" / "DV1_SPECLIKE_IA-0001.SPECLIKE_ACCEPT.csv", index=False)
    lm = tmp_path / "lm.json"
    lm.write_text(json.dumps({"genversion_split": {"DV1_SPECLIKE_*": "test_speclike", "DV1_TRAIN_*": "train"}}))
    out = tmp_path / "proc"
    cmd = [sys.executable, str(ROOT / "scripts" / "build_snana_sims.py"), "--sim-root", str(root), "--out", str(out),
           "--workers", "1", "--no-real", "--no-grid", "--label-map", str(lm), "--speclike-accepted-only",
           "--rows-per-shard", "3", "--sim-inputs", str(tmp_path / "x")]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    cat = pd.read_parquet(out / "catalog.parquet")
    sp = cat[cat["split_sim"] == "test_speclike"]
    assert sorted(sp["raw_snid"].astype(int)) == [10, 13, 15] and (sp["speclike_accept"] == 1).all()
    assert (cat["split_sim"] == "train").sum() == 8                      # other products untouched
    m = json.loads((out / "manifest.json").read_text())["merge"]
    assert m["rows_by_genversion"]["DV1_SPECLIKE_IA-0001"] == {"written": 8, "ingested": 3, "dropped_not_accepted": 5}
    assert m["rows_by_genversion"]["DV1_TRAIN_IA-0001"]["dropped_not_accepted"] == 0
    assert m["n_filtered_speclike"] == 5
    # a product declared test_speclike without its CSV is an error in this mode
    (root / "DV1_SPECLIKE_IA-0001" / "DV1_SPECLIKE_IA-0001.SPECLIKE_ACCEPT.csv").unlink()
    r = subprocess.run(cmd[:-2] + ["--out", str(tmp_path / "p2"), "--sim-inputs", str(tmp_path / "x")],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "SPECLIKE_ACCEPT" in (r.stdout + r.stderr)
