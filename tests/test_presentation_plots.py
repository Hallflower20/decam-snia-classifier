"""Presentation figure suite: files exist (valid PNG/PDF, > 10 KB) and every figure meets the style
contract (4 visible spines, non-empty x/y labels, opaque white framed legends)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_presentation_plots.py"
OUT = ROOT / "figures" / "presentation"
NAMES = [
    "01_lightcurves_and_2d_gp_fit",
    "02_recreation_roc_and_pr",
    "03_recreation_early_epoch_and_ssl_ood",
    "04_21ch_gp_colors_and_slopes",
    "05_round1_to_4_progression",
    "06_gp_neural_architectures_and_generalization",
    "07_new_models_oof_and_test_roc",
    "07b_new_models_loglog_roc",
    "08_new_models_high_purity_roc_and_pr",
    "09_benchmark_forest_and_delta_des",
    "10_new_models_calibration_and_field_depth",
    "11_new_models_vs_des_and_subtype_errors",
    "12_zenodo_sim_5fold_vs_real_des_spec",
    "13_zenodo_models_on_real_des_roc_linear_and_loglog",
    "14_zenodo_models_real_des_subtype_and_score_dist",
]
ZENODO_NAMES = NAMES[-3:]
ZENODO_DOCS = [ROOT / "docs" / "zenodo_3265189_summary.json", ROOT / "docs" / "zenodo_3265189_real_des_spec_preds.parquet"]
NEEDED = [ROOT / "data" / "processed" / "gp_grid_cache.npz", ROOT / "artifacts" / "benchmarks" / "summary_all.csv",
          ROOT / "artifacts" / "iterations" / "round_4.json"]


def _load():
    spec = importlib.util.spec_from_file_location("build_presentation_plots", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bpp():
    return _load()


@pytest.fixture(scope="module")
def figures(bpp):
    if not all(p.exists() for p in NEEDED):
        pytest.skip("presentation inputs (artifacts / processed caches) not available")
    figs = bpp.build_all(out_dir=None, close=False)
    yield figs
    for f in figs.values():
        plt.close(f)


@pytest.mark.parametrize("name", NAMES)
def test_files_exist_with_valid_headers(name):
    png, pdf = OUT / f"{name}.png", OUT / f"{name}.pdf"
    if not png.exists() and not all(p.exists() for p in NEEDED):
        pytest.skip("figures not built and inputs unavailable")
    assert png.exists() and pdf.exists(), f"missing {name}; run scripts/build_presentation_plots.py"
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert pdf.read_bytes()[:5] == b"%PDF-"
    assert png.stat().st_size > 10 * 1024 and pdf.stat().st_size > 10 * 1024


def test_pdf_fonts_embedded_truetype(bpp):
    assert matplotlib.rcParams["pdf.fonttype"] == 42 and matplotlib.rcParams["ps.fonttype"] == 42


def test_registry_matches_expected_names(bpp):
    assert list(bpp.FIGURES) == NAMES


def test_style_helpers_contract(bpp):
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="a")
    with pytest.raises(ValueError):
        bpp.style_presentation_ax(ax, "x", "")
    bpp.style_presentation_ax(ax, "x", "y", "t")
    leg = bpp.styled_legend(ax, frameon=False)  # frameless request must be overridden
    assert leg.get_frame_on() is True
    assert bpp.check_figure(fig) == []
    ax.spines["top"].set_visible(False)
    assert any("spine top" in p for p in bpp.check_figure(fig))
    plt.close(fig)


@pytest.mark.parametrize("name", NAMES)
def test_figure_style_contract(bpp, figures, name):
    fig = figures[name]
    assert len(fig.axes) == 2
    for ax in fig.axes:
        for side in ("top", "right", "bottom", "left"):
            assert ax.spines[side].get_visible(), f"{name}: {side} spine hidden"
        assert ax.get_xlabel().strip(), f"{name}: empty xlabel"
        assert ax.get_ylabel().strip(), f"{name}: empty ylabel"
        leg = ax.get_legend()
        if leg is not None:
            assert leg.get_frame_on() is True
            fc = matplotlib.colors.to_rgba(leg.get_frame().get_facecolor())
            assert fc[:3] == (1.0, 1.0, 1.0) and fc[3] >= 0.9, f"{name}: legend face {fc}"
    assert sum(ax.get_legend() is not None for ax in fig.axes) >= 1
    assert fig.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    assert bpp.check_figure(fig) == []


@pytest.mark.parametrize("name", ZENODO_NAMES)
def test_zenodo_figures_render_from_committed_docs(bpp, name):
    """12-14 need only the committed ``docs/zenodo_3265189_*`` files (no large caches)."""
    if not all(p.exists() for p in ZENODO_DOCS):
        pytest.skip("committed Zenodo 3265189 summary not generated yet")
    fig = bpp.FIGURES[name]()
    try:
        assert len(fig.axes) == 2 and bpp.check_figure(fig) == []
        assert sum(ax.get_legend() is not None for ax in fig.axes) >= 1
    finally:
        plt.close(fig)


def test_zenodo_roc_is_semilog_linear_tpr_vs_log_fpr(bpp):
    """Fig 13: smooth 1.98M-row OOF (left) and real DES N=508 (right) semi-log ROC; TPR linear, FPR log."""
    if not all(p.exists() for p in ZENODO_DOCS):
        pytest.skip("committed Zenodo 3265189 summary not generated yet")
    fig = bpp.fig_13()
    try:
        sim, real = fig.axes
        for ax in (sim, real):
            assert ax.get_xscale() == "log" and ax.get_yscale() == "linear"
            assert ax.get_ylabel() == "True Positive Rate" and "1 −" not in ax.get_ylabel()
        assert sim.get_xlim()[0] <= 1.0001e-4
        assert max(len(l.get_xdata()) for l in sim.get_lines()) == 500
        labels = [t.get_text() for t in real.get_legend().get_texts()]
        assert any(t.startswith("M1_sim") for t in labels) and any(t.startswith("DES PROB_SNN") for t in labels)
    finally:
        plt.close(fig)


def test_real_des_roc_07b_is_semilog_linear_tpr_vs_log_fpr(bpp):
    """Fig 07b: Train OOF and Locked Test semi-log ROC; TPR linear, FPR log."""
    if not all(p.exists() for p in NEEDED):
        pytest.skip("presentation inputs (artifacts / processed caches) not available")
    fig = bpp.fig_07b()
    try:
        for ax in fig.axes:
            assert ax.get_xscale() == "log" and ax.get_yscale() == "linear"
            assert ax.get_ylabel() == "True Positive Rate" and "1 −" not in ax.get_ylabel()
    finally:
        plt.close(fig)
