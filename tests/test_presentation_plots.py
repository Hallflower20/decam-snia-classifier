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
    "02b_recreation_loglog_roc",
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
]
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
