"""Structure tests for the two-tier curriculum.

* ``notebooks/0X_*.ipynb``                    — student assignments: unexecuted scaffolds.
* ``notebooks/solutions/0X_*_solution.ipynb`` — executed answer keys, aligned 1-to-1 with the assignments.

Regenerate with ``scripts/build_curriculum_notebooks.py`` and re-execute the answer keys with
``jupyter nbconvert --to notebook --execute --inplace notebooks/solutions/*.ipynb``.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
import pytest

REPO = Path(__file__).resolve().parents[1]
NB_DIR = REPO / "notebooks"
SOL_DIR = NB_DIR / "solutions"

NOTEBOOKS = {
    "01": "01_des_sn5yr_data_exploration",
    "02": "02_supernnova_recreation",
    "03": "03_masked_transformer_pretraining",
    "04": "04_transformer_xgboost_and_benchmarks",
}
YOUR_CODE = "# === YOUR CODE HERE ==="
FORBIDDEN_IMPORT = re.compile(r"^\s*(from\s+decam_snia\.models|import\s+decam_snia\.models|from\s+decam_snia\s+import\s+models)",
                              re.MULTILINE)


def _student(num: str) -> nbformat.NotebookNode:
    return nbformat.read(str(NB_DIR / f"{NOTEBOOKS[num]}.ipynb"), as_version=4)


def _solution(num: str) -> nbformat.NotebookNode:
    return nbformat.read(str(SOL_DIR / f"{NOTEBOOKS[num]}_solution.ipynb"), as_version=4)


def _code(nb):
    return [c for c in nb.cells if c.cell_type == "code"]


def _tagged(nb, tag):
    return [c for c in nb.cells if c.cell_type == "code" and tag in c.get("metadata", {}).get("tags", [])]


def _exercise_ids(num: str) -> list[str]:
    return [f"{int(num)}.{k}" for k in range(1, 5)]


def _text_outputs(cell) -> str:
    out = []
    for o in cell.get("outputs", []):
        if o.get("output_type") == "stream":
            out.append(o.get("text", ""))
        elif "data" in o:
            out.append(o["data"].get("text/plain", ""))
    return "".join(out)


# --------------------------------------------------------------------------------------- student notebooks
@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_student_notebook_is_unexecuted(num):
    nb = _student(num)
    for c in _code(nb):
        assert c.execution_count is None, f"{num}: executed code cell found"
        assert c.outputs == [], f"{num}: code cell has outputs"


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_student_notebook_has_four_scaffolded_exercises(num):
    nb = _student(num)
    md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    for ex in _exercise_ids(num):
        assert f"Exercise {ex}" in md, f"missing heading for Exercise {ex}"
    exercises = _tagged(nb, "exercise")
    assert len(exercises) == 4
    for c in exercises:
        assert YOUR_CODE in c.source and "NotImplementedError" in c.source and "raise NotImplementedError" in c.source
    assert "<details>" in md and "Hint" in md, "collapsible hints expected"


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_student_notebook_has_assert_self_checks(num):
    checks = _tagged(_student(num), "check")
    assert len(checks) == 4
    for ex, c in zip(_exercise_ids(num), checks):
        assert "assert" in c.source and f"✓ Exercise {ex} passed!" in c.source


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_student_notebook_does_not_import_reference_models(num):
    for c in _code(_student(num)):
        assert not FORBIDDEN_IMPORT.search(c.source), f"{num}: imports decam_snia.models (bypasses the exercises)"


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_student_exercise_cells_contain_no_solution_code(num):
    """Scaffold bodies are comments + raise only (plus signature/constant boilerplate) — no solved logic."""
    stu, sol = _student(num), _solution(num)
    for cs, ct in zip(_tagged(stu, "exercise"), _tagged(sol, "exercise")):
        assert cs.source != ct.source
        assert YOUR_CODE not in ct.source and "NotImplementedError" not in ct.source


# --------------------------------------------------------------------------------------- answer keys
@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_solution_is_labelled_answer_key(num):
    first = _solution(num).cells[0]
    assert first.cell_type == "markdown" and "Answer Key / Reference Solution" in first.source


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_solution_aligned_one_to_one_with_student(num):
    stu, sol = _student(num), _solution(num)
    assert len(stu.cells) == len(sol.cells)
    for a, b in zip(stu.cells, sol.cells):
        assert a.cell_type == b.cell_type
        assert a.get("metadata", {}).get("tags") == b.get("metadata", {}).get("tags")
        if "check" in (a.get("metadata", {}).get("tags") or []):
            assert a.source == b.source, "self-check cells must be identical in both tiers"
        if a.cell_type == "markdown":
            ha = [l for l in a.source.splitlines() if l.startswith("## ")]
            hb = [l for l in b.source.splitlines() if l.startswith("## ")]
            if not any("Reflection" in h for h in ha):
                assert ha == hb, "section headings must match"


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_solution_fully_executed_without_errors(num):
    nb = _solution(num)
    code = _code(nb)
    assert code and all(c.execution_count is not None for c in code), "every code cell must be executed"
    for c in code:
        for o in c.outputs:
            assert o.get("output_type") != "error", f"{num}: error output {o.get('ename')}: {o.get('evalue')}"
            assert "Traceback" not in "".join(o.get("text", "")) if o.get("output_type") == "stream" else True


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_solution_has_inline_png_figures(num):
    nb = _solution(num)
    n_png = sum("image/png" in o.get("data", {}) for c in _code(nb) for o in c.outputs)
    assert n_png >= 3, f"{num}: only {n_png} embedded PNG figures"
    assert "%matplotlib inline" in _code(nb)[0].source


@pytest.mark.parametrize("num", list(NOTEBOOKS))
def test_solution_passes_all_self_checks(num):
    text = "".join(_text_outputs(c) for c in _code(_solution(num)))
    for ex in _exercise_ids(num):
        assert f"✓ Exercise {ex} passed!" in text, f"{num}: self-check {ex} did not pass"
