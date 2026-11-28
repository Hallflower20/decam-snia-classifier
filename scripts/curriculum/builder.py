"""Tiny two-tier notebook builder: one spec -> (student assignment, answer key) notebooks.

Every notebook spec is a list of :class:`Cell` objects. A cell is either *shared* (identical in both
tiers: setup boilerplate, markdown guidance, hints, autograder ``assert`` cells, plotting helpers) or
an *exercise* cell whose ``student`` text is the ``# TODO`` / ``NotImplementedError`` scaffold and whose
``solution`` text is the reference implementation. Because both tiers are rendered from the same list,
headings, exercise numbers, signatures and self-check cells are aligned 1-to-1 by construction.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

YOUR_CODE = "# === YOUR CODE HERE ==="


@dataclass
class Cell:
    kind: str                     # "md" | "code"
    student: str
    solution: str
    role: str = "shared"          # shared | exercise | check | header


def _d(s: str) -> str:
    return textwrap.dedent(s).strip("\n")


def md(text: str, solution: str | None = None) -> Cell:
    return Cell("md", _d(text), _d(solution) if solution is not None else _d(text))


def header(student: str, solution: str) -> Cell:
    return Cell("md", _d(student), _d(solution), role="header")


def code(text: str) -> Cell:
    return Cell("code", _d(text), _d(text))


def check(text: str) -> Cell:
    return Cell("code", _d(text), _d(text), role="check")


def exercise(student: str, solution: str) -> Cell:
    s = _d(student)
    assert YOUR_CODE in s and "NotImplementedError" in s, "student scaffold must contain the TODO markers"
    return Cell("code", s, _d(solution), role="exercise")


def hint(title: str, body: str) -> Cell:
    body = _d(body)
    text = (f"<details><summary><b>Hint: {title}</b></summary>\n\n{body}\n\n"
            "*Still stuck after a genuine attempt? Compare with the answer key in "
            "`notebooks/solutions/` — but only after you have tried it yourself.*\n\n</details>")
    return Cell("md", text, text)


SETUP = r'''
%matplotlib inline
# ---- Notebook setup (boilerplate: paths, imports, device, plotting style) --------------------------
import sys, json, math, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path.cwd().resolve()
while not (REPO / "pyproject.toml").exists() and REPO != REPO.parent:   # works from notebooks/ and notebooks/solutions/
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "src"))
warnings.filterwarnings("ignore")

from decam_snia.config import Paths, get_device, seed_everything     # paths + device + seeding helpers
from decam_snia.data.store import LightCurve, LightCurveStore         # read-only light-curve cache access
from decam_snia import plotting as PL                                 # plotting style + band colours

seed_everything(42)
P = Paths(REPO)
DEVICE = get_device()            # cuda:0 if available, else cpu (automatic fallback)
PL.set_style()
pd.set_option("display.width", 160, "display.max_columns", 30, "display.precision", 3)
print(f"repo: {REPO}\ndevice: {DEVICE} | torch {torch.__version__}")
assert P.catalog.exists(), "Run scripts/download_des_data.py + scripts/build_dataset.py first (see README)."
'''


def setup_cell(extra: str = "") -> Cell:
    return code(_d(SETUP) + ("\n" + _d(extra) if extra else ""))


def render(cells: list[Cell], tier: str) -> nbformat.NotebookNode:
    assert tier in ("student", "solution")
    nb = new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    for c in cells:
        src = c.student if tier == "student" else c.solution
        if c.kind == "md":
            nb.cells.append(new_markdown_cell(src))
        else:
            cell = new_code_cell(src)
            cell.metadata = {"tags": [c.role]} if c.role != "shared" else {}
            nb.cells.append(cell)
    for i, cell in enumerate(nb.cells):   # deterministic ids -> clean diffs
        cell["id"] = f"{tier[:3]}-{i:03d}"
    return nb


def write_pair(cells: list[Cell], student_path: Path, solution_path: Path) -> None:
    student_path.parent.mkdir(parents=True, exist_ok=True)
    solution_path.parent.mkdir(parents=True, exist_ok=True)
    for tier, path in (("student", student_path), ("solution", solution_path)):
        nb = render(cells, tier)
        nbformat.validate(nb)
        nbformat.write(nb, str(path))
