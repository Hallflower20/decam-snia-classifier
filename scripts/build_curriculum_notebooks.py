#!/usr/bin/env python
"""Regenerate the two-tier curriculum notebooks from ``scripts/curriculum/nb0*.py``.

* ``notebooks/0X_*.ipynb``                    — student assignments (scaffolds, **unexecuted**)
* ``notebooks/solutions/0X_*_solution.ipynb`` — answer keys (reference solutions)

After regenerating, execute the answer keys in place::

    .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=1200 notebooks/solutions/*.ipynb

Usage: ``python scripts/build_curriculum_notebooks.py [--only 01 03]``
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from curriculum.builder import write_pair  # noqa: E402

MODULES = {"01": "curriculum.nb01", "02": "curriculum.nb02", "03": "curriculum.nb03", "04": "curriculum.nb04"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", default=list(MODULES), help="subset of notebook numbers")
    args = ap.parse_args()
    for key in args.only:
        mod = importlib.import_module(MODULES[key])
        s = REPO / "notebooks" / mod.STUDENT_NAME
        t = REPO / "notebooks" / "solutions" / mod.SOLUTION_NAME
        write_pair(mod.CELLS, s, t)
        n_ex = sum(c.role == "exercise" for c in mod.CELLS)
        print(f"[{key}] {len(mod.CELLS)} cells ({n_ex} exercise cells) -> {s.relative_to(REPO)} + {t.relative_to(REPO)}")


if __name__ == "__main__":
    main()
