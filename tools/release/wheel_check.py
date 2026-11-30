#!/usr/bin/env python
"""Assert that the built wheels carry what the benchmark needs; exit 1 naming what is missing or stray.

A wheel is what `pip install roboverse-py` gives a user, and `bench suite run` scores on files that live in the
package: the suite instance sets (gzip JSON), their sidecars, and the suite manifests. Package data is declared by
glob in pyproject.toml, so a new kind of file silently falls out of the wheel; the first build after the instance
sets landed shipped their sidecars and not the sets. This runs after `python -m build` in CI and on the tag path::

    python tools/release/wheel_check.py dist/*.whl

Required per distribution (patterns are fnmatch on the archive paths), and what must not be there (tests, results,
docs, caches, secrets).
"""

from __future__ import annotations

import fnmatch
import sys
import zipfile
from pathlib import Path

REQUIRED = {
    "roboverse_py": [
        "roboverse_pack/suites/__init__.py",
        "roboverse_pack/suites/manifests/*.json",
        "roboverse_pack/suites/instances/*/*/*_v2.json.gz",
        "roboverse_pack/suites/instances/*/*/*_v2.json.gz.json",
        "roboverse_pack/tasks/*/*.py",  # namespace packages: no __init__.py at the pack level
        "roboverse_pack/robots/*.py",
        "roboverse_py-*.dist-info/licenses/NOTICE",
        "roboverse_py-*.dist-info/licenses/THIRD_PARTY_NOTICES.md",
    ],
    "roboverse_metasim": [
        "metasim/__main__.py",
        "metasim/bench/__init__.py",
        "metasim/data/quick_start/*",
        "roboverse_metasim-*.dist-info/licenses/NOTICE",
    ],
}
FORBIDDEN = [
    "tests/*",
    "results/*",
    "docs/*",
    "*/__pycache__/*",
    "*.pyc",
    "*.secrets*",
    "*.env",
    "bench_results/*",
    "wt/*",
]


def check(wheel: Path) -> list[str]:
    """Problems with one wheel; empty when it is complete and clean."""
    names = zipfile.ZipFile(wheel).namelist()
    dist = wheel.name.split("-")[0]
    required = REQUIRED.get(dist)
    if required is None:
        return [f"{wheel.name}: unknown distribution {dist!r}; add its required contents to {Path(__file__).name}"]
    problems = []
    for pattern in required:
        if not any(fnmatch.fnmatch(n, pattern) for n in names):
            problems.append(f"{wheel.name}: nothing matches {pattern!r}; check [tool.setuptools.package-data]")
    for pattern in FORBIDDEN:
        stray = [n for n in names if fnmatch.fnmatch(n, pattern)]
        if stray:
            problems.append(
                f"{wheel.name}: {len(stray)} file(s) match {pattern!r}, e.g. {stray[0]}; they do not belong in a wheel"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not paths:
        print("usage: wheel_check.py dist/*.whl", file=sys.stderr)
        return 2
    problems = [p for path in paths for p in check(path)]
    for problem in problems:
        print(f"::error::{problem}")
    if not problems:
        print(f"{len(paths)} wheel(s) carry what the benchmark needs: " + ", ".join(p.name for p in paths))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
