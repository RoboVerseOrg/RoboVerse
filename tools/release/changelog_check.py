#!/usr/bin/env python
"""The CHANGELOG guard of a release: both packages' CHANGELOGs name the version being released.

Run by release.yml on a tag (``--require-empty-unreleased``: nothing may be left under ``## [Unreleased]``,
or the Release would ship changes its notes do not mention) and by the release dry run on every pull
request (the section for the pyproject version must exist, so main never sits in an untaggable state).
``--notes PATH`` writes the two sections as the GitHub Release body::

    python tools/release/changelog_check.py --version 1.0.0 --require-empty-unreleased
    python tools/release/changelog_check.py --version 1.0.0 --notes release_notes.md
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHANGELOGS = (
    ("roboverse-py", REPO / "CHANGELOG.md"),
    ("roboverse-metasim", REPO / "packages" / "metasim" / "CHANGELOG.md"),
)


def section(text: str, version: str) -> str | None:
    """The body of ``## [version] - YYYY-MM-DD`` (without the heading), or None when absent."""
    match = re.search(
        rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}[^\n]*\n(.*?)(?=^## \[|\Z)", text, re.S | re.M
    )
    return match.group(1).strip() if match else None


def unreleased_entries(text: str) -> list[str]:
    """The ``- `` lines under ``## [Unreleased]``."""
    match = re.search(r"^## \[Unreleased\]\n(.*?)(?=^## \[|\Z)", text, re.S | re.M)
    if not match:
        return []
    return [line for line in match.group(1).splitlines() if line.startswith("- ")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", required=True, help="the version being released (no leading v)")
    ap.add_argument(
        "--require-empty-unreleased", action="store_true", help="fail when [Unreleased] still lists entries"
    )
    ap.add_argument("--notes", metavar="PATH", help="write the two sections as release notes to PATH")
    args = ap.parse_args(argv)
    problems, parts = [], []
    for name, path in CHANGELOGS:
        text = path.read_text(encoding="utf-8")
        body = section(text, args.version)
        if body is None:
            problems.append(f"{path.relative_to(REPO)}: no '## [{args.version}] - YYYY-MM-DD' section")
        else:
            parts.append(f"## {name} {args.version}\n\n{body}")
        if args.require_empty_unreleased:
            left = unreleased_entries(text)
            if left:
                problems.append(
                    f"{path.relative_to(REPO)}: [Unreleased] still lists {len(left)} entr{'y' if len(left) == 1 else 'ies'}; "
                    f"move them under [{args.version}] (first: {left[0][:80]!r})"
                )
    if problems:
        for problem in problems:
            print(f"::error::{problem}", file=sys.stderr)
        return 1
    if args.notes:
        Path(args.notes).write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        print(f"wrote {args.notes}")
    else:
        print(f"CHANGELOGs name {args.version}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
