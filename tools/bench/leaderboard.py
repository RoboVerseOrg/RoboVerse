"""Generate the leaderboard page from the result files under ``results/``.

Every number on the page comes from a result file that validates against the schema; nothing is typed by
hand. Layout: ``results/<suite>/<submission>/**/*.json`` where ``<suite>`` is a registered suite and
``<submission>`` is a dated directory one pull request adds (``2026-12-03-acme-vla``). A file anywhere else
under ``results/`` (except ``results/robots/``, the robot kit's runs) fails the build instead of vanishing.

A submission is **reproducible** when every file passes ``metasim.bench.submission_problems`` for its suite:
run by ``bench suite run`` under the suite's protocol on the suite's backend, from a clean commit, with the
command, the instance-pool hash and the policy's weights or model recorded. Those rows form the methods x
tiers matrix. A submission that cannot pass carries a ``PROVISIONAL.md`` next to its files saying why; it is
rendered in its own section, never pooled with the reproducible rows and never ranked. Without the marker,
a file that fails the checks fails the build. A ``VERIFIED.json`` written by ``tools/bench/verify_submission.py``
(the weekly ``verify-submissions`` workflow; ``{"status": "reproduced" | "partial" | "failed" | "unverifiable",
"by": ..., "commit": ..., "date": ..., "delta": ...}``) is shown on the submission.

    python tools/bench/leaderboard.py            # writes docs/source/dataset_benchmark/benchmark/leaderboard.md
    python tools/bench/leaderboard.py --check    # exits 1 if the page is stale (CI)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packages" / "metasim"))
RESULTS = REPO / "results"
PAGE = REPO / "docs" / "source" / "dataset_benchmark" / "benchmark" / "leaderboard.md"
NON_SUITE_ROOTS = frozenset({"robots"})
"""Directories under ``results/`` that hold other kinds of runs (``results/README.md`` describes them)."""
SUBMISSION_NAME = re.compile(r"^\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9-]*$")
PROVISIONAL_MARKER = "PROVISIONAL.md"
VERIFIED_MARKER = "VERIFIED.json"


@dataclasses.dataclass
class Submission:
    """One dated directory under a suite."""

    suite: str
    name: str
    results: list
    files: list[Path]
    provisional: str | None
    """The text of ``PROVISIONAL.md`` when the submission declares itself not reproducible."""
    problems: dict[str, list[str]]
    """Per result file (relative path), why it is not reproducible; empty for every file of a reproducible submission."""
    verified: dict | None


def load_all() -> dict[str, list[Submission]]:
    """Every submission under ``results/``, validated; a misfiled, duplicated or unreproducible-without-marker file raises."""
    from metasim.bench import BenchmarkResult, get_suite, submission_problems, validate_result

    files_by_submission: dict[tuple[str, str], list[Path]] = defaultdict(list)
    digests: dict[str, Path] = {}
    for f in sorted(RESULTS.rglob("*.json")):
        rel = f.relative_to(RESULTS)
        if rel.parts[0] in NON_SUITE_ROOTS:
            continue
        if f.name == VERIFIED_MARKER:
            continue
        if len(rel.parts) < 3:
            raise ValueError(
                f"{rel}: result files live under results/<suite>/<date>-<name>/; a file at this depth is not a submission"
            )
        suite, submission = rel.parts[0], rel.parts[1]
        get_suite(suite)  # an unknown suite name is an error, not a new section
        if not SUBMISSION_NAME.match(submission):
            raise ValueError(
                f"{rel}: submission directory {submission!r} is not <YYYY-MM-DD>-<name> (lower-case, digits, -)"
            )
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if digest in digests:
            raise ValueError(f"{rel} is byte-identical to {digests[digest].relative_to(RESULTS)}; a run counts once")
        digests[digest] = f
        files_by_submission[(suite, submission)].append(f)

    by_suite: dict[str, list[Submission]] = defaultdict(list)
    for (suite_name, name), files in sorted(files_by_submission.items()):
        suite = get_suite(suite_name)
        folder = RESULTS / suite_name / name
        marker = folder / PROVISIONAL_MARKER
        provisional = marker.read_text().strip() if marker.exists() else None
        if provisional is not None and not provisional:
            raise ValueError(f"{marker.relative_to(RESULTS)} must say why the submission is provisional")
        verified_path = folder / VERIFIED_MARKER
        verified = json.loads(verified_path.read_text()) if verified_path.exists() else None
        results, problems = [], {}
        for f in files:
            data = json.loads(f.read_text())
            validate_result(data, require_provenance=True)  # a bad file fails the build, not the reader
            result = BenchmarkResult.from_dict(data)
            found = submission_problems(result, suite)
            commit = result.provenance.get("git_commit") if isinstance(result.provenance, dict) else None
            if commit and not commit_known(str(commit)):
                found = [
                    *found,
                    f"commit {str(commit)[:12]} is not on this branch's history (a since-squashed branch?); a row must be re-runnable at a commit anyone can check out",
                ]
            if found:
                if provisional is None:
                    raise ValueError(
                        f"{f.relative_to(RESULTS)} is not reproducible from the file: "
                        + "; ".join(found)
                        + ". Fix the run, or add "
                        f"{PROVISIONAL_MARKER} to the submission saying why it is listed as provisional."
                    )
                problems[str(f.relative_to(folder))] = found
            results.append(result)
        by_suite[suite_name].append(Submission(suite_name, name, results, files, provisional, problems, verified))
    return by_suite


def commit_known(sha: str, *, repo: Path = REPO) -> bool:
    """Whether ``sha`` is on the history of the current branch (``git merge-base --is-ancestor``).

    A submission is re-runnable only at a commit anyone can check out: one on main's history, not one that lived
    on a since-squashed branch (such a commit may linger as a loose object in one clone and be absent from the
    next, so object existence alone would give different answers on different machines). True when the question
    cannot be answered: no git, an exported tree, or a shallow clone (the tests job fetches the full history, so
    the check is real there).
    """
    try:
        shallow = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--is-shallow-repository"],
            capture_output=True,
            text=True,
            check=False,
        )
        if shallow.returncode == 128 and "not a git repository" in (shallow.stderr or "").lower():
            return True  # an exported tree: nothing to check against
        if shallow.stdout.strip() == "true":
            return True  # no history to judge by
        done = subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", sha, "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return True
    return done.returncode == 0


def _tier(result) -> str:
    access = result.protocol.get("access") if isinstance(result.protocol, dict) else None
    if isinstance(access, dict):
        return str(access.get("name") or "custom")
    return str(access or "privileged")


def _usage(result) -> str:
    """The counted resources of an agent / VLA run (calls, tokens, tool calls), without the timings."""
    usage = result.policy.get("usage") if isinstance(result.policy, dict) else None
    if not isinstance(usage, dict) or not usage:
        return "-"
    parts = [f"{k} {v}" for k, v in usage.items() if isinstance(v, (int, float)) and not k.endswith("_time_s")]
    return ", ".join(parts) or "-"


def provenance_table(results) -> str:
    """One row per result file: what a reader needs to re-run it or to judge whether it is comparable.

    Tier, episode count and seed come from the protocol; the commit (with ``*`` when the working tree was dirty)
    from the provenance; the episode cap and its source (``demos`` = a multiple of the demo lengths, ``task`` =
    the task's own time-out, ``protocol`` = a flag) and the command from the notes the run wrote; the checkpoint
    hash and the usage counters from the policy record; seconds per episode is the run's wall clock over its
    episodes (simulation and policy time together, on whatever machine ran it), the number a team budgets an
    evaluation with. A dash is a field the run did not record.
    """
    from metasim.bench import escape_cell

    lines = [
        "| task | policy | tier | episodes | seed | commit | cap (source) | s / episode | checkpoint | usage | command |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: (r.task, str(r.policy.get("name")), _tier(r))):
        notes = r.notes if isinstance(r.notes, dict) else {}
        cap = notes.get("episode_cap")
        cap_label = escape_cell(f"{cap} ({notes.get('episode_cap_source', '?')})") if cap else "-"
        sha = r.policy.get("checkpoint_sha256") if isinstance(r.policy, dict) else None
        command = notes.get("command")
        prov = r.provenance if isinstance(r.provenance, dict) else {}
        commit = str(prov.get("git_commit") or "")[:10]
        commit_label = (f"`{commit}`" + ("\\*" if prov.get("git_dirty") else "")) if commit else "-"
        per_episode = (
            f"{r.wall_time_s / len(r.episodes):.1f}" if r.wall_time_s is not None and r.episodes else "-"
        )  # wall clock of the whole run over its episodes: what a team budgets with (policy time included)
        lines.append(
            f"| {escape_cell(r.task)} | {escape_cell(r.policy.get('name'))} | {escape_cell(_tier(r))} | {len(r.episodes)} | "
            f"{escape_cell(r.protocol.get('seed', '-'))} | {commit_label} | {cap_label} | {per_episode} | "
            f"{('`' + escape_cell(str(sha)[:10]) + '`') if sha else '-'} | {escape_cell(_usage(r))} | "
            f"{('`' + escape_cell(command) + '`') if command else '-'} |"
        )
    return "\n".join(lines)


def _submission_block(sub: Submission) -> list[str]:
    from metasim.bench import escape_cell, summarize

    rs = sub.results
    sims = sorted({r.simulator for r in rs})
    policies = sorted({str(r.policy.get("name")) for r in rs})
    episodes = sum(len(r.episodes) for r in rs)
    provs = [r.provenance for r in rs if isinstance(r.provenance, dict)]
    commits = sorted({str(p.get("git_commit") or "?")[:10] for p in provs})
    dirty = any(p.get("git_dirty") for p in provs)
    versions = sorted({str(p.get("metasim_version", p.get("version", "?"))) for p in provs})
    backends: dict[str, set[str]] = defaultdict(set)
    for p in provs:
        for k, v in (p.get("backend_versions") or p.get("versions") or {}).items():
            backends[str(k)].add(str(v))
    backend_label = ", ".join(f"{k} {'/'.join(sorted(v))}" for k, v in sorted(backends.items())[:4])
    out = [
        f"### {escape_cell(sub.name)}",
        "",
        f"- simulators: {escape_cell(', '.join(sims))}; policies: {escape_cell(', '.join(policies))}; "
        f"{episodes} episodes in {len(rs)} files",
        f"- MetaSim {escape_cell(', '.join(versions))}; commit(s) {', '.join(f'`{c}`' for c in commits)}"
        + (" (dirty working tree)" if dirty else "")
        + (f"; {escape_cell(backend_label)}" if backend_label else ""),
    ]
    if sub.verified:
        v = sub.verified
        out.append(
            f"- verification: **{escape_cell(v.get('status', '?'))}** by {escape_cell(v.get('by', '?'))} on "
            f"{escape_cell(v.get('date', '?'))} at `{escape_cell(str(v.get('commit', '?'))[:10])}`"
            + (f", delta {escape_cell(v.get('delta'))}" if v.get("delta") is not None else "")
        )
    else:
        out.append("- verification: not yet re-run (`tools/bench/verify_submission.py`)")
    if sub.provisional is not None:
        out += ["", f"**Provisional.** {escape_cell(sub.provisional)}"]
        if sub.problems:
            out += ["", "Why these files are not reproducible from their contents:", ""]
            for rel, found in sorted(sub.problems.items()):
                out.append(f"- `{escape_cell(rel)}`: " + "; ".join(escape_cell(p) for p in found))
    out += ["", summarize(rs), "", "Provenance, one row per result file:", "", provenance_table(rs), ""]
    return out


def render(by_suite: dict[str, list[Submission]]) -> str:
    from metasim.bench import get_suite, matrix

    out = [
        "# Leaderboard",
        "",
        "Generated by `tools/bench/leaderboard.py` from the result files under `results/`; do not edit by hand.",
        "A row enters by pull request: add the result files of one `bench suite run` under `results/<suite>/<date>-<name>/`.",
        "Every file validates against the result schema and must be reproducible from its contents: the suite's",
        "protocol on the suite's backend, a clean commit, the command, the instance-pool hash and the policy's weights",
        "or model are all recorded (`python -m metasim bench validate --suite <suite> <dir>` runs the same checks).",
        "Methods are comparable within a tier column only; `*` marks a method scored on fewer tasks than the suite.",
        "Submissions that cannot pass those checks are listed as provisional, apart, and are never pooled or ranked.",
        "",
    ]
    for suite_name, submissions in sorted(by_suite.items()):
        suite = get_suite(suite_name)
        tasks = [e.task for _, e in suite.entries()]
        reproducible = [s for s in submissions if s.provisional is None]
        provisional = [s for s in submissions if s.provisional is not None]
        results = [r for s in reproducible for r in s.results]
        out += [
            f"## {suite_name}",
            "",
            f"{len(reproducible)} reproducible submission(s), {len(provisional)} provisional; "
            f"{sum(len(s.results) for s in submissions)} result files. Tasks: {', '.join(tasks)}.",
            "",
            "### Methods x tiers",
            "",
            matrix(results, tasks=tasks) if results else "No reproducible submission yet.",
            "",
        ]
        for sub in sorted(reproducible, key=lambda s: s.name):
            out += _submission_block(sub)
        if provisional:
            out += [
                "### Provisional submissions",
                "",
                "Listed for the record, not comparable with the rows above and not ranked: each says why.",
                "",
                matrix([r for s in provisional for r in s.results], tasks=tasks),
                "",
            ]
            for sub in sorted(provisional, key=lambda s: s.name):
                out += _submission_block(sub)
    return "\n".join(out).rstrip() + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail when the committed page differs from the generated one")
    args = ap.parse_args(argv)
    page = render(load_all())
    if args.check:
        current = PAGE.read_text() if PAGE.exists() else ""
        if current != page:
            sys.stderr.write("leaderboard.md is stale: run python tools/bench/leaderboard.py\n")
            return 1
        return 0
    PAGE.write_text(page)
    sys.stderr.write(f"{PAGE}: {len(page.splitlines())} lines\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
