"""Benchmark suites: named sets of tasks in splits, scored per task and macro-averaged per split.

A single success rate pooled over every episode of a multi-task benchmark is dominated by whichever
tasks contribute the most episodes, and silently skips tasks that crashed. A suite fixes the task
list up front and reports, per split, the **task-macro** success rate (the mean of the per-task
rates), the pooled rate next to it, and the tasks that have no result — a suite score with missing
tasks is reported as incomplete rather than as a number over the tasks that happened to run.

Splits carry the generalisation axis: e.g. ``"core"`` tasks a policy may train on, ``"heldout"`` tasks
(new objects, compositions, embodiments) it is only evaluated on. A suite is content: RoboVerse
registers its suites from ``<root>.suites`` packages (``metasim.toml`` roots, the ``metasim.suites``
entry point group or ``METASIM_SUITE_PACKAGES``), the same discovery the task registry uses.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from loguru import logger as log

from .access import ACCESS_PROFILES, AccessProfile
from .protocol import EvalProtocol
from .result import BenchmarkResult, wilson_interval


@dataclass(frozen=True)
class SuiteTask:
    """One task of a suite.

    Attributes:
        task: Registry name.
        robots: Robot config names to evaluate with; empty = the task's own.
        protocol: Field overrides on the suite protocol for this task (``{"episodes": 50}``).
        dimensions: Capability tags the task tests (``"precision"``, ``"long_horizon"``, ``"articulation"``, …);
            the report aggregates task-macro success per tag so a policy's profile is visible, not one number.
        demos: The instance set the suite scores this task on, as a path relative to the repository root
            (``roboverse_pack/suites/instances/<suite>/<task>/<robot>_v2.json.gz``), instead of the task's own demo
            file. A benchmark's instances are part of the benchmark: shipping them with the code, hashed in the
            suite manifest, makes a number independent of what a path on the Hub holds today. ``None`` = the task's
            own demos.
    """

    task: str
    robots: tuple[str, ...] = ()
    protocol: Mapping[str, Any] = field(default_factory=dict)
    dimensions: tuple[str, ...] = ()
    demos: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "robots", tuple(self.robots))
        object.__setattr__(self, "protocol", dict(self.protocol))
        object.__setattr__(self, "dimensions", tuple(str(d) for d in self.dimensions))


@dataclass(frozen=True)
class BenchmarkSuite:
    """A fixed task list, in splits, under one protocol.

    Attributes:
        name: Suite id (``bench suite run --suite <name>``).
        splits: ``split -> tasks`` (registry names or :class:`SuiteTask`), in report order.
        protocol: The protocol every task is scored under, before per-task overrides.
        simulator: Backend the suite is defined on; ``None`` = the caller picks.
        description: One paragraph for the docs and the report header.
    """

    name: str
    splits: Mapping[str, tuple[SuiteTask | str, ...]]
    protocol: EvalProtocol = field(default_factory=EvalProtocol)
    simulator: str | None = None
    description: str = ""
    manifest: Mapping[str, Any] | None = None
    """The suite's asset manifest (``tools/assets/freeze_suite_manifest.py``): ``{"hub_revision": ..., "assets":
    {<roboverse_data path>: {"sha256", "bytes"}}}``. When set, ``bench suite run`` pins Hub downloads to the
    revision and a submission's hashed assets and demo files must match (:func:`manifest_problems`)."""

    def __post_init__(self) -> None:
        if not self.splits:
            raise ValueError(f"suite {self.name!r} has no splits")
        normalized: dict[str, tuple[SuiteTask, ...]] = {}
        seen: dict[tuple, str] = {}
        for split, tasks in self.splits.items():
            entries = tuple(t if isinstance(t, SuiteTask) else SuiteTask(task=str(t)) for t in tasks)
            if not entries:
                raise ValueError(f"suite {self.name!r}: split {split!r} lists no tasks")
            for entry in entries:
                key = (entry.task, entry.robots)
                # an entry without robots matches every robot, so it collides with a pinned one of the same task
                clashes = [k for k in seen if k[0] == entry.task and (k == key or not k[1] or not entry.robots)]
                if clashes:
                    raise ValueError(
                        f"suite {self.name!r}: {entry.task} {list(entry.robots) or ''} is in both "
                        f"{seen[clashes[0]]!r} and {split!r}; a task belongs to one split"
                    )
                seen[key] = split
                bad = set(entry.protocol) - set(EvalProtocol.__dataclass_fields__)
                if bad:
                    raise ValueError(
                        f"suite {self.name!r}: {entry.task} overrides unknown protocol fields {sorted(bad)}"
                    )
            normalized[str(split)] = entries
        object.__setattr__(self, "splits", normalized)
        for split, entries in normalized.items():
            for entry in entries:
                try:
                    self.protocol_for(entry)
                except ValueError as err:
                    raise ValueError(f"suite {self.name!r}: {split}/{entry.task} protocol: {err}") from err

    def entries(self, split: str | None = None) -> list[tuple[str, SuiteTask]]:
        """``(split, task)`` pairs in suite order, optionally of one split."""
        if split is not None and split not in self.splits:
            raise ValueError(f"suite {self.name!r} has no split {split!r}; it has {list(self.splits)}")
        return [(s, t) for s, tasks in self.splits.items() if split in (None, s) for t in tasks]

    def protocol_for(self, entry: SuiteTask) -> EvalProtocol:
        """The suite protocol with ``entry``'s overrides, named after the suite.

        An override that names ``instances`` without ``episodes`` takes its episode count from them (the
        suite's count would contradict it).
        """
        base = replace(self.protocol, name=self.name) if self.protocol.name == "default" else self.protocol
        if not entry.protocol:
            return base
        overrides = dict(entry.protocol)
        if overrides.get("instances") is not None and "episodes" not in overrides:
            overrides["episodes"] = None
        return replace(base, **overrides)


_SUITES: dict[str, BenchmarkSuite] = {}
_DISCOVERED = False


def register_suite(suite: BenchmarkSuite) -> BenchmarkSuite:
    """Make ``suite`` available by name; registering another suite under a taken name is an error."""
    existing = _SUITES.get(suite.name)
    if existing is not None and existing != suite:
        raise ValueError(f"a different suite is already registered as {suite.name!r}")
    _SUITES[suite.name] = suite
    return suite


def _discover() -> None:
    """Import every ``suites`` content package once (they register on import)."""
    global _DISCOVERED
    if _DISCOVERED:
        return
    from metasim.utils.package_discovery import get_package_candidates

    for package in get_package_candidates("suites"):
        try:
            importlib.import_module(package)
        except ModuleNotFoundError as err:
            if err.name and (package == err.name or package.startswith(err.name + ".")):
                continue  # this root ships no suites
            raise
    _DISCOVERED = True  # only once every package imported: a failed import is retried on the next call


def list_suites() -> list[str]:
    """Names of every registered suite (content packages are imported on first call)."""
    _discover()
    return sorted(_SUITES)


def get_suite(name: str) -> BenchmarkSuite:
    """The suite registered as ``name``."""
    _discover()
    try:
        return _SUITES[name]
    except KeyError:
        raise ValueError(f"no suite named {name!r}; registered: {sorted(_SUITES)}") from None


SCORING_FIELDS = (
    "revision",
    "success_rule",
    "hold_steps",
    "max_episode_steps",
    "demo_budget_factor",
    "demo_budget_quantile",
    "prompt_split",
    "instances",
    "access",
)
"""Protocol fields a result must share with the suite to count for it (``episodes`` / ``seed`` / ``name`` may differ)."""


def _protocol_mismatch(result: BenchmarkResult, expected: EvalProtocol) -> list[str]:
    """The scoring fields on which ``result`` was not run under ``expected``."""
    want = expected.to_dict()
    try:
        got = EvalProtocol.from_dict(dict(result.protocol)).to_dict()
    except (TypeError, ValueError) as err:
        return [f"unreadable protocol ({err})"]
    bad = []
    for name in SCORING_FIELDS:
        if name == "demo_budget_quantile" and want.get("demo_budget_factor") is None:
            continue
        w, g = want.get(name), got.get(name)
        if name == "instances":
            w, g = (list(w) if w is not None else None), (list(g) if g is not None else None)
        if w != g:
            bad.append(f"{name}={g!r} (suite: {w!r})")
    return bad


def manifest_problems(result: BenchmarkResult, suite: BenchmarkSuite) -> list[str]:
    """Where ``result``'s hashed assets and demo file differ from ``suite.manifest``; empty when they agree or no manifest.

    Every asset the provenance hashed and the demo file the instances came from must be in the manifest with the
    same sha256: a result scored on other bytes is another experiment, however the file was named.
    """
    manifest = suite.manifest
    if not manifest:
        return []
    expected = manifest.get("assets") or {}
    problems: list[str] = []
    provenance = result.provenance if isinstance(result.provenance, dict) else {}
    hashed: list[tuple[str, str | None]] = []
    for label, fields in (provenance.get("assets") or {}).items():
        if not isinstance(fields, dict):
            continue
        for _, meta in fields.items():
            if isinstance(meta, dict) and meta.get("path"):
                hashed.append((str(meta["path"]), meta.get("sha256")))
    notes = result.notes if isinstance(result.notes, dict) else {}
    demo = notes.get("demo_file")
    if isinstance(demo, dict) and demo.get("path"):
        hashed.append((str(demo["path"]), demo.get("sha256")))
    elif expected:
        problems.append("the demo file the instances came from was not recorded (notes.demo_file)")
    if not hashed and expected:
        problems.append("no asset was hashed into the provenance; the suite manifest cannot be checked")
    for path, sha in hashed:
        want = expected.get(path)
        if want is None:
            problems.append(f"{path} is not in the suite's asset manifest")
        elif want.get("sha256") != sha:
            problems.append(
                f"{path}: sha256 {str(sha)[:12]} differs from the manifest's {str(want.get('sha256'))[:12]}"
            )
    revision = manifest.get("hub_revision")
    hub = provenance.get("hub") if isinstance(provenance.get("hub"), dict) else None
    if revision and hub and hub.get("revision") not in (revision, None):
        problems.append(f"assets were fetched from Hub revision {hub.get('revision')!r}, the suite pins {revision!r}")
    return problems


def instance_set_hash(demos: str) -> str | None:
    """The ``instance_pool_hash`` recorded in the sidecar of a suite's instance set, or None when it has none.

    ``tools/bench/freeze_instances.py`` writes ``<set>.json`` next to the set with the fingerprint ``evaluate`` computes
    on it, so a result's ``notes.instance_pool_hash`` can be checked without loading the set into a simulator. The
    path is repository-relative, so the check needs the repository root as the working directory (as every asset
    path does).
    """
    import json
    from pathlib import Path

    sidecar = Path(f"{demos}.json")
    if not sidecar.is_file():
        return None
    try:
        value = json.loads(sidecar.read_text()).get("instance_pool_hash")
    except (OSError, ValueError):
        return None
    return str(value) if value else None


LEARNED_FAMILIES = ("il", "rl", "vla")
"""Policy families whose number depends on weights: a submission must say where those weights are."""


def submission_problems(result: BenchmarkResult, suite: BenchmarkSuite) -> list[str]:
    """Why ``result`` cannot enter ``suite``'s leaderboard as a reproducible row; empty when it can.

    A row is reproducible when a third party can re-run it from the file alone: the task is in the suite and was
    run by ``bench suite run`` under the suite's protocol (any access tier), on the suite's backend, from a clean
    commit, with the command recorded, on the shipped instance pool (a ``--demos`` override carries the file's
    hash), and with the policy's weights or model named. The same checks back ``bench validate --suite``.
    """
    problems: list[str] = []
    robots = tuple(result.robots)
    entries = [(s, e) for s, e in suite.entries() if e.task == result.task and (not e.robots or e.robots == robots)]
    if not entries:
        problems.append(f"task {result.task!r} with robots {list(robots)} is not in suite {suite.name!r}")
    else:
        split, entry = entries[0]
        tag = result.notes.get("suite") if isinstance(result.notes, dict) else None
        if not (isinstance(tag, dict) and tag.get("name") == suite.name and tag.get("split") == split):
            problems.append(
                f"not written by `bench suite run --suite {suite.name}` (notes.suite is {tag!r}, expected "
                f"{{'name': {suite.name!r}, 'split': {split!r}}})"
            )
        access = result.protocol.get("access") if isinstance(result.protocol, dict) else None
        try:
            tier = AccessProfile.from_dict(access) if isinstance(access, dict) else AccessProfile()
        except (TypeError, ValueError) as err:
            tier = AccessProfile()
            problems.append(f"unreadable access profile ({err})")
        mismatch = _protocol_mismatch(result, replace(suite.protocol_for(entry), access=tier))
        if mismatch:
            problems.append("protocol differs from the suite's: " + "; ".join(mismatch))
    if suite.simulator and result.simulator != suite.simulator:
        problems.append(f"run on {result.simulator!r}; the suite is defined on {suite.simulator!r}")
    provenance = result.provenance if isinstance(result.provenance, dict) else {}
    if not provenance.get("git_commit"):
        problems.append("no git commit recorded (provenance.git_commit)")
    if provenance.get("git_dirty") is not False:
        problems.append("produced from a dirty or unknown working tree (provenance.git_dirty must be false)")
    notes = result.notes if isinstance(result.notes, dict) else {}
    if not notes.get("command"):
        problems.append("the command that produced it was not recorded (notes.command)")
    if not notes.get("instance_pool_hash"):
        problems.append("the instance pool was not fingerprinted (notes.instance_pool_hash)")
    entry = next(
        (e for _, e in suite.entries() if e.task == result.task and (not e.robots or tuple(e.robots) == tuple(robots))),
        None,
    )
    scored_on = notes.get("demos", {}).get("path") if isinstance(notes.get("demos"), dict) else None
    own = "the task's own demos"
    if entry is not None and entry.demos and scored_on != entry.demos:
        problems.append(
            f"scored on {scored_on or own}; the suite scores {result.task!r} on its instance set {entry.demos}"
        )
    elif entry is not None and not entry.demos and scored_on:
        problems.append(f"scored on a --demos override ({scored_on}) the suite does not define for {result.task!r}")
    expected_hash = instance_set_hash(entry.demos) if entry is not None and entry.demos else None
    if expected_hash and notes.get("instance_pool_hash") and notes["instance_pool_hash"] != expected_hash:
        problems.append(
            f"notes.instance_pool_hash {str(notes['instance_pool_hash'])[:12]} is not the hash of the suite's instance "
            f"set ({expected_hash[:12]}, from {entry.demos}.json): the episodes did not run on the set"
        )
    if result.num_envs != 1:
        problems.append(
            f"run with num_envs={result.num_envs}; a suite's official protocol is num_envs=1 (a handler seeds a batch "
            "at once, so another batch size is another draw of randomness)"
        )
    access = result.protocol.get("access") if isinstance(result.protocol, dict) else None
    if isinstance(access, dict) and access.get("name") in ACCESS_PROFILES:
        try:
            claimed = AccessProfile.from_dict(access)
        except (TypeError, ValueError):
            claimed = None
        if claimed is not None and claimed.to_dict() != ACCESS_PROFILES[access["name"]].to_dict():
            problems.append(
                f"the access profile is named {access['name']!r} but differs from that preset; a leaderboard column "
                "is one preset, a custom profile needs its own name"
            )
    if notes.get("instance_problems"):
        problems.append(
            f"{len(notes['instance_problems'])} instance(s) start outside the robot's joint limits "
            "(notes.instance_problems); an unphysical start is resolved differently by every engine, so the number "
            "is not reproducible: fix the demo file before scoring on it"
        )
    demos = notes.get("demos")
    if demos is not None and not (isinstance(demos, dict) and demos.get("sha256")):
        problems.append("notes.demos names a demo file without its sha256; a local demo file is not reproducible")
    policy = result.policy if isinstance(result.policy, dict) else {}
    server = policy.get("server") if isinstance(policy.get("server"), dict) else {}
    family = policy.get("family")
    if family in LEARNED_FAMILIES:
        has_weights = bool(policy.get("checkpoint_sha256") and policy.get("checkpoint_url")) or bool(
            server.get("checkpoint_sha256") or server.get("model_revision")
        )
        if not has_weights:
            problems.append(
                f"a {family!r} policy must name its weights: policy.checkpoint_sha256 + policy.checkpoint_url, or "
                "the served policy's checkpoint_sha256 / model_revision metadata"
            )
    if family == "agent" and not (policy.get("model") or server.get("model")):
        problems.append("an 'agent' policy must record the model id it called (policy.model)")
    problems.extend(manifest_problems(result, suite))
    return problems


def _matches(result: BenchmarkResult, split: str, entry: SuiteTask, suite: BenchmarkSuite) -> bool:
    tag = result.notes.get("suite") if isinstance(result.notes, dict) else None
    if isinstance(tag, dict) and (tag.get("name") != suite.name or tag.get("split") != split):
        return False
    if result.task != entry.task:
        return False
    return not entry.robots or tuple(result.robots) == entry.robots


def suite_report(
    suite: BenchmarkSuite,
    results: Iterable[BenchmarkResult],
    *,
    split: str | None = None,
    policy: str | None = None,
) -> dict[str, Any]:
    """Score ``results`` of one policy against ``suite``: per task, per split (task-macro and pooled).

    A result counts for a suite task when its task name (and robots, when the suite pins them)
    match, its protocol agrees with the suite's on every field in :data:`SCORING_FIELDS` (episode
    count and seed may differ), and — for results written by ``bench suite run`` — its suite and split
    tags agree. Results that match a task but not its protocol are listed under ``rejected``, not
    scored. Runs of one task are pooled. A split's ``macro_success_rate`` is the mean over its tasks
    and is ``None`` while any task is missing or has no defined success signal (``complete`` is False).

    Results of several policies are refused unless ``policy`` names the one to score.
    """
    results = [r for r in results if policy is None or r.policy.get("name") == policy]
    policies = sorted({str(r.policy.get("name")) for r in results})
    if len(policies) > 1:
        raise ValueError(f"results of several policies {policies}; score one at a time (policy=...)")
    simulators = sorted({r.simulator for r in results})
    if len(simulators) > 1:
        raise ValueError(f"results from several simulators {simulators}; report one backend at a time")
    report: dict[str, Any] = {
        "suite": suite.name,
        "simulator": simulators[0] if simulators else suite.simulator,
        "policy": policies[0] if policies else policy,
        "splits": {},
        "rejected": [],
    }
    for split_name in [split] if split else list(suite.splits):
        rows = []
        for _, entry in suite.entries(split_name):
            runs = []
            expected = suite.protocol_for(entry)
            for r in results:
                if not _matches(r, split_name, entry, suite):
                    continue
                mismatch = _protocol_mismatch(r, expected)
                if mismatch:
                    report["rejected"].append({"split": split_name, "task": entry.task, "mismatch": mismatch})
                else:
                    runs.append(r)
            robots_seen = sorted({tuple(r.robots) for r in runs})
            if len(robots_seen) > 1:
                raise ValueError(
                    f"{suite.name}/{split_name}: {entry.task} has results on several robots "
                    f"{[list(r) for r in robots_seen]}; pin the robots in the suite or score one robot's files at a time"
                )
            episodes = [e for r in runs for e in r.episodes]
            defined = bool(runs) and all(r.notes.get("success_defined", True) for r in runs)
            k, n = sum(1 for e in episodes if e.success), len(episodes)
            rows.append({
                "task": entry.task,
                "dimensions": list(entry.dimensions),
                "robots": list(entry.robots) or (list(runs[0].robots) if runs else []),
                "runs": len(runs),
                "episodes": n,
                "successes": k,
                "success_rate": (k / n) if (n and defined) else None,
                "success_rate_ci95": list(wilson_interval(k, n)) if (n and defined) else None,
                "status": "missing" if not runs else ("undefined" if not defined else "scored"),
            })
        scored = [r for r in rows if r["success_rate"] is not None]
        complete = len(scored) == len(rows)
        k = sum(r["successes"] for r in scored)
        n = sum(r["episodes"] for r in scored)
        report["splits"][split_name] = {
            "tasks": rows,
            "complete": complete,
            "missing": [r["task"] for r in rows if r["status"] != "scored"],
            "macro_success_rate": (sum(r["success_rate"] for r in scored) / len(scored)) if complete else None,
            "macro_success_rate_scored": (sum(r["success_rate"] for r in scored) / len(scored)) if scored else None,
            "pooled_success_rate": (k / n) if n else None,
            "episodes": n,
            "dimensions": _dimension_macros(rows),
        }
    return report


def _dimension_macros(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Task-macro success per capability tag over the tasks that carry it (``None`` while one is unscored)."""
    tags: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        for tag in row.get("dimensions", ()):
            tags.setdefault(tag, []).append(row)
    out = {}
    for tag, tagged in sorted(tags.items()):
        scored = [r for r in tagged if r["success_rate"] is not None]
        out[tag] = {
            "tasks": [r["task"] for r in tagged],
            "macro_success_rate": (sum(r["success_rate"] for r in scored) / len(scored))
            if scored and len(scored) == len(tagged)
            else None,
        }
    return out


def suite_table(report: dict[str, Any]) -> str:
    """Markdown rendering of :func:`suite_report`: one table per split, then a summary line each."""

    def pct(v):
        return "-" if v is None else f"{v:.3f}"

    who = f", policy {report['policy']}" if report.get("policy") else ""
    lines = [f"## {report['suite']} ({report['simulator'] or 'any simulator'}{who})", ""]
    for split, block in report["splits"].items():
        lines += [
            f"### {split}",
            "",
            "| task | robots | episodes | success rate | 95% CI | status |",
            "|---|---|---|---|---|---|",
        ]
        for r in block["tasks"]:
            ci = (
                "-"
                if r["success_rate_ci95"] is None
                else f"[{r['success_rate_ci95'][0]:.3f}, {r['success_rate_ci95'][1]:.3f}]"
            )
            lines.append(
                f"| {r['task']} | {', '.join(r['robots'])} | {r['episodes']} | {pct(r['success_rate'])} | {ci} | {r['status']} |"
            )
        if block["complete"]:
            head = f"task-macro {pct(block['macro_success_rate'])}"
        else:
            head = (
                f"INCOMPLETE ({len(block['missing'])} task(s) without a score: {', '.join(block['missing'])}); "
                f"macro over scored tasks {pct(block['macro_success_rate_scored'])}"
            )
        lines += [
            "",
            f"{split}: {head}, pooled {pct(block['pooled_success_rate'])} over {block['episodes']} episodes",
        ]
        if block.get("dimensions"):
            dims = ", ".join(f"{tag} {pct(d['macro_success_rate'])}" for tag, d in block["dimensions"].items())
            lines.append(f"{split} by dimension: {dims}")
        lines.append("")
    for r in report.get("rejected", []):
        lines.append(f"- not scored, protocol differs: {r['split']}/{r['task']}: {'; '.join(r['mismatch'])}")
    return "\n".join(lines).rstrip() + "\n"


def _reset_registry_for_tests() -> None:
    global _DISCOVERED
    _SUITES.clear()
    _DISCOVERED = False
    log.debug("bench suite registry cleared")
