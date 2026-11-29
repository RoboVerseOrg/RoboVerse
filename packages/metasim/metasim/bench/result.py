"""The result of an evaluation run: a versioned, self-describing JSON record.

One file per run, readable without MetaSim: the task, the robots, the simulator, the protocol that
produced the number, the policy (with its checkpoint hash when it has one), one row per episode
and the provenance of the simulation (backend versions, time base, asset hashes, git commit — the
same :class:`~metasim.utils.trajectory.Provenance` an episode record carries). Two results are
comparable when their ``task``, ``robots``, ``simulator``, ``num_envs``, instance pool and ``protocol``
(revision included) agree; :func:`summarize` groups them that way, and never pools two policies that
share a name but not a checkpoint.

Schema policy: a reader accepts exactly its ``SCHEMA_VERSION``. Top-level keys are closed (an unknown one
is an error; annotations go in ``notes``); episode fields listed in ``_EPISODE_OPTIONAL`` may be absent
(results written before they existed) and are omitted when unset. Adding a top-level key or a required
episode field bumps the version. :func:`validate_result` checks the file against itself — episode count,
indices, instance list, field types, finiteness and the embedded ``summary`` — so a hand-edited score does
not pass the submission gate; the leaderboard build adds the checks that need the repository.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "roboverse.bench.result"
SCHEMA_VERSION = 1

_EPISODE_OPTIONAL = (
    "first_success_step",
    "prompt",
    "prompt_variant",
    "wall_time_s",
    "over_budget",
    "policy_time_s",
    "policy_error",
)
"""Episode fields a reader accepts as absent (results written before they existed)."""
_REQUIRED = ("schema", "schema_version", "task", "simulator", "robots", "num_envs", "protocol", "policy", "episodes")
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.+:\-\[\]]{0,79}$")
"""What a task, robot or policy name may look like: these strings are interpolated into generated pages."""
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass
class EpisodeResult:
    """One scored episode."""

    index: int
    """Position in the run (``0 .. episodes-1``)."""
    env_id: int
    """Parallel env slot the episode ran in."""
    instance_index: int
    """Index into the task's instance pool (see ``metasim.bench.instances``)."""
    instance_id: str
    """Content-addressed id of the instance (index, seed and a hash of the initial state)."""
    seed: int
    success: bool
    """The protocol's verdict (``EvalProtocol.episode_success``)."""
    steps: int
    terminated: bool
    time_out: bool
    return_sum: float | None
    """Sum of the per-step rewards; ``None`` when a step reward was not finite (``notes["non_finite_rewards"]`` counts them)."""
    first_success_step: int | None = None
    """First step (1-based) at which the task's success predicate held; ``None`` if never."""
    prompt: str | None = None
    """The instruction the episode was given (``EvalProtocol.prompt_split``); ``None`` for a task without one."""
    prompt_variant: str | None = None
    """Which entry of the task's prompt bank ``prompt`` is."""
    wall_time_s: float | None = None
    """Wall-clock seconds from the episode's reset to its end (policy and simulator together)."""
    over_budget: bool | None = None
    """``True`` when the access tier's wall-clock budget ended the episode: a time-out at that step, scored
    by the protocol's success rule over the steps taken, exactly like the step cap."""
    policy_time_s: float | None = None
    """Seconds spent inside the policy (``reset`` and every ``act``) during the episode; what the access tier's
    ``wall_time_s`` budget is judged on. Excludes simulator stepping, rendering and recording hooks."""
    policy_error: str | None = None
    """``"<ExceptionType>: <message>"`` when a policy failure (a served policy's time-out or 5xx) ended the episode;
    such an episode is a time-out scored over the steps it took, so an unstable policy loses, not vanishes."""


_EPISODE_REQUIRED = tuple(f for f in EpisodeResult.__dataclass_fields__ if f not in _EPISODE_OPTIONAL)


def wilson_interval(successes: int, trials: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a success rate (well-behaved at 0/N and N/N, unlike the normal one)."""
    if trials <= 0:
        return (0.0, 0.0)
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class BenchmarkResult:
    """A complete evaluation run."""

    task: str
    simulator: str
    robots: list[str]
    num_envs: int
    protocol: dict[str, Any]
    policy: dict[str, Any]
    """``{"name": ..., "kind": ..., "checkpoint": ..., "checkpoint_sha256": ..., ...}`` — what was evaluated."""
    episodes: list[EpisodeResult]
    provenance: dict[str, Any] = field(default_factory=dict)
    wall_time_s: float | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    notes: dict[str, Any] = field(default_factory=dict)
    schema: str = SCHEMA
    schema_version: int = SCHEMA_VERSION

    @property
    def summary(self) -> dict[str, Any]:
        """Aggregate of ``episodes``: count, success rate with a 95% Wilson interval, mean length and return."""
        return summarize_episodes(self.episodes, success_defined=bool(self.notes.get("success_defined", True)))

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict; the computed ``summary`` is included for readers without this module."""
        data = asdict(self)
        for episode in data["episodes"]:
            # unset optional fields stay out of the file, so a reader that predates them still accepts it
            for key in _EPISODE_OPTIONAL:
                if key != "first_success_step" and episode.get(key) is None:
                    episode.pop(key, None)
        data["summary"] = self.summary
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkResult:
        """Build from a dict produced by :meth:`to_dict`; validates first (unknown top-level keys are rejected)."""
        validate_result(data)
        kwargs = {k: v for k, v in data.items() if k != "summary"}
        kwargs["episodes"] = [EpisodeResult(**e) for e in kwargs["episodes"]]
        return cls(**kwargs)

    def save(self, path: str | Path) -> Path:
        """Write the result as JSON (parent directories are created)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # allow_nan=False: a NaN would be invalid JSON for every reader without this module
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=False, default=_json_default, allow_nan=False)
        path.write_text(payload + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> BenchmarkResult:
        """Read a result written by :meth:`save`."""
        with open(path) as f:
            return cls.from_dict(json.load(f))


def summarize_episodes(episodes: list[EpisodeResult], *, success_defined: bool = True) -> dict[str, Any]:
    """The ``summary`` block of a result from its episode rows (what readers without this module see)."""
    n = len(episodes)
    successes = sum(1 for e in episodes if e.success)
    low, high = wilson_interval(successes, n)
    returns = [e.return_sum for e in episodes if e.return_sum is not None]
    return {
        "episodes": n,
        "successes": successes,
        # a task without a success signal has no success rate, not a 0 % one
        "success_defined": success_defined,
        "success_rate": (successes / n if n else 0.0) if success_defined else None,
        "success_rate_ci95": [low, high] if success_defined else None,
        "mean_steps": sum(e.steps for e in episodes) / n if n else 0.0,
        "mean_return": sum(returns) / len(returns) if returns else 0.0,
        "time_outs": sum(1 for e in episodes if e.time_out),
        "over_budget": sum(1 for e in episodes if e.over_budget),
    }


def _json_default(value):
    """Provenance may carry numpy scalars or Paths; everything else is a bug worth seeing."""
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


_EPISODE_TYPES: dict[str, tuple[type, ...]] = {
    "index": (int,),
    "env_id": (int,),
    "instance_index": (int,),
    "instance_id": (str,),
    "seed": (int,),
    "success": (bool,),
    "steps": (int,),
    "terminated": (bool,),
    "time_out": (bool,),
    "return_sum": (int, float, type(None)),
    "first_success_step": (int, type(None)),
    "prompt": (str, type(None)),
    "prompt_variant": (str, type(None)),
    "wall_time_s": (int, float, type(None)),
    "over_budget": (bool, type(None)),
    "policy_time_s": (int, float, type(None)),
    "policy_error": (str, type(None)),
}


def _typed(where: str, value: Any, types: tuple[type, ...]) -> None:
    """``value`` is one of ``types`` (a bool is not an int here) and, when a number, finite."""
    if isinstance(value, bool) and bool not in types:
        raise ValueError(f"{where} is a bool, expected {'/'.join(t.__name__ for t in types)}")
    if not isinstance(value, types):
        raise ValueError(f"{where} is {type(value).__name__}, expected {'/'.join(t.__name__ for t in types)}")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and not math.isfinite(value):
        raise ValueError(f"{where} is {value!r}; a result holds finite numbers only")


def validate_result(data: dict[str, Any], *, require_provenance: bool = False) -> None:
    """Raise ``ValueError`` naming the first thing wrong with a result dict.

    Beyond the shape (schema, required and unknown keys) the file is checked against itself: the
    protocol parses, the episode count matches it, the indices run ``0 .. n-1``, explicit instances were
    the ones run, every field has its type and every number is finite, a named checkpoint carries its
    sha256, and the embedded ``summary`` (when present) is what the episode rows give. With
    ``require_provenance`` the provenance block must be present and complete (a submission gate; a
    result of a scripted test env may lack one).
    """
    if not isinstance(data, dict):
        raise ValueError(f"a result is a JSON object, got {type(data).__name__}")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise ValueError(f"result is missing {missing}")
    if data["schema"] != SCHEMA:
        raise ValueError(f"schema is {data['schema']!r}, expected {SCHEMA!r}")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version is {data['schema_version']!r}, this reader understands {SCHEMA_VERSION}")
    unknown = set(data) - set(BenchmarkResult.__dataclass_fields__) - {"summary"}
    if unknown:
        raise ValueError(f"result has unknown top-level keys {sorted(unknown)}; free-form annotations go in `notes`")
    for key, types in (
        ("task", (str,)),
        ("simulator", (str,)),
        ("robots", (list,)),
        ("num_envs", (int,)),
        ("protocol", (dict,)),
        ("policy", (dict,)),
        ("episodes", (list,)),
        ("provenance", (dict,)),
        ("wall_time_s", (int, float, type(None))),
        ("created_at", (str,)),
        ("notes", (dict,)),
    ):
        if key in data:
            _typed(key, data[key], types)
    if not NAME_PATTERN.match(data["task"]):
        raise ValueError(f"task {data['task']!r} is not a registry name (letters, digits, _ . + : - [ ], at most 80)")
    for i, robot in enumerate(data["robots"]):
        if not isinstance(robot, str) or not NAME_PATTERN.match(robot):
            raise ValueError(f"robots[{i}] {robot!r} is not a robot name (letters, digits, _ . + : - [ ], at most 80)")
    if data["num_envs"] < 1:
        raise ValueError(f"num_envs is {data['num_envs']}, expected >= 1")
    from .protocol import EvalProtocol  # local: protocol imports access, result stays import-light

    try:
        protocol = EvalProtocol.from_dict(dict(data["protocol"]))
    except (TypeError, ValueError) as err:
        raise ValueError(f"protocol does not parse: {err}") from None
    episodes = data["episodes"]
    if len(episodes) != protocol.episodes:
        raise ValueError(f"result has {len(episodes)} episodes but its protocol planned {protocol.episodes}")
    fields = set(EpisodeResult.__dataclass_fields__)
    rows: list[EpisodeResult] = []
    for i, episode in enumerate(episodes):
        if not isinstance(episode, dict):
            raise ValueError(f"episodes[{i}] is not an object")
        unknown = set(episode) - fields
        absent = set(_EPISODE_REQUIRED) - set(episode)
        if unknown or absent:
            raise ValueError(f"episodes[{i}] has unknown fields {sorted(unknown)} / missing {sorted(absent)}")
        for key, value in episode.items():
            _typed(f"episodes[{i}].{key}", value, _EPISODE_TYPES[key])
        if episode["index"] != i:
            raise ValueError(f"episodes[{i}].index is {episode['index']}; episodes are stored in order 0 .. n-1")
        if episode["steps"] < 1 and not episode.get("policy_error"):
            raise ValueError(f"episodes[{i}].steps is {episode['steps']}; a scored episode took at least one step")
        if episode["steps"] < 0:
            raise ValueError(f"episodes[{i}].steps is {episode['steps']}")
        if episode.get("first_success_step") is not None and not 1 <= episode["first_success_step"] <= episode["steps"]:
            raise ValueError(f"episodes[{i}].first_success_step is outside 1 .. steps")
        rows.append(EpisodeResult(**episode))
    if protocol.instances is not None:
        ran = [e.instance_index for e in rows]
        if ran != list(protocol.instances):
            raise ValueError(f"protocol names instances {list(protocol.instances)} but the episodes ran {ran}")
    policy = data["policy"]
    if not isinstance(policy.get("name"), str) or not NAME_PATTERN.match(policy["name"]):
        raise ValueError(
            'policy must be an object with a "name" of letters, digits and _ . + : - [ ] (at most 80 characters); '
            f"got {policy.get('name')!r}"
        )
    if policy.get("checkpoint") is not None:
        sha = policy.get("checkpoint_sha256")
        if not isinstance(sha, str) or not _SHA256.match(sha):
            raise ValueError(
                f"policy names a checkpoint ({policy['checkpoint']!r}) without its sha256; the result must hash the "
                "weights it scores (checkpoint_sha256 is a 64-digit hex string)"
            )
    summary = data.get("summary")
    if summary is not None:
        if not isinstance(summary, dict):
            raise ValueError("summary must be an object")
        defined = bool((data.get("notes") or {}).get("success_defined", True))
        expected = summarize_episodes(rows, success_defined=defined)
        for key in ("episodes", "successes", "success_defined", "time_outs", "over_budget"):
            if key in summary and summary[key] != expected[key]:
                raise ValueError(f"summary.{key} is {summary[key]!r} but the episodes give {expected[key]!r}")
        for key in ("success_rate", "mean_steps", "mean_return"):
            got, want = summary.get(key, want_absent := object()), expected[key]
            if got is want_absent:
                continue
            if (got is None) != (want is None) or (got is not None and abs(float(got) - float(want)) > 1e-9):
                raise ValueError(f"summary.{key} is {got!r} but the episodes give {want!r}")
    provenance = data.get("provenance") or {}
    if "error" in provenance:
        raise ValueError(
            f"provenance was not recorded ({provenance['error']}); a result without it is not reproducible"
        )
    if require_provenance and not provenance:
        raise ValueError("provenance is empty; a submitted result records what produced it (backend versions, assets)")


def result_key(result: BenchmarkResult) -> tuple:
    """What makes two results comparable: task, robots, simulator, num_envs, instance pool and the scoring protocol.

    ``num_envs`` is part of it because a handler seeds a batch at once, so the same protocol on another batch
    size is another draw of randomness; the pool hash because a task evaluated on another demo file is another
    experiment; the protocol revision because the rules that turn a protocol into episodes carry a number.
    """
    protocol = result.protocol
    instances = protocol.get("instances")
    rule = protocol.get("success_rule")
    return (
        result.task,
        tuple(result.robots),
        result.simulator,
        int(result.num_envs),
        result.notes.get("instance_pool_hash") if isinstance(result.notes, dict) else None,
        int(protocol.get("revision", 1)),
        rule,
        protocol.get("hold_steps") if rule == "held" else None,
        protocol.get("max_episode_steps"),
        tuple(instances) if instances is not None else None,  # hand-picked instances are their own key
        protocol.get("demo_budget_factor"),
        protocol.get("demo_budget_quantile", 0.75) if protocol.get("demo_budget_factor") is not None else None,
        protocol.get("prompt_split", "canonical"),
        _access_key(protocol.get("access")),
    )


def _access_key(access: dict[str, Any] | None) -> tuple:
    """The whole access profile as a hashable key: two tiers that share a name but differ are not pooled."""
    from metasim.bench.access import AccessProfile

    data = AccessProfile().to_dict() if not access else access
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in data.items()))


def _access_label(key: tuple) -> str:
    """The tier name for a table; a profile that borrows a preset's name but differs from it is marked ``*``."""
    from metasim.bench.access import ACCESS_PROFILES

    data = dict(key)
    name = str(data.get("name", "privileged"))
    preset = ACCESS_PROFILES.get(name)
    return name if preset is None or _access_key(preset.to_dict()) == key else f"{name}*"


def policy_identity(policy: dict[str, Any]) -> tuple[str, str | None]:
    """``(name, weights)``: what distinguishes two evaluated policies that may share a name.

    The weights are the checkpoint hash, else a served policy's reported checkpoint hash or model revision, else
    its model id; ``None`` for a policy without any (the built-in baselines).
    """
    name = str(policy.get("name", "?"))
    server = policy.get("server") if isinstance(policy.get("server"), dict) else {}
    for candidate in (
        policy.get("checkpoint_sha256"),
        server.get("checkpoint_sha256"),
        server.get("model_revision"),
        policy.get("model_revision"),
        policy.get("model"),
        server.get("model"),
    ):
        if candidate:
            return name, str(candidate)
    return name, None


def _policy_labels(results: list[BenchmarkResult]) -> dict[tuple[str, str | None], str]:
    """One label per policy identity: the name, suffixed ``#<8 of the weights>`` when it is ambiguous.

    A method may carry one checkpoint per task (the usual imitation-learning set-up), so weights are only
    disambiguated when two identities with the same name were scored on the *same* task: those are two
    policies, not one method.
    """
    per_task: dict[tuple[str, str], set[str | None]] = {}
    for r in results:
        name, weights = policy_identity(r.policy)
        per_task.setdefault((name, r.task), set()).add(weights)
    ambiguous = {name for (name, _), weights in per_task.items() if len(weights) > 1}
    labels = {}
    for r in results:
        name, weights = policy_identity(r.policy)
        labels[(name, weights)] = f"{name}#{weights[:8]}" if name in ambiguous and weights else name
    return labels


def escape_cell(text: Any) -> str:
    """``text`` safe inside a Markdown table cell: pipes, backticks and angle brackets escaped, one line."""
    out = str(text).replace("\\", "\\\\").replace("|", "\\|").replace("`", "\\`")
    out = out.replace("<", "&lt;").replace(">", "&gt;").replace("[", "\\[").replace("]", "\\]")
    return " ".join(out.split())


def summarize_rows(results: list[BenchmarkResult]) -> list[dict[str, Any]]:
    """One row per (comparable key, policy identity), pooled over the runs that share both; plain data.

    Runs of the same policy on the same task/robot/simulator/protocol (different seeds, different machines) are
    pooled into one success rate with its Wilson interval, which is what a leaderboard row is. Two policies that
    share a name but not a checkpoint are two rows (``policy`` is then ``name#<8 of the weights>``). ``success_rate``,
    ``ci_low`` and ``ci_high`` are ``None`` when the row has no episode or when a run had no success predicate.
    This is what ``summarize`` renders and what ``bench summarize --json`` writes.
    """
    groups: dict[tuple, list[BenchmarkResult]] = {}
    for r in results:
        groups.setdefault(result_key(r) + (policy_identity(r.policy),), []).append(r)
    labels = _policy_labels(results)
    rows = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        runs = groups[key]
        (
            task,
            robots,
            simulator,
            num_envs,
            pool_hash,
            revision,
            rule,
            hold,
            cap,
            instances,
            budget,
            quantile,
            prompt_split,
            access,
            identity,
        ) = key
        episodes = [e for r in runs for e in r.episodes]
        n = len(episodes)
        k = sum(1 for e in episodes if e.success)
        defined = all(r.notes.get("success_defined", True) for r in runs)
        low, high = wilson_interval(k, n) if n and defined else (None, None)
        rows.append({
            "task": task,
            "robots": list(robots),
            "simulator": simulator,
            "num_envs": num_envs,
            "instance_pool_hash": pool_hash,
            "revision": revision,
            "success_rule": rule,
            "hold_steps": hold,
            "max_episode_steps": cap,
            "instances": list(instances) if instances is not None else None,
            "demo_budget_factor": budget,
            "demo_budget_quantile": quantile,
            "prompt_split": prompt_split,
            "access": _access_label(access),
            "policy": labels[identity],
            "policy_name": identity[0],
            "policy_weights": identity[1],
            "runs": len(runs),
            "episodes": n,
            "successes": k,
            "success_defined": defined,
            "success_rate": k / n if n and defined else None,
            "ci_low": low,
            "ci_high": high,
            "mean_steps": sum(e.steps for e in episodes) / n if n else None,
        })
    return rows


def summarize(results: list[BenchmarkResult]) -> str:
    """A Markdown table of ``summarize_rows``: one row per (comparable key, policy identity)."""
    lines = [
        "| task | robots | simulator | rule | access | policy | runs | episodes | success rate | 95% CI | mean steps |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in summarize_rows(results):
        rule, hold, cap = row["success_rule"], row["hold_steps"], row["max_episode_steps"]
        rule_label = f"{rule}" + (f" x{hold}" if rule == "held" else "") + (f", cap {cap}" if cap else "")
        if row["instances"] is not None:
            rule_label += f", instances {row['instances']}"
        if row["demo_budget_factor"] is not None:
            rule_label += f", budget {row['demo_budget_factor']:g}x p{round(100 * row['demo_budget_quantile'])}"
        if row["prompt_split"] != "canonical":
            rule_label += f", prompts {row['prompt_split']}"
        if row["num_envs"] != 1:
            rule_label += f", num_envs {row['num_envs']}"
        head = (
            f"| {escape_cell(row['task'])} | {escape_cell(', '.join(row['robots']))} | {escape_cell(row['simulator'])} | "
            f"{rule_label} | {row['access']} | {escape_cell(row['policy'])} | {row['runs']} | {row['episodes']} |"
        )
        if not row["episodes"]:
            lines.append(f"{head} - | - | - |")
        elif not row["success_defined"]:
            lines.append(f"{head} undefined | - | {row['mean_steps']:.1f} |")
        else:
            lines.append(
                f"{head} {row['success_rate']:.3f} | [{row['ci_low']:.3f}, {row['ci_high']:.3f}] | {row['mean_steps']:.1f} |"
            )
    return "\n".join(lines)


def matrix_cells(results: list[BenchmarkResult], *, tasks: Sequence[str] | None = None) -> dict[str, Any]:
    """Methods x information-access tiers as plain data: the task-macro cells and the per-task cells behind them.

    ``tasks`` is the full task list the macros are judged against (a suite's); by default the tasks seen in
    ``results``, so with every submission skipping the same task nothing would be marked partial.

    Methods are policy identities (``policy.name``, ``#<hash>`` when two checkpoints share a name on one task;
    ``@<simulator>`` when the results span several engines, which are never pooled). A per-task cell is the
    pooled success rate with its Wilson interval, or ``{"mixed": true}`` when the cell received results that are
    not comparable (different robots, caps, instance pools, revisions or num_envs). A macro cell is the mean over
    tasks of the task cells, ``partial`` when the method was scored on fewer tasks than the full set, absent
    (``None``) when the method has no result under the tier, and ``{"mixed": true}`` when any of its task cells is.
    """
    cells: dict[tuple[str, str, str], tuple[int, int]] = {}
    protocols: dict[tuple[str, str, str], set[tuple]] = {}
    families: dict[str, str] = {}
    simulators = {str(result.simulator) for result in results}
    labels = _policy_labels(results)
    for result in results:
        policy = labels[policy_identity(result.policy)]
        if len(simulators) > 1:  # engines are never pooled: the same method on another engine is another row
            policy = f"{policy} @{result.simulator}"
        if result.policy.get("family"):
            families[policy] = str(result.policy["family"])
        tier = _access_label(_access_key(result.protocol.get("access")))
        key = (policy, tier, result.task)
        wins, n = cells.get(key, (0, 0))
        cells[key] = (wins + sum(e.success for e in result.episodes), n + len(result.episodes))
        # everything that makes two results comparable except what the row and column already say
        protocols.setdefault(key, set()).add(result_key(result)[1:-1])
    mixed = {key for key, keys in protocols.items() if len(keys) > 1}
    all_tasks = {t for _, _, t in cells} | ({str(t) for t in tasks} if tasks is not None else set())
    tiers = sorted({t for _, t, _ in cells}, key=lambda t: (t != "privileged", t))
    policies = sorted({p for p, _, _ in cells}, key=lambda p: (families.get(p, "~"), p))

    def task_cell(policy: str, tier: str, task: str) -> dict[str, Any] | None:
        wins, n = cells.get((policy, tier, task), (0, 0))
        if not n:
            return None
        if (policy, tier, task) in mixed:
            return {"mixed": True, "episodes": n}
        lo, hi = wilson_interval(wins, n)
        return {"success_rate": wins / n, "ci_low": lo, "ci_high": hi, "episodes": n, "successes": wins}

    methods = []
    for policy in policies:
        macros: dict[str, dict[str, Any] | None] = {}
        per_task: dict[str, dict[str, dict[str, Any]]] = {}
        for tier in tiers:
            scored = {task: c for task in sorted(all_tasks) if (c := task_cell(policy, tier, task)) is not None}
            if scored:
                per_task[tier] = scored
            if not scored:
                macros[tier] = None
            elif any(c.get("mixed") for c in scored.values()):
                macros[tier] = {"mixed": True}
            else:
                macros[tier] = {
                    "macro_success_rate": sum(c["success_rate"] for c in scored.values()) / len(scored),
                    "tasks": len(scored),
                    "episodes": sum(c["episodes"] for c in scored.values()),
                    "partial": len(scored) < len(all_tasks),
                }
        methods.append({"method": policy, "family": families.get(policy), "macro": macros, "tasks": per_task})
    return {"tiers": tiers, "tasks": sorted(all_tasks), "methods": methods}


def matrix(results: list[BenchmarkResult], *, tasks: Sequence[str] | None = None) -> str:
    """Methods x information-access tiers: one Markdown table of task-macro success, then the per-task rows.

    The Markdown view of ``matrix_cells``. A macro cell is the mean over tasks of each task's pooled success rate,
    with the task count and the pooled episode count; a method evaluated on fewer tasks than another in the same
    column is marked ``*`` so the macros are not read as comparable. The second table lists every task row with
    its Wilson interval.
    """
    data = matrix_cells(results, tasks=tasks)
    tiers = data["tiers"]
    if not data["methods"]:
        return "no results"

    def label(method: dict[str, Any]) -> str:
        name = escape_cell(method["method"])
        return f"{name} ({escape_cell(method['family'])})" if method["family"] else name

    lines = ["| method | " + " | ".join(tiers) + " |", "|---|" + "---|" * len(tiers)]
    for method in data["methods"]:
        row = [label(method)]
        for tier in tiers:
            cell = method["macro"][tier]
            if cell is None:
                row.append("")
            elif cell.get("mixed"):
                row.append("mixed protocols")
            else:
                partial = "*" if cell["partial"] else ""
                row.append(f"{cell['macro_success_rate']:.3f}{partial} ({cell['tasks']} tasks, {cell['episodes']} ep)")
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "`*`: fewer tasks than the full set; macros are not comparable across such cells. `mixed protocols`: the cell "
        "received results that are not comparable (different robots, caps, instance pools, revisions or num_envs) "
        "and is not pooled.",
        "",
    ]
    lines += ["| task | method | " + " | ".join(tiers) + " |", "|---|---|" + "---|" * len(tiers)]
    for task in data["tasks"]:
        for method in data["methods"]:
            row = [escape_cell(task), label(method)]
            any_cell = False
            for tier in tiers:
                cell = method["tasks"].get(tier, {}).get(task)
                if cell is None:
                    row.append("")
                    continue
                any_cell = True
                if cell.get("mixed"):
                    row.append(f"mixed protocols (n={cell['episodes']})")
                else:
                    row.append(
                        f"{cell['success_rate']:.3f} [{cell['ci_low']:.2f}, {cell['ci_high']:.2f}] n={cell['episodes']}"
                    )
            if any_cell:
                lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
