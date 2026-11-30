#!/usr/bin/env python
"""Freeze a suite's instance sets: the demos each task is scored on, shipped with the repository.

A benchmark's instances are part of the benchmark. The published demo files are large (up to 1000 demos per
task, several MB) and live on the Hub, where a path can change under a name; some ship initial states outside
the robot's joint limits, and some reference demos do not replay on the suite's backend. This tool takes, per
task, the published demos in file order, drops an instance whose initial state is outside the limits or whose
reference demo does not replay on the suite's backend, keeps the first ``--count`` that pass, and writes them as
gzip JSON (no pickle; a reviewer can read it) under ``roboverse_pack/suites/instances/<suite>/<task>/``, with a
sidecar that names the source file (path, sha256), the kept source indices and every skipped one with its reason::

    python tools/bench/freeze_instances.py --suite tabletop-mujoco                  # all tasks, 50 instances each
    python tools/bench/freeze_instances.py --suite tabletop-mujoco --task pick_cube --count 50

Run from the repository root with the published demos downloaded (one `bench run` per task does it). Then
re-freeze the suite manifest (``tools/assets/freeze_suite_manifest.py --suite <suite>``) so the new files are
hashed, and commit both. A re-freeze is a protocol change for the suite: the instance-pool hash of every result
changes, so existing rows are no longer comparable with new ones (``result_key`` keeps them apart).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packages" / "metasim"))
sys.path.insert(0, str(REPO))
INSTANCES = REPO / "roboverse_pack" / "suites" / "instances"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _out_of_limits(state: dict, robots) -> list[str]:
    """``"robot.joint=value outside [lo, hi]"`` for every joint of a flat v2 state outside its declared limits."""
    found = []
    for cfg in robots:
        limits = getattr(cfg, "joint_limits", None) or {}
        dof = (state.get(cfg.name) or {}).get("dof_pos") if isinstance(state.get(cfg.name), dict) else None
        if not limits or not isinstance(dof, dict):
            continue
        for joint, value in dof.items():
            lo_hi = limits.get(joint)
            if lo_hi is not None and not (lo_hi[0] <= float(value) <= lo_hi[1]):
                found.append(f"{cfg.name}.{joint}={float(value):.3f} outside [{lo_hi[0]:.3f}, {lo_hi[1]:.3f}]")
    return found


def freeze_task(
    suite, entry, *, count: int, margin: int, device: str, out: Path, source: str | None = None, note: str | None = None
) -> dict:
    """Write the instance set of one suite task and return its sidecar record.

    ``source`` replaces the task's published demo file (a re-recorded set when the published one cannot be used);
    ``note`` says why, and both go into the sidecar.
    """
    import torch

    from metasim.bench import EvalProtocol, ReplayPolicy, evaluate, instance_pool
    from metasim.bench.record import _to_plain, flatten_initial_state
    from metasim.task.registry import get_task_class
    from metasim.utils.demo_util import load_traj_file, save_traj_file
    from metasim.utils.trajectory import resolve_demo_file

    cls = get_task_class(entry.task)
    scenario = cls.scenario.replace(simulator=suite.simulator, num_envs=1, headless=True)
    if entry.robots:
        scenario = scenario.replace(robots=list(entry.robots))
    env = cls(scenario, device)
    try:
        robots = list(env.scenario.robots)
        robot = robots[0].name
        if source:
            env.traj_filepath = source
            env.__dict__.pop("_bench_instance_pool", None)
        source = getattr(env, "traj_filepath", None)
        if not isinstance(source, str) or not source:
            raise SystemExit(f"{entry.task}: the task ships no demo file; nothing to freeze")
        found = resolve_demo_file(source, [r.name for r in robots])
        if found is None:
            raise SystemExit(f"{entry.task}: demo file {source} is not on this machine; run the task once to fetch it")
        source_path, source_file = found
        pool = instance_pool(env)
        if not pool:
            raise SystemExit(f"{entry.task}: no instances could be read from {source_path}")
        # the demos as the file carries them (the pool wraps actions per robot; the file layout is what is written back)
        published = load_traj_file(str(source_file))[robot]
        if len(published) != len(pool):
            raise SystemExit(
                f"{entry.task}: {len(published)} demos in {source_path} but {len(pool)} instances in the pool"
            )
        print(f"[{entry.task}] {len(pool)} published instances in {source_path}", flush=True)

        # pass 1: joint limits, in file order, up to count + margin candidates
        skipped: dict[int, str] = {}
        candidates: list[tuple[int, dict]] = []
        for inst in pool:
            if len(candidates) >= count + margin:
                break
            state = flatten_initial_state(inst.state) if isinstance(inst.state, dict) else None
            if state is None or not inst.actions:
                skipped[inst.index] = "no initial state or no demo actions"
                continue
            problems = _out_of_limits(state, robots)
            if problems:
                skipped[inst.index] = "initial state outside the joint limits: " + "; ".join(problems)
                continue
            demo = published[inst.index]
            candidates.append((
                inst.index,
                {"init_state": state, "actions": _to_plain(demo["actions"]), "states": None},
            ))
        if len(candidates) < count:
            raise SystemExit(
                f"{entry.task}: only {len(candidates)} of the first {count + margin} published instances are inside the "
                f"joint limits; {count} were asked for. Fix the published demos or lower --count"
            )

        # pass 2: the reference demo replays on the suite's backend (the replay ceiling of the set is then 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            trial = Path(tmp) / f"{robot}_v2.json.gz"
            save_traj_file({robot: [copy.deepcopy(d) for _, d in candidates]}, str(trial))
            env.traj_filepath = str(trial)
            env.__dict__.pop("_bench_instance_pool", None)
            protocol = EvalProtocol(episodes=len(candidates), seed=0, name=f"freeze-{suite.name}")
            result = evaluate(env, ReplayPolicy(), protocol, task_name=entry.task, policy_info={"spec": "replay"})
        replayed = {ep.instance_index: bool(ep.success) for ep in result.episodes}
        kept: list[tuple[int, dict]] = []
        for position, (source_index, demo) in enumerate(candidates):
            if len(kept) >= count:
                break
            if replayed.get(position):
                kept.append((source_index, demo))
            else:
                skipped[source_index] = "reference demo does not replay on the suite's backend"
        if len(kept) < count:
            raise SystemExit(
                f"{entry.task}: only {len(kept)} of {len(candidates)} candidates replay on {suite.simulator}; "
                f"{count} were asked for. Raise --margin or lower --count"
            )
        del torch
    finally:
        env.close()

    target = out / suite.name / entry.task / f"{robot}_v2.json.gz"
    target.parent.mkdir(parents=True, exist_ok=True)
    save_traj_file({robot: [d for _, d in kept]}, str(target))
    # the fingerprint `evaluate` writes into notes.instance_pool_hash for this set: the gate compares against it, so a
    # result that claims the set but ran on other instances is caught
    from metasim.bench import pool_fingerprint

    env = cls(scenario, device)
    try:
        env.traj_filepath = target.relative_to(REPO).as_posix() if target.is_relative_to(REPO) else str(target)
        env.__dict__.pop("_bench_instance_pool", None)
        pool_hash = pool_fingerprint(instance_pool(env))
    finally:
        env.close()
    record = {
        "suite": suite.name,
        "task": entry.task,
        "robot": robot,
        "simulator": suite.simulator,
        "count": len(kept),
        "source": {
            "path": source_path,
            "sha256": _sha256(source_file),
            "instances": len(pool),
            **({"note": note} if note else {}),
        },
        "kept_source_indices": [i for i, _ in kept],
        "skipped": {str(i): why for i, why in sorted(skipped.items()) if i <= max(i for i, _ in kept)},
        "file": {
            "path": target.relative_to(REPO).as_posix(),
            "sha256": _sha256(target),
            "bytes": target.stat().st_size,
        },
        "instance_pool_hash": pool_hash,
        "frozen": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    }
    target.with_name(target.name + ".json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"[{entry.task}] kept {len(kept)} (source indices {record['kept_source_indices'][0]}..{record['kept_source_indices'][-1]}), "
        f"skipped {len(record['skipped'])}: {target.relative_to(REPO)} ({record['file']['bytes']} bytes)",
        flush=True,
    )
    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task", action="append", help="freeze these tasks only (repeatable; default: every task)")
    ap.add_argument("--count", type=int, default=50, help="instances per task (the suite protocol's episode count)")
    ap.add_argument("--margin", type=int, default=30, help="extra candidates to replay beyond --count")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=str(INSTANCES), help="root of the instance sets")
    ap.add_argument(
        "--source",
        action="append",
        metavar="TASK=PATH",
        help="freeze TASK from this demo file instead of its published one (repeatable; say why with --note)",
    )
    ap.add_argument("--note", action="append", metavar="TASK=WHY", help="recorded in the sidecar next to the source")
    args = ap.parse_args(argv)
    sources = dict(kv.split("=", 1) for kv in args.source or ())
    notes = dict(kv.split("=", 1) for kv in args.note or ())
    from metasim.bench import get_suite

    suite = get_suite(args.suite)
    if not suite.simulator:
        raise SystemExit(f"suite {args.suite!r} names no simulator")
    out = Path(args.out).resolve()
    records = []
    for _, entry in suite.entries():
        if args.task and entry.task not in args.task:
            continue
        records.append(
            freeze_task(
                suite,
                entry,
                count=args.count,
                margin=args.margin,
                device=args.device,
                out=out,
                source=sources.get(entry.task),
                note=notes.get(entry.task),
            )
        )
    print(f"{len(records)} instance set(s) written under {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
