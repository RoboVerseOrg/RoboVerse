"""RoboVerse benchmark suites (``python -m metasim bench suite list``).

A suite is a fixed task list in splits under one protocol (``metasim.bench.suite``). Only tasks
whose demos replay on the suite's backend belong in it: a task the replay baseline cannot solve
would measure the task, not the policy (``python -m metasim bench health`` is the gate).

A suite scores every task on an **instance set that ships with the repository**
(``instances/<suite>/<task>/<robot>_v2.json.gz``, frozen by ``tools/bench/freeze_instances.py`` from the task's
published demos: the first N instances whose initial state is inside the robot's joint limits and whose reference
demo replays on the suite's backend, with a sidecar saying which were skipped and why). The benchmark's instances
are therefore versioned with the code and hashed in the suite manifest, and a number does not depend on what a
path on the Hub holds today.
"""

from __future__ import annotations

import json
from pathlib import Path

from metasim.bench import BenchmarkSuite, EvalProtocol, SuiteTask, register_suite

ROOT = Path(__file__).resolve().parents[2]
INSTANCES = Path(__file__).parent / "instances"
"""Frozen instance sets, one file per (suite, task): the demos the suite scores on, as gzip JSON."""


def _instances(suite: str, task: str, robot: str = "franka") -> SuiteTask:
    """The suite entry for ``task``, scored on its frozen instance set (a repository-relative path)."""
    path = INSTANCES / suite / task / f"{robot}_v2.json.gz"
    return SuiteTask(task=task, demos=path.relative_to(ROOT).as_posix())


MANIFESTS = Path(__file__).parent / "manifests"
"""Asset manifests, one per suite (``tools/assets/freeze_suite_manifest.py``): every file a suite's tasks load with
its sha256, and the Hub revision they were frozen at. A suite with a manifest pins its downloads and refuses
results scored on other bytes."""


def _manifest(name: str) -> dict | None:
    path = MANIFESTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


TABLETOP_MUJOCO = register_suite(
    BenchmarkSuite(
        name="tabletop-mujoco",
        simulator="mujoco",
        description=(
            "Single-arm Franka tabletop manipulation on MuJoCo: five ManiSkill-derived tasks, each scored on a "
            "frozen set of 50 instances taken in order from the published demos (initial states inside the joint "
            "limits, reference demo replays on MuJoCo; suites/instances/tabletop-mujoco/<task>/*.json.gz, "
            "sidecar lists what was skipped). Task-macro over 50 episodes, one per instance. The episode cap is "
            "3x the 75th-percentile demo length of the set, clipped to the task's own time-out. Every task "
            "carries a prompt bank, so --prompt-split heldout measures instruction generalisation."
        ),
        splits={
            "core": tuple(
                _instances("tabletop-mujoco", t)
                for t in ("pick_cube", "stack_cube", "push_cube", "pull_cube", "lift_peg_upright")
            ),
        },
        protocol=EvalProtocol(episodes=50, demo_budget_factor=3.0, demo_budget_quantile=0.75, seed=0),
        manifest=_manifest("tabletop-mujoco"),
    )
)

__all__ = ["TABLETOP_MUJOCO"]
