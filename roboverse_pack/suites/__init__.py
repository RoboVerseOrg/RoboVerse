"""RoboVerse benchmark suites (``python -m metasim bench suite list``).

A suite is a fixed task list in splits under one protocol (``metasim.bench.suite``). Only tasks
whose demos replay on the suite's backend belong in it: a task the replay baseline cannot solve
would measure the task, not the policy (``python -m metasim bench health`` is the gate).
"""

from __future__ import annotations

import json
from pathlib import Path

from metasim.bench import BenchmarkSuite, EvalProtocol, register_suite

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
            "Single-arm Franka tabletop manipulation on MuJoCo: the ManiSkill-derived tasks whose demos "
            "replay at >= 0.9 on MuJoCo (bench health, 2026-10-25). Scored task-macro over 50 episodes "
            "each. The episode cap is 3x the 75th-percentile recorded demo length, clipped to the task's "
            "own time-out: it tightens push_cube (216), pull_cube (237) and lift_peg_upright (534); pick_cube "
            "and stack_cube keep their 250-step time-out because their recorded demos run that long. Every "
            "task carries a prompt bank, so --prompt-split heldout measures instruction generalisation."
        ),
        splits={
            "core": ("pick_cube", "stack_cube", "push_cube", "pull_cube", "lift_peg_upright"),
        },
        protocol=EvalProtocol(episodes=50, demo_budget_factor=3.0, demo_budget_quantile=0.75, seed=0),
        manifest=_manifest("tabletop-mujoco"),
    )
)

__all__ = ["TABLETOP_MUJOCO"]
