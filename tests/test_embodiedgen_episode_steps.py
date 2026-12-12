"""Regressions for tasks using EmbodiedGen assets.

``put_banana`` carried ``max_episode_steps = 250000`` (a typo — base and the
``put_mug`` sibling both use 250), which would let an unsolved episode run for
250k steps. This statically (no sim backend) pins every embodiedgen task's
declared ``max_episode_steps`` to the base value.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest

_EMBODIEDGEN = pathlib.Path(__file__).resolve().parents[1] / "roboverse_pack" / "tasks" / "embodiedgen"
_EXPECTED = 250  # base.py / put_mug.py convention


def _max_episode_steps(path: pathlib.Path) -> int | None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "max_episode_steps" and isinstance(node.value, ast.Constant):
                    return node.value.value
    return None


@pytest.mark.general
def test_embodiedgen_max_episode_steps_are_sane():
    offenders = {}
    for path in sorted(_EMBODIEDGEN.glob("*.py")):
        val = _max_episode_steps(path)
        if val is not None and val != _EXPECTED:
            offenders[path.name] = val
    assert not offenders, f"embodiedgen tasks with off-convention max_episode_steps (expected {_EXPECTED}): {offenders}"


@pytest.mark.general
@pytest.mark.parametrize("task", ["embodiedgen.put_mug", "pick_place.pour_water"])
def test_demo_assets_have_an_upstream_mirror(task, tmp_path):
    """The mirror registry is process-wide. Each task must work when it is the first one loaded."""
    code = """
import sys
from pathlib import Path
from metasim.task.registry import get_task_class
from metasim.utils.hf_util import _upstream_url

scenario = get_task_class(sys.argv[1]).scenario
for obj in scenario.objects:
    if obj.name.startswith("traj_marker_"):
        assert Path(obj.mjcf_path).is_file(), obj.mjcf_path
table = next(obj for obj in scenario.objects if obj.name == "table")
print(_upstream_url(table.mjcf_path.removeprefix("roboverse_data/")))
print(_upstream_url("assets/EmbodiedGenData/demo_assets/table/mjcf/mesh/table.obj"))
"""
    out = subprocess.check_output([sys.executable, "-c", code, task], cwd=tmp_path, text=True)
    xml, mesh = out.splitlines()[-2:]
    assert xml.startswith("https://huggingface.co/datasets/HorizonRobotics/EmbodiedGenData/resolve/")
    assert xml.endswith("/demo_assets/table/mjcf/table.xml")
    assert mesh == xml.removesuffix("table.xml") + "mesh/table.obj"


@pytest.mark.requires_asset(
    "robots/franka/mjcf/panda.xml",
    "assets/EmbodiedGenData/demo_assets/table/mjcf/table.xml",
    "assets/EmbodiedGenData/demo_assets/mug/mjcf/mug.xml",
    "assets/EmbodiedGenData/demo_assets/vase/mjcf/vase.xml",
)
def test_pour_water_resets_from_a_bench_instance():
    """An explicit benchmark instance and the training reset should give the same seeded observation."""
    import torch

    from metasim.bench import instance_pool
    from metasim.task.registry import get_task_class

    task = get_task_class("pick_place.pour_water")
    env = task(task.scenario.replace(simulator="mujoco", num_envs=1, headless=True), "cpu")
    try:
        state = instance_pool(env)[0].state
        expected, _ = env.reset(seed=0)
        actual, _ = env.reset(states=[state], seed=0)
        torch.testing.assert_close(actual, expected)
    finally:
        env.close()
