"""``tools/bench/verify_submission.py``: a submission is re-run from its files and the outcome recorded next to it."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "bench" / "verify_submission.py"


@pytest.fixture
def tool(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("verify_submission", TOOL)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(module, "_git_commit", lambda: "c0ffee")
    return module


def _result(task: str, successes, *, spec: str = "hold", policy_extra=None, split: str = "core", cameras=("front",)):
    return {
        "schema": "roboverse.bench.result",
        "schema_version": 1,
        "task": task,
        "simulator": "mujoco",
        "robots": ["franka"],
        "num_envs": 1,
        "protocol": {
            "episodes": len(successes),
            "seed": 7,
            "access": {"name": "privileged", "observation": "privileged"},
        },
        "policy": {"name": spec, "spec": spec, "args": {}, **(policy_extra or {})},
        "episodes": [{"index": i, "success": s} for i, s in enumerate(successes)],
        "notes": {"suite": {"name": "tabletop-mujoco", "split": split}, "cameras": list(cameras)},
        "provenance": {},
    }


def _submission(root: Path, name: str, files: dict[str, dict]) -> Path:
    folder = root / "tabletop-mujoco" / name
    folder.mkdir(parents=True)
    for rel, data in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(json.dumps(data))
    (folder / "suite.json").write_text(json.dumps({"splits": {}}))  # a report next to the results is not a result
    return folder


def _fake_run(outcomes: dict[str, tuple[bool, ...]], *, exit_code: int = 0):
    """A ``subprocess.run`` that plays ``bench suite run``: writes the planned results into ``--out-dir``."""
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        out_dir = Path(cmd[cmd.index("--out-dir") + 1])
        episodes = int(cmd[cmd.index("--episodes") + 1])
        for task, successes in outcomes.items():
            assert len(successes) == episodes
            (out_dir / f"core__{task}__franka__hold.json").write_text(json.dumps(_result(task, successes)))
        return subprocess.CompletedProcess(cmd, exit_code)

    run.calls = calls
    return run


def test_a_submission_is_rerun_from_its_files_and_compared_per_task(tool, tmp_path):
    folder = _submission(
        tool.RESULTS,
        "2026-12-01-hold",
        {
            "core__a__franka__hold.json": _result("a", (True, False)),
            "core__b__franka__hold.json": _result("b", (True, True)),
        },
    )
    run = _fake_run({"a": (True, False), "b": (True, True)})
    record = tool.verify(
        folder, out=tmp_path / "out", tolerance=0.1, python="py", device="cpu", policy_url=None, by="tester", run=run
    )
    assert record["status"] == "reproduced" and record["delta"] == 0.0 and record["commit"] == "c0ffee"
    assert record["by"] == "tester" and record["skipped"] == []
    (cmd,) = run.calls
    assert cmd[:7] == ["py", "-m", "metasim", "bench", "suite", "run", "--suite"] and cmd[7] == "tabletop-mujoco"
    assert "--policy" in cmd and cmd[cmd.index("--policy") + 1] == "hold"
    assert cmd[cmd.index("--seed") + 1] == "7" and cmd[cmd.index("--episodes") + 1] == "2"
    assert cmd[cmd.index("--split") + 1] == "core" and cmd[cmd.index("--camera") + 1] == "front"
    access_file = Path(cmd[cmd.index("--access") + 1])
    assert json.loads(access_file.read_text())["name"] == "privileged", "the tier travels as the whole profile"
    (group,) = record["groups"]
    assert group["ok"] and set(group["tasks"]) == {"a", "b"} and group["tasks"]["a"]["submitted"] == 0.5


def test_a_divergent_or_crashing_rerun_fails_the_submission(tool, tmp_path):
    folder = _submission(
        tool.RESULTS,
        "2026-12-01-hold",
        {
            "core__a__franka__hold.json": _result("a", (True, True, True, True)),
            "core__b__franka__hold.json": _result("b", (True, True, True, True)),
        },
    )
    common = dict(out=tmp_path / "out", tolerance=0.1, python="py", device="cpu", policy_url=None, by="t")
    record = tool.verify(
        folder, run=_fake_run({"a": (True, True, True, False), "b": (True, True, True, True)}), **common
    )
    assert record["status"] == "failed" and record["delta"] == 0.25
    assert record["groups"][0]["tasks"]["a"]["why"].startswith("delta 0.25 above")
    record = tool.verify(folder, run=_fake_run({"a": (True,) * 4}), **common)
    assert record["status"] == "failed" and record["groups"][0]["tasks"]["b"]["why"] == "no result in the re-run"
    record = tool.verify(folder, run=_fake_run({"a": (True,) * 4, "b": (True,) * 4}, exit_code=3), **common)
    assert record["status"] == "failed" and "exited 3" in record["groups"][0]["why"]


def test_groups_this_machine_cannot_run_are_skipped_and_said(tool, tmp_path):
    served = {"spec": "remote", "server": {"spec": "my_pkg:VLA", "model_revision": "r1"}}
    folder = _submission(
        tool.RESULTS,
        "2026-12-01-mixed",
        {
            "priv_hold/core__a__franka__hold.json": _result("a", (True, False)),
            "visual_vla/core__a__franka__vla.json": _result("a", (True, True), spec="remote", policy_extra=served),
            "ckpt/core__a__franka__il.json": _result(
                "a", (True, True), spec="my_pkg:IL", policy_extra={"checkpoint": str(tmp_path / "missing.pt")}
            ),
        },
    )
    common = dict(out=tmp_path / "out", tolerance=0.1, python="py", device="cpu", by="t")
    record = tool.verify(folder, run=_fake_run({"a": (True, False)}), policy_url=None, **common)
    assert record["status"] == "partial" and len(record["groups"]) == 1 and len(record["skipped"]) == 2
    whys = " | ".join(s["why"] for s in record["skipped"])
    assert (
        "bench serve --policy my_pkg:VLA" in whys
        and "weights r1" in whys
        and "missing.pt is not on this machine" in whys
    )
    # with a server the served group is re-run against it
    run = _fake_run({"a": (True, False)})
    record = tool.verify(folder, run=run, policy_url="http://127.0.0.1:8000", **common)
    assert any("--policy-url" in cmd for cmd in run.calls) and len(record["skipped"]) == 1


@pytest.mark.parametrize("outcomes, status, exit_code", [((True, False), "reproduced", 0), ((True, True), "failed", 1)])
def test_main_reports_a_relative_submission_path(tool, tmp_path, monkeypatch, capsys, outcomes, status, exit_code):
    folder = _submission(tool.RESULTS, "2026-12-01-hold", {"core__a__franka__hold.json": _result("a", (True, False))})
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(tool.subprocess, "run", _fake_run({"a": outcomes}))

    assert tool.main([str(folder.relative_to(tmp_path)), "--write"]) == exit_code
    assert f"{folder.relative_to(tool.RESULTS)}: {status}" in capsys.readouterr().out
    assert json.loads((folder / "VERIFIED.json").read_text())["status"] == status


def test_main_writes_the_marker_and_skips_provisional_submissions(tool, tmp_path, monkeypatch, capsys):
    good = _submission(tool.RESULTS, "2026-12-01-hold", {"core__a__franka__hold.json": _result("a", (True, False))})
    provisional = _submission(tool.RESULTS, "2026-11-27-poc", {"core__a__franka__hold.json": _result("a", (True,))})
    (provisional / "PROVISIONAL.md").write_text("dirty tree\n")
    monkeypatch.setattr(tool.subprocess, "run", _fake_run({"a": (True, False)}))
    assert tool.main(["--all", "--write", "--out", str(tmp_path / "out"), "--by", "nightly"]) == 0
    out = capsys.readouterr().out
    assert "2026-12-01-hold: reproduced" in out and "2026-11-27-poc" not in out
    record = json.loads((good / "VERIFIED.json").read_text())
    assert record["status"] == "reproduced" and record["by"] == "nightly" and record["date"]
    assert not (provisional / "VERIFIED.json").exists()
    # the marker is not read back as a result file on the next run
    assert [f.name for f, _ in tool._load_results(good)] == ["core__a__franka__hold.json"]
    (tool.RESULTS / "tabletop-mujoco" / "2026-12-01-hold" / "PROVISIONAL.md").write_text("x")
    assert tool.main(["--all", "--out", str(tmp_path / "out")]) == 0
    assert "no reproducible submission to verify" in capsys.readouterr().out
