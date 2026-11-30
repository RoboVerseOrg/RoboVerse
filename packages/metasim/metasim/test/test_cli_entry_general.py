"""Every ``python -m metasim`` entry point driven end to end through ``main(argv)``, with fakes where a simulator,
a policy server or a task would be: the parser, the wiring and the files each command writes are what is tested.

A crash in the glue between parser and library (a renamed attribute, a missing default) is invisible to the
library tests; this file is where it shows.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest

import metasim.__main__ as cli
import metasim.bench as bench
from metasim.bench import BenchmarkResult, BenchmarkSuite, EvalProtocol, HoldPolicy, SuiteTask

from .test_bench_general import _episode, _ScriptedEnv


def _result(task: str, successes: tuple[bool, ...], *, policy: str = "hold", protocol: EvalProtocol | None = None):
    protocol = protocol or EvalProtocol(episodes=len(successes))
    return BenchmarkResult(
        task=task,
        simulator="mujoco",
        robots=["bot"],
        num_envs=1,
        protocol=protocol.to_dict(),
        policy={"name": policy},
        episodes=[_episode(i, s) for i, s in enumerate(successes)],
    )


def _fake_evaluate(outcomes: dict[str, tuple[bool, ...]]):
    """``evaluate`` that returns the planned outcomes for ``task_name`` and accepts every keyword the CLI passes."""

    def fake(env, policy, protocol, policy_info=None, on_episode=None, task_name=None, on_observation=None, **_):
        episodes = [_episode(i, s) for i, s in enumerate(outcomes[task_name])]
        for ep in episodes:
            if on_episode is not None:
                on_episode(ep)
        return BenchmarkResult(
            task=task_name,
            simulator="mujoco",
            robots=["bot"],
            num_envs=1,
            protocol=protocol.to_dict(),
            policy={"name": policy.name, **(policy_info or {})},
            episodes=episodes,
        )

    return fake


class _Env:
    scenario = SimpleNamespace(robots=[SimpleNamespace(name="bot")], simulator="mujoco", cameras=[])

    def close(self):
        return None


@pytest.fixture
def suite(monkeypatch):
    """A two-task suite registered for the test only (discovery is marked done so no content package is imported)."""
    import metasim.bench.suite as suites

    s = BenchmarkSuite(
        name="cli-test",
        splits={
            "core": (
                SuiteTask(
                    "t_a",
                    dimensions=("precision",),
                    demos="roboverse_pack/suites/instances/cli-test/t_a/bot_v2.json.gz",
                ),
                "t_b",
            )
        },
        protocol=EvalProtocol(episodes=2),
        simulator="mujoco",
        description="two fake tasks",
    )
    monkeypatch.setattr(suites, "_SUITES", {"cli-test": s})
    monkeypatch.setattr(suites, "_DISCOVERED", True)
    return s


# -- listing commands ----------------------------------------------------------------------------------


def test_bench_list_filters_and_prints_json(monkeypatch, capsys):
    import metasim.task.registry as registry

    monkeypatch.setattr(registry, "list_tasks", lambda: ["pick_cube", "stack_cube", "walk"])
    assert cli.main(["bench", "list", "--filter", "cube"]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines() == ["pick_cube", "stack_cube"] and "2 task(s)" in err
    assert cli.main(["bench", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"count": 3, "tasks": ["pick_cube", "stack_cube", "walk"]}


def test_bench_submit_assembles_and_checks_a_submission(suite, tmp_path, capsys):
    """`bench submit` copies result files into results/<suite>/<name>/, runs the leaderboard's checks and previews."""
    from metasim.bench import BenchmarkResult, EpisodeResult

    def result(task, ok=True, *, tagged=True, dirty=False):
        return BenchmarkResult(
            task=task,
            simulator="mujoco",
            robots=["bot"],
            num_envs=1,
            protocol=EvalProtocol(episodes=1, name="cli-test").to_dict(),
            policy={"name": "hold"},
            episodes=[
                EpisodeResult(
                    index=0,
                    env_id=0,
                    instance_index=0,
                    instance_id="0:0:x",
                    seed=0,
                    success=ok,
                    steps=3,
                    terminated=ok,
                    time_out=not ok,
                    return_sum=0.0,
                )
            ],
            provenance={"git_commit": "abc123", "git_dirty": dirty},
            notes={
                "success_defined": True,
                "command": "python -m metasim bench suite run --suite cli-test",
                "instance_pool_hash": "ab" * 32,
                **({"suite": {"name": "cli-test", "split": "core"}} if tagged else {}),
                **(
                    {
                        "demos": {
                            "path": "roboverse_pack/suites/instances/cli-test/t_a/bot_v2.json.gz",
                            "sha256": "0" * 64,
                        }
                    }
                    if task == "t_a"
                    else {}
                ),  # t_a is scored on the suite's instance set
            },
        )

    run_dir = tmp_path / "run"
    result("t_a").save(run_dir / "core__t_a__bot__hold.json")
    result("t_b", False).save(run_dir / "core__t_b__bot__hold.json")
    (run_dir / "suite.json").write_text("{}")  # a report file: not a result
    results_dir = tmp_path / "results"
    argv = [
        "bench",
        "submit",
        str(run_dir),
        "--suite",
        "cli-test",
        "--name",
        "2026-12-01-acme",
        "--results-dir",
        str(results_dir),
    ]
    assert cli.main(argv) == 0
    out, err = capsys.readouterr()
    copied = sorted(p.name for p in (results_dir / "cli-test" / "2026-12-01-acme").iterdir())
    assert copied == ["core__t_a__bot__hold.json", "core__t_b__bot__hold.json"]
    assert out.count("ok    ") == 2 and "| t_a |" in out and "| hold |" in out
    assert "0.500 (2 tasks, 2 ep)" in out and "next: commit" in err

    with pytest.raises(SystemExit, match="exists and is not empty"):
        cli.main(argv)
    with pytest.raises(SystemExit, match="YYYY-MM-DD"):
        cli.main(argv[:-4] + ["--name", "Acme", "--results-dir", str(results_dir)])

    bad = tmp_path / "bad"
    result("t_a", dirty=True).save(bad / "r.json")
    bad_argv = [
        "bench",
        "submit",
        str(bad),
        "--suite",
        "cli-test",
        "--name",
        "2026-12-02-dirty",
        "--results-dir",
        str(results_dir),
    ]
    assert cli.main(bad_argv) == 1
    out, err = capsys.readouterr()
    assert "FAIL" in out and "dirty or unknown working tree" in out and "--provisional" in err
    assert cli.main(bad_argv + ["--force", "--provisional", "scored before the gate existed"]) == 0
    marker = results_dir / "cli-test" / "2026-12-02-dirty" / "PROVISIONAL.md"
    assert marker.read_text() == "scored before the gate existed\n"

    # two output directories of one policy (two seeds) share every basename: both land, under their directory's name
    seed1 = tmp_path / "seed1"
    result("t_a").save(seed1 / "core__t_a__bot__hold.json")
    result("t_b").save(seed1 / "core__t_b__bot__hold.json")
    two = ["bench", "submit", str(run_dir), str(seed1), "--suite", "cli-test", "--name", "2026-12-03-two"]
    assert cli.main(two + ["--results-dir", str(results_dir)]) == 0
    copied = sorted(p.name for p in (results_dir / "cli-test" / "2026-12-03-two").iterdir())
    assert copied == [
        "run__core__t_a__bot__hold.json",
        "run__core__t_b__bot__hold.json",
        "seed1__core__t_a__bot__hold.json",
        "seed1__core__t_b__bot__hold.json",
    ]
    assert "| hold | 2 | 2 |" in capsys.readouterr().out, "both runs are pooled"
    # --force adds to a submission, but a file with other contents is never replaced, and the clash is found
    # before anything is copied
    clash_dir = results_dir / "cli-test" / "2026-12-04-clash"
    clash_dir.mkdir(parents=True)
    (clash_dir / "core__t_a__bot__hold.json").write_text("{}")
    (clash_dir / "PROVISIONAL.md").write_text("x\n")
    clash = ["bench", "submit", str(run_dir), "--suite", "cli-test", "--name", "2026-12-04-clash", "--force"]
    with pytest.raises(SystemExit, match="exists with other contents"):
        cli.main(clash + ["--results-dir", str(results_dir)])
    assert sorted(p.name for p in clash_dir.iterdir()) == ["PROVISIONAL.md", "core__t_a__bot__hold.json"], (
        "nothing was copied"
    )
    (clash_dir / "core__t_a__bot__hold.json").unlink()
    assert cli.main(clash + ["--results-dir", str(results_dir)]) == 0, "--force adds the files to the submission"
    assert len(list(clash_dir.glob("*.json"))) == 2


def test_checkpoint_url_is_recorded_with_the_hash(tmp_path):
    """A leaderboard row of a learned policy needs the weights' hash and where to fetch them; the CLI records both."""
    ckpt = tmp_path / "w.pt"
    ckpt.write_bytes(b"weights")
    base = dict(policy="hold", policy_url=None, policy_arg=None, checkpoint=None, checkpoint_url=None)
    _, info = cli._make_policy(argparse.Namespace(**base))
    assert "checkpoint_url" not in info and "checkpoint" not in info
    _, info = cli._make_policy(
        argparse.Namespace(**{**base, "checkpoint": str(ckpt), "checkpoint_url": "https://x/w.pt"})
    )
    assert info["checkpoint_url"] == "https://x/w.pt" and len(info["checkpoint_sha256"]) == 64
    with pytest.raises(SystemExit, match="--checkpoint-url names where the weights live"):
        cli._make_policy(argparse.Namespace(**{**base, "checkpoint_url": "https://x/w.pt"}))


def test_bench_access_lists_every_preset(capsys):
    assert cli.main(["bench", "access"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| name | observation |")
    for name in bench.ACCESS_PROFILES:
        assert f"| {name} |" in out


def test_bench_suite_list_text_and_json(suite, capsys):
    assert cli.main(["bench", "suite", "list"]) == 0
    out, err = capsys.readouterr()
    assert out.strip() == "cli-test  [mujoco]  core (2)" and "1 suite(s)" in err
    assert cli.main(["bench", "suite", "list", "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["name"] == "cli-test" and row["splits"] == {"core": ["t_a", "t_b"]}
    assert row["protocol"]["episodes"] == 2 and row["description"] == "two fake tasks"


def test_robot_list_prints_where_each_config_lives(monkeypatch, capsys):
    import metasim.utils.setup_util as setup

    monkeypatch.setattr(setup, "list_robots", lambda: {"franka": "pack.robots.franka_cfg", "yam": "pack.robots.yam"})
    assert cli.main(["robot", "list"]) == 0
    out, err = capsys.readouterr()
    assert out.splitlines()[0].split() == ["franka", "pack.robots.franka_cfg"] and "2 robot(s)" in err
    assert cli.main(["robot", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"franka": "pack.robots.franka_cfg", "yam": "pack.robots.yam"}


# -- result file commands ------------------------------------------------------------------------------


def test_summarize_matrix_and_validate_read_files_and_directories(tmp_path, capsys):
    d = tmp_path / "res"
    d.mkdir()
    _result("t_a", (True, False)).save(d / "a.json")
    _result("t_b", (True, True)).save(d / "b.json")
    (d / "suite.json").write_text("{}")  # a report file next to the results is skipped by the directory glob
    (d / "broken.json").write_text("{not json")

    assert cli.main(["bench", "summarize", str(d)]) == 1, "an unreadable file is reported and fails the command"
    out, err = capsys.readouterr()
    assert "t_a" in out and "t_b" in out and "skipping" in err and "broken.json" in err
    assert cli.main(["bench", "summarize", str(d / "a.json")]) == 0
    assert "t_a" in capsys.readouterr().out

    assert cli.main(["bench", "matrix", str(d / "a.json"), str(d / "b.json")]) == 0
    assert "hold" in capsys.readouterr().out
    assert cli.main(["bench", "summarize", "--json", str(d / "a.json"), str(d / "b.json")]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [(r["task"], r["successes"], r["episodes"]) for r in rows] == [("t_a", 1, 2), ("t_b", 2, 2)]
    assert cli.main(["bench", "matrix", "--json", str(d / "a.json"), str(d / "b.json")]) == 0
    cells = json.loads(capsys.readouterr().out)
    assert cells["tasks"] == ["t_a", "t_b"] and cells["methods"][0]["macro"]["privileged"]["macro_success_rate"] == 0.75

    assert cli.main(["bench", "summarize", str(tmp_path / "empty")]) == 1
    assert "no result files found" in capsys.readouterr().err

    assert cli.main(["bench", "validate", str(d / "a.json"), str(d / "broken.json"), str(d / "suite.json")]) == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("ok    ") and lines[1].startswith("FAIL  ") and lines[2].startswith("FAIL  ")
    assert cli.main(["bench", "validate", str(d / "a.json")]) == 0
    capsys.readouterr()
    assert cli.main(["bench", "validate", str(d)]) == 1, "a directory is walked: broken.json is under it"
    lines = capsys.readouterr().out.splitlines()
    assert [line[:4] for line in lines] == ["ok  ", "ok  ", "FAIL"] and "suite.json" not in "".join(lines), (
        "report files next to the results are not validated as results"
    )
    (d / "broken.json").unlink()
    assert cli.main(["bench", "validate", str(d)]) == 0
    (tmp_path / "empty").mkdir(exist_ok=True)
    assert cli.main(["bench", "validate", str(tmp_path / "empty")]) == 1
    assert "no result files" in capsys.readouterr().out
    assert cli.main(["bench", "validate", str(tmp_path / "nowhere.json")]) == 1, "a missing file is a FAIL line"
    assert capsys.readouterr().out.startswith("FAIL  ")


def test_suite_report_scores_result_files_against_the_suite(suite, tmp_path, capsys):
    proto = suite.protocol_for(suite.entries()[0][1])
    _result("t_a", (True, False), protocol=proto).save(tmp_path / "a.json")
    assert cli.main(["bench", "suite", "report", "--suite", "cli-test", str(tmp_path)]) == 1, "t_b is missing"
    out = capsys.readouterr().out
    assert "| t_a | bot | 2 | 0.500 |" in out and "| t_b |" in out and "missing" in out

    _result("t_b", (True, True), protocol=proto).save(tmp_path / "b.json")
    out_dir = tmp_path / "report"
    assert cli.main(["bench", "suite", "report", "--suite", "cli-test", "--out-dir", str(out_dir), str(tmp_path)]) == 0
    report = json.loads((out_dir / "suite.json").read_text())
    assert report["splits"]["core"]["complete"] and report["splits"]["core"]["macro_success_rate"] == 0.75
    assert report["splits"]["core"]["dimensions"]["precision"]["macro_success_rate"] == 0.5
    assert (out_dir / "suite.md").read_text().startswith("## cli-test (mujoco")

    _result("t_a", (True, True), policy="other", protocol=proto).save(tmp_path / "c.json")
    with pytest.raises(SystemExit, match="several policies"):
        cli.main(["bench", "suite", "report", "--suite", "cli-test", str(tmp_path)])
    assert cli.main(["bench", "suite", "report", "--suite", "cli-test", "--policy", "hold", str(tmp_path)]) == 0


# -- commands that run an evaluation -------------------------------------------------------------------


def test_suite_run_in_process_writes_tagged_results_and_the_report(suite, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "evaluate", _fake_evaluate({"t_a": (True, False), "t_b": (True, True)}))
    monkeypatch.setattr(cli, "_make_env", lambda *a, **k: _Env())
    monkeypatch.setattr(cli, "_make_policy", lambda args: (HoldPolicy(), {}))
    overrides = []
    monkeypatch.setattr(cli, "_apply_demos_override", lambda env, demos: overrides.append(demos))
    monkeypatch.setattr(cli, "_demos_note", lambda demos: {"path": demos, "sha256": "0" * 64, "bytes": 1, "files": 1})
    out_dir = tmp_path / "suite"
    argv = ["bench", "suite", "run", "--suite", "cli-test", "--policy", "hold", "--isolate", "never", "--device", "cpu"]
    assert cli.main([*argv, "--out-dir", str(out_dir)]) == 0
    files = sorted(p.name for p in out_dir.iterdir())
    assert files == ["core__t_a__bot__hold.json", "core__t_b__bot__hold.json", "suite.json", "suite.md"]
    a = json.loads((out_dir / "core__t_a__bot__hold.json").read_text())
    assert a["notes"]["suite"] == {"name": "cli-test", "split": "core"}
    assert a["notes"]["demos"]["path"] == "roboverse_pack/suites/instances/cli-test/t_a/bot_v2.json.gz", (
        "the suite's instance set is recorded as what the task was scored on"
    )
    assert overrides == ["roboverse_pack/suites/instances/cli-test/t_a/bot_v2.json.gz", None], (
        "the env of t_a was pointed at the instance set; t_b has none"
    )
    b = json.loads((out_dir / "core__t_b__bot__hold.json").read_text())
    assert "demos" not in b["notes"]
    assert a["notes"]["command"].startswith("python -m metasim bench suite run --suite cli-test"), (
        "a result records the command that produced it"
    )
    report = json.loads((out_dir / "suite.json").read_text())
    assert report["splits"]["core"]["macro_success_rate"] == 0.75 and report["splits"]["core"]["complete"]
    assert "task-macro 0.750" in capsys.readouterr().out

    # one task that cannot be built is reported, the others still run, the command fails
    def make_env(task, **kw):
        if task == "t_b":
            raise RuntimeError("asset missing")
        return _Env()

    monkeypatch.setattr(cli, "_make_env", make_env)
    assert cli.main([*argv, "--out-dir", str(out_dir)]) == 1
    errors = json.loads((out_dir / "errors.json").read_text())
    assert errors == [{"split": "core", "task": "t_b", "error": "RuntimeError: asset missing"}]
    assert "t_b: ERROR RuntimeError: asset missing" in capsys.readouterr().err

    monkeypatch.setattr(cli, "_make_env", lambda *a, **k: _Env())
    assert cli.main([*argv, "--out-dir", str(out_dir)]) == 0
    assert not (out_dir / "errors.json").exists(), "a clean re-run removes the previous run's failures"


def test_bench_run_records_the_command_and_the_cameras(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "evaluate", _fake_evaluate({"t": (True,)}))
    monkeypatch.setattr(cli, "_make_env", lambda *a, **k: _Env())
    monkeypatch.setattr(cli, "_make_policy", lambda args: (HoldPolicy(), {}))
    monkeypatch.setattr(cli, "_apply_demos_override", lambda env, demos: None)
    out = tmp_path / "r.json"
    argv = [
        "bench",
        "run",
        "--task",
        "t",
        "--sim",
        "mujoco",
        "--policy",
        "hold",
        "--episodes",
        "1",
        "--camera",
        "front",
    ]
    assert cli.main([*argv, "--out", str(out), "--device", "cpu"]) == 0
    notes = json.loads(out.read_text())["notes"]
    assert notes["command"] == f"python -m metasim {' '.join(argv)} --out {out} --device cpu"
    assert notes["cameras"] == ["front"]


def test_health_sweep_writes_rows_table_and_exit_code(monkeypatch, tmp_path, capsys):
    import metasim.task.registry as registry

    class _Task(_ScriptedEnv):
        def __init__(self, scenario, device):
            super().__init__(num_envs=1, schedule=[(None, 2, False)], pool_size=0)
            self.scenario = scenario

        def close(self):
            return None

    def task_class(name):
        cls = type(name, (_Task,), {"scenario": SimpleNamespace(replace=lambda **kw: SimpleNamespace(**kw))})
        cls.traj_filepath = None if name == "fresh" else "demo.pkl"
        return cls

    monkeypatch.setattr(registry, "list_tasks", lambda: ["healthy", "sick", "fresh"])
    monkeypatch.setattr(registry, "get_task_class", task_class)
    monkeypatch.setattr(bench, "evaluate", _fake_evaluate({"healthy": (True, True), "sick": (False, True)}))
    out_dir = tmp_path / "health"
    argv = ["bench", "health", "--sim", "mujoco", "--episodes", "2", "--device", "cpu", "--isolate", "never"]
    assert cli.main([*argv, "--out-dir", str(out_dir)]) == 1, "one low task fails the gate"
    health = json.loads((out_dir / "health.json").read_text())
    assert [(r["task"], r["status"]) for r in health["rows"]] == [("healthy", "ok"), ("sick", "low")], (
        "the default sweep skips tasks without demos"
    )
    assert health["threshold"] == 0.8 and health["simulator"] == "mujoco"
    table = (out_dir / "health.md").read_text()
    assert "| healthy | ok | 1.000 | 2 |" in table and "| sick | low | 0.500 | 2 |" in table
    assert "2 task(s), threshold 0.80: 1 ok, 1 low" in table
    replay = json.loads((out_dir / "healthy__bot__mujoco__replay.json").read_text())
    assert replay["notes"]["command"].startswith("python -m metasim bench health --sim mujoco")
    rows_dir = cli._health_rows_dir(str(out_dir))
    assert sorted(p.stem for p in __import__("pathlib").Path(rows_dir).iterdir()) == ["fresh", "healthy", "sick"], (
        "every task's row is written as it finishes, demos or not"
    )
    assert "sick" in capsys.readouterr().err

    assert cli.main([*argv, "--out-dir", str(out_dir), "--task", "fresh"]) == 0
    assert [r["status"] for r in json.loads((out_dir / "health.json").read_text())["rows"]] == ["no-demos"], (
        "an explicit --task is always reported"
    )


def test_bench_record_reports_kept_demos_and_fails_when_none(monkeypatch, tmp_path, capsys):
    import metasim.bench.record as record

    monkeypatch.setattr(cli, "_make_env", lambda *a, **k: _Env())
    monkeypatch.setattr(cli, "_make_policy", lambda args: (HoldPolicy(), {"spec": "hold"}))
    monkeypatch.setattr(cli, "_apply_demos_override", lambda env, demos: None)
    calls = []

    def fake_record(env, policy, protocol, *, out, success_only, task_name, on_episode, policy_info):
        calls.append({"out": out, "success_only": success_only, "episodes": protocol.episodes, "name": protocol.name})
        kept = 0 if success_only else 2
        return _result(task_name, (False, False)), {"robot": "bot", "kept": kept, "dropped": 2 - kept, "path": out}

    monkeypatch.setattr(record, "record_demos", fake_record)
    argv = ["bench", "record", "--task", "t", "--sim", "mujoco", "--episodes", "2", "--out", str(tmp_path / "d.pkl")]
    assert cli.main(argv) == 1, "no demo kept: exit 1"
    assert calls[-1] == {"out": str(tmp_path / "d.pkl"), "success_only": True, "episodes": 2, "name": "record"}
    assert "kept 0 demo(s), dropped 2" in capsys.readouterr().out
    assert cli.main([*argv, "--keep-failures"]) == 0
    assert calls[-1]["success_only"] is False and "kept 2 demo(s)" in capsys.readouterr().out


# -- served policies -----------------------------------------------------------------------------------


def test_bench_conformance_exit_code_follows_the_report(monkeypatch, capsys):
    seen = {}

    def fake_conformance(url, *, num_envs, robot_cfg, action_dim, timeout):
        seen.update(url=url, num_envs=num_envs, robot_cfg=robot_cfg, action_dim=action_dim, timeout=timeout)
        return SimpleNamespace(ok=url.endswith("good"), to_dict=lambda: {"ok": url.endswith("good")}, table=lambda: "T")

    monkeypatch.setattr(bench, "conformance", fake_conformance)
    assert cli.main(["bench", "conformance", "--policy-url", "http://x/good", "--action-dim", "9"]) == 0
    assert capsys.readouterr().out.strip() == "T"
    assert seen == {"url": "http://x/good", "num_envs": 2, "robot_cfg": None, "action_dim": 9, "timeout": 60.0}
    assert cli.main(["bench", "conformance", "--policy-url", "http://x/bad", "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == {"ok": False}


def test_bench_serve_builds_the_server_from_the_policy_flags(monkeypatch, capsys):
    built = {}

    class _Server:
        def __init__(self, policy, *, host, port, device, metadata, token=None):
            built.update(policy=policy.name, host=host, port=port, device=device, metadata=metadata, token=token)
            self.token = token
            self.url = f"http://{host}:{port}"

        def serve_forever(self):
            raise KeyboardInterrupt  # the operator stops it; the command exits cleanly

    monkeypatch.setattr(bench, "PolicyServer", _Server)
    argv = ["bench", "serve", "--policy", "hold", "--port", "1234", "--metadata", "run=abc"]
    assert cli.main(argv) == 0
    assert built == {
        "policy": "hold",
        "host": "127.0.0.1",
        "port": 1234,
        "device": "cpu",
        "metadata": {"spec": "hold", "run": "abc"},
        "token": None,
    }, "the server advertises the policy spec plus the operator metadata"
    assert "serving hold on http://127.0.0.1:1234" in capsys.readouterr().err


# -- robot sweep ---------------------------------------------------------------------------------------


def test_robot_sweep_table_counts_verdicts_and_lists_failures():
    from metasim.utils.robot_check import CheckRow, RobotReport

    checks = ("config", "assets", "kinematics", "limits", "actuators", "hold")
    good = RobotReport("good", "mujoco", [CheckRow(c, True, "fine") for c in checks])
    bad = RobotReport(
        "bad", "mujoco", [CheckRow(c, c != "hold", "sags 0.2 rad" if c == "hold" else "") for c in checks]
    )
    na = RobotReport(
        "na",
        "mujoco",
        [CheckRow("config", True, ""), CheckRow("assets", False, "no mjcf_path declared for mujoco", applicable=False)],
    )
    table = cli._robot_sweep_table([good, bad, na])
    lines = table.splitlines()
    assert lines[0] == "| robot | " + " | ".join(checks) + " | verdict |"
    assert "| good |" in lines[2] and lines[2].endswith("| pass |")
    assert lines[3].endswith("| FAIL |") and "| na |" in lines[4] and lines[4].endswith("| n/a |")
    assert "3 robot(s), 1 pass, 1 fail, 1 n/a (no asset for this backend)" in table
    assert "- bad / hold: sags 0.2 rad" in table
    assert "- na /" not in table, "a check the robot is not a candidate for is not listed as a failure"


def test_command_line_is_the_invocation_main_parsed(monkeypatch, capsys):
    import metasim.task.registry as registry

    monkeypatch.setattr(registry, "list_tasks", lambda: [])
    assert cli.main(["bench", "list", "--filter", "a b"]) == 0
    assert cli._command_line() == "python -m metasim bench list --filter 'a b'"


def test_importing_the_bench_raises_no_deprecation_warning():
    """`python -m metasim ...` must not greet a newcomer with a FutureWarning (torch.jit.script did, on every start)."""
    import subprocess
    import sys

    done = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::FutureWarning",
            "-W",
            "error::DeprecationWarning:metasim",
            "-c",
            "import metasim.bench, metasim.__main__",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]
