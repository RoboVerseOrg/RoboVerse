"""``tools/bench/leaderboard.py``: the leaderboard page is generated from the result files under ``results/``.

Drives the generator on a temporary results tree: the layout rule (``results/<suite>/<submission>/**/*.json``,
``results/robots/`` ignored, anything else an error), schema validation of every file, the reproducibility
checks a row must pass (or declare itself provisional), the per-submission provenance table and the ``--check``
mode CI runs.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "tools" / "bench" / "leaderboard.py"
SUITE = "tabletop-mujoco"
COMMAND = "python -m metasim bench suite run --suite tabletop-mujoco --sim mujoco --policy replay --out-dir out"


@pytest.fixture
def gen(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("leaderboard", GEN)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(module, "PAGE", tmp_path / "leaderboard.md")
    real_commit_known = module.commit_known
    monkeypatch.setattr(
        module, "commit_known", lambda sha, **kw: sha == "abcdef0123456789" or real_commit_known(sha, **kw)
    )
    return module


def test_a_row_at_a_commit_this_repository_does_not_have_is_refused(gen, tmp_path):
    import subprocess

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert gen.commit_known(head) and not gen.commit_known("0" * 40)
    assert gen.commit_known("0" * 40, repo=tmp_path), "outside a repository there is nothing to check against"
    sub = tmp_path / "results" / SUITE / "2026-12-01-x"
    _result("pick_cube", "replay", (True,), commit="0" * 40).save(sub / "r.json")
    with pytest.raises(ValueError, match="is not on this branch's history"):
        gen.load_all()


def _result(
    task: str,
    policy: str,
    successes,
    *,
    access: str = "privileged",
    policy_extra=None,
    notes_extra=None,
    wall_time_s=None,
    simulator: str = "mujoco",
    dirty: bool = False,
    tagged: bool = True,
    commit: str = "abcdef0123456789",
):
    """A result as ``bench suite run`` writes it for the tabletop-mujoco suite: reproducible unless told otherwise."""
    from metasim.bench import (
        AccessProfile,
        BenchmarkResult,
        EpisodeResult,
        EvalProtocol,
        get_access_profile,
        get_suite,
        instance_set_hash,
    )

    manifest = get_suite(SUITE).manifest or {"assets": {}, "tasks": {}, "hub_revision": None}
    robot_asset = "roboverse_data/robots/franka/mjcf/panda.xml"
    assets = {"franka": {"asset": {"path": robot_asset, **manifest["assets"].get(robot_asset, {"sha256": "0" * 64})}}}
    demo_path = manifest["tasks"].get(task, {}).get("demo_file")
    demo_file = (
        {"path": demo_path, **manifest["assets"][demo_path]} if demo_path else None
    )  # a task outside the suite has no frozen demo file

    protocol = EvalProtocol(
        episodes=len(successes),
        seed=7,
        demo_budget_factor=3.0,
        demo_budget_quantile=0.75,
        name=SUITE,
        access=get_access_profile(access),
    )
    assert isinstance(protocol.access, AccessProfile)
    episodes = [
        EpisodeResult(
            index=i,
            env_id=0,
            instance_index=i,
            instance_id=f"{i}:x",
            seed=7 + i,
            success=s,
            steps=10,
            terminated=s,
            time_out=not s,
            return_sum=0.0,
        )
        for i, s in enumerate(successes)
    ]
    notes = {
        "episode_cap": 300,
        "episode_cap_source": "demos",
        "access": access,
        "success_defined": True,
        "command": COMMAND,
        # the hash the evaluator computes on the suite's instance set (the gate compares against the sidecar's)
        "instance_pool_hash": (instance_set_hash(demo_path) if demo_path else None) or "ab" * 32,
        **({"demo_file": demo_file} if demo_file else {}),
        **({"demos": demo_file} if demo_file else {}),  # the suite's instance set, as `bench suite run` records it
        **({"suite": {"name": SUITE, "split": "core"}} if tagged else {}),
        **(notes_extra or {}),
    }
    return BenchmarkResult(
        task=task,
        simulator=simulator,
        robots=["franka"],
        num_envs=1,
        protocol=protocol.to_dict(),
        policy={"name": policy, **(policy_extra or {})},
        episodes=episodes,
        provenance={
            "metasim_version": "1.1.0",
            "git_commit": commit,
            "git_dirty": dirty,
            "backend_versions": {"mujoco": "3.17.0"},
            "assets": assets,
            "hub": {"repos": ["RoboVerseOrg/roboverse_data"], "revision": manifest.get("hub_revision")},
        },
        wall_time_s=wall_time_s,
        notes=notes,
    )


def test_page_lists_reproducible_submissions_with_matrix_and_provenance(gen, tmp_path):
    sub = tmp_path / "results" / SUITE / "2026-12-01-acme"
    _result("pick_cube", "replay", (True, True)).save(sub / "replay" / "pick.json")
    _result(
        "pick_cube",
        "acme-vla",
        (True, False),
        access="visual",
        policy_extra={
            "family": "vla",
            "server": {"model": "acme/vla-7b", "checkpoint_sha256": "f0255386deadbeef", "model_revision": "r1"},
            "usage": {"llm_calls": 4, "llm_tokens": 900, "llm_time_s": 3.5},
        },
        wall_time_s=9.0,
    ).save(sub / "vla" / "pick.json")
    # the robot kit's runs live under results/robots/ and are not benchmark results
    robots = tmp_path / "results" / "robots" / "2026-12-01-mujoco-check"
    robots.mkdir(parents=True)
    (robots / "robots.json").write_text("{}")

    page = gen.render(gen.load_all())
    assert f"## {SUITE}" in page and "### 2026-12-01-acme" in page
    assert "1 reproducible submission(s), 0 provisional; 2 result files." in page
    assert "Tasks: pick_cube, stack_cube, push_cube, pull_cube, lift_peg_upright." in page
    assert "| acme-vla (vla) |" in page and "| replay |" in page, "the methods x tiers matrix (one simulator: no @sim)"
    assert "1.000* (1 tasks, 2 ep)" in page, "partial is judged against the suite's five tasks, not the tasks seen"
    assert "- MetaSim 1.1.0; commit(s) `abcdef0123`; mujoco 3.17.0" in page
    assert "- verification: not yet re-run (`tools/bench/verify_submission.py`)" in page
    assert "Provenance, one row per result file:" in page
    rows = [line for line in page.splitlines() if line.startswith("| pick_cube | ")]
    assert (
        f"| pick_cube | acme-vla | visual | 2 | 7 | `abcdef0123` | 300 (demos) | 4.5 | - | llm_calls 4, llm_tokens 900 | "
        f"`{COMMAND}` |"
    ) in rows, "seconds per episode is the run's wall clock (9.0 s) over its two episodes"
    assert f"| pick_cube | replay | privileged | 2 | 7 | `abcdef0123` | 300 (demos) | - | - | - | `{COMMAND}` |" in rows
    assert "Provisional" not in page
    assert "robots" not in page.split(f"## {SUITE}")[0].split("Generated by")[1]


def test_an_unreproducible_file_fails_the_build_unless_the_submission_says_it_is_provisional(gen, tmp_path):
    sub = tmp_path / "results" / SUITE / "2026-12-01-dirty"
    _result("pick_cube", "replay", (True,), dirty=True).save(sub / "r.json")
    with pytest.raises(ValueError, match=r"dirty or unknown working tree.*PROVISIONAL\.md"):
        gen.load_all()
    (sub / "PROVISIONAL.md").write_text("Scored before the gate existed; to be re-run from the release image.\n")
    page = gen.render(gen.load_all())
    assert "0 reproducible submission(s), 1 provisional" in page
    assert "No reproducible submission yet." in page
    assert "### Provisional submissions" in page and "**Provisional.** Scored before the gate existed" in page
    assert "- `r.json`: produced from a dirty or unknown working tree" in page
    assert "`abcdef0123`\\*" in page, "a dirty commit is starred in the provenance table"
    (sub / "PROVISIONAL.md").write_text("\n")
    with pytest.raises(ValueError, match="must say why"):
        gen.load_all()


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda r: _result("pick_cube", "replay", (True,), tagged=False), "not written by `bench suite run"),
        (lambda r: _result("close_box", "replay", (True,)), "is not in suite"),
        (lambda r: _result("pick_cube", "replay", (True,), simulator="isaacsim"), "the suite is defined on 'mujoco'"),
        (lambda r: _result("pick_cube", "replay", (True,), notes_extra={"command": None}), "notes.command"),
        (lambda r: _result("pick_cube", "replay", (True,), notes_extra={"instance_pool_hash": None}), "fingerprinted"),
        (
            lambda r: _result("pick_cube", "replay", (True,), notes_extra={"demos": "scratch/x.pkl"}),
            "without its sha256",
        ),
        (lambda r: _result("pick_cube", "dp", (True,), policy_extra={"family": "il"}), "must name its weights"),
        (lambda r: _result("pick_cube", "agent", (True,), policy_extra={"family": "agent"}), "model id"),
        (
            lambda r: _result(
                "pick_cube",
                "replay",
                (True,),
                notes_extra={
                    "demo_file": {
                        "path": "roboverse_pack/suites/instances/tabletop-mujoco/pick_cube/franka_v2.json.gz",
                        "sha256": "f" * 64,
                        "bytes": 1,
                    }
                },
            ),
            "differs from the manifest",
        ),
    ],
)
def test_each_reproducibility_rule_is_enforced(gen, tmp_path, make, message):
    sub = tmp_path / "results" / SUITE / "2026-12-01-x"
    make(None).save(sub / "r.json")
    with pytest.raises(ValueError, match=message):
        gen.load_all()


def test_misfiled_duplicated_and_malformed_files_fail_the_build(gen, tmp_path):
    results = tmp_path / "results"
    good = _result("pick_cube", "replay", (True,))
    good.save(results / SUITE / "2026-12-01-acme" / "r.json")
    assert gen.main([]) == 0

    good.save(results / SUITE / "shallow.json")
    with pytest.raises(ValueError, match="not a submission"):
        gen.load_all()
    (results / SUITE / "shallow.json").unlink()

    good.save(results / SUITE / "Acme_Run" / "r.json")
    with pytest.raises(ValueError, match="<YYYY-MM-DD>-<name>"):
        gen.load_all()
    (results / SUITE / "Acme_Run" / "r.json").unlink()

    good.save(results / "no-such-suite" / "2026-12-01-acme" / "r.json")
    with pytest.raises(ValueError, match="no suite named"):
        gen.load_all()
    (results / "no-such-suite" / "2026-12-01-acme" / "r.json").unlink()

    copy = results / SUITE / "2026-12-01-acme" / "again.json"
    copy.write_bytes((results / SUITE / "2026-12-01-acme" / "r.json").read_bytes())
    with pytest.raises(ValueError, match="byte-identical"):
        gen.load_all()
    copy.unlink()

    data = json.loads(json.dumps(good.to_dict()))
    data["surprise"] = 1
    (results / SUITE / "2026-12-01-acme" / "bad.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="surprise"):
        gen.load_all()


def test_check_mode_reports_a_stale_page_and_passes_after_a_write(gen, tmp_path, capsys):
    sub = tmp_path / "results" / SUITE / "2026-12-01-acme"
    _result("pick_cube", "replay", (True,)).save(sub / "r.json")
    assert gen.main(["--check"]) == 1, "no page yet: stale"
    assert "stale" in capsys.readouterr().err
    assert gen.main([]) == 0
    assert gen.main(["--check"]) == 0
    _result("stack_cube", "replay", (False,)).save(sub / "s.json")
    assert gen.main(["--check"]) == 1, "a new result file makes the committed page stale"


def test_verification_sidecar_is_shown(gen, tmp_path):
    sub = tmp_path / "results" / SUITE / "2026-12-01-acme"
    _result("pick_cube", "replay", (True,)).save(sub / "r.json")
    (sub / "VERIFIED.json").write_text(
        json.dumps({
            "status": "reproduced",
            "by": "nightly-gate",
            "commit": "abcdef0123456789",
            "date": "2026-12-02",
            "delta": 0.0,
        })
    )
    page = gen.render(gen.load_all())
    assert "- verification: **reproduced** by nightly-gate on 2026-12-02 at `abcdef0123`, delta 0.0" in page


def test_committed_page_matches_the_committed_results():
    """The CI step, run here too: the page under docs/ is the one these result files generate."""
    spec = importlib.util.spec_from_file_location("leaderboard_live", GEN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0
