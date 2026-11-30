"""``metasim.bench`` suites, prompt banks, demo budgets and served policies, without a simulator.

Reuses the scripted env of ``test_bench_general`` so the evaluator's counting is the one already
pinned there; what is new here is which instruction and cap each episode gets, how suite results
aggregate, and that a policy behind :class:`PolicyServer` scores exactly like the same policy in-process.
"""

from __future__ import annotations

import threading
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from metasim.bench import (
    BenchmarkSuite,
    EvalProtocol,
    HoldPolicy,
    PolicyServer,
    PromptBank,
    RemotePolicy,
    SuiteTask,
    TaskInstance,
    demo_budget,
    evaluate,
    plan_instances,
    suite_report,
    suite_table,
    task_prompt_bank,
    validate_result,
)
from metasim.bench import suite as suite_mod
from metasim.bench.remote import actions_to_array, flatten_observation, unflatten_observation
from metasim.test.test_bench_general import _episode, _ScriptedEnv, _state

pytestmark = pytest.mark.general

BANK = PromptBank(
    canonical="stack the red cube on the blue cube",
    train=tuple(f"train paraphrase {i}" for i in range(8)),
    heldout=("put red onto blue", "place the red block on top of the blue one"),
)


# ----------------------------------------------------------------------------------------------
# prompt banks
# ----------------------------------------------------------------------------------------------
def test_prompt_draws_are_deterministic_and_respect_the_split():
    draws = [BANK.draw(task="t", episode=i, seed=i, split="train") for i in range(400)]
    assert draws == [BANK.draw(task="t", episode=i, seed=i, split="train") for i in range(400)]
    assert all(d.prompt not in BANK.heldout for d in draws)
    variants = Counter(d.variant for d in draws)
    assert 0.12 < variants["canonical"] / 400 < 0.28  # canonical_probability 0.2
    assert len([v for v in variants if v.startswith("train_")]) == 8
    held = {BANK.draw(task="t", episode=i, seed=i, split="heldout").prompt for i in range(50)}
    assert held == set(BANK.heldout)
    assert BANK.draw(task="t", episode=3, seed=3).prompt == BANK.canonical  # default split
    # a different task draws a different sequence
    other = [BANK.draw(task="u", episode=i, seed=i, split="train").variant for i in range(50)]
    assert other != [d.variant for d in draws[:50]]


def test_prompt_bank_refuses_leaks_and_empty_heldout():
    with pytest.raises(ValueError, match="training set"):
        PromptBank(canonical="a", train=("b",), heldout=("b",))
    with pytest.raises(ValueError, match="training set"):
        PromptBank(canonical="a", heldout=("a",))
    with pytest.raises(ValueError, match="non-empty"):
        PromptBank(canonical=" ")
    with pytest.raises(ValueError, match="no held-out"):
        PromptBank(canonical="a").draw(task="t", episode=0, seed=0, split="heldout")
    assert PromptBank(canonical="a").draw(task="t", episode=0, seed=0, split="train").prompt == "a"


def test_task_prompt_bank_falls_back_to_task_desc():
    env = _ScriptedEnv(num_envs=1, schedule=[(None, 2, False)])
    assert task_prompt_bank(env) == PromptBank(canonical="do the thing")
    env.prompt_bank = BANK
    assert task_prompt_bank(env) is BANK
    env.prompt_bank = {"canonical": "x"}
    with pytest.raises(TypeError):
        task_prompt_bank(env)


def test_plan_instances_draws_one_prompt_per_episode():
    pool = [TaskInstance(index=i, seed=0, state=_state(i)) for i in range(2)]
    plan = plan_instances(pool, EvalProtocol(episodes=6, seed=10, prompt_split="heldout"), prompts=BANK, task="t")
    assert [p.prompt for p in plan] == [
        BANK.draw(task="t", episode=i, seed=10 + i, split="heldout").prompt for i in range(6)
    ]
    assert all(p.prompt_variant.startswith("heldout_") for p in plan)
    with pytest.raises(ValueError, match="no prompt bank"):
        plan_instances(pool, EvalProtocol(episodes=1, prompt_split="heldout"), prompts=None, task="t")


def test_evaluate_records_each_episode_prompt():
    env = _ScriptedEnv(num_envs=2, schedule=[(1, 2, True)], pool_size=2)
    env.prompt_bank = BANK
    seen = []

    class Spy(HoldPolicy):
        def reset(self, env_ids, instances, ctx):
            seen.extend(i.prompt for i in instances)

    env.task_desc = None  # the context's instruction falls back to the bank's canonical text
    result = evaluate(env, Spy(), EvalProtocol(episodes=4, prompt_split="train"), task_name="t")
    assert result.notes["instruction"] == BANK.canonical
    assert [e.prompt for e in result.episodes] == seen
    assert all(e.prompt_variant for e in result.episodes)
    assert result.notes["prompt_draw_revision"].startswith("roboverse.bench.prompts/")
    roundtrip = type(result).from_dict(result.to_dict())
    assert [e.prompt for e in roundtrip.episodes] == seen


# ----------------------------------------------------------------------------------------------
# demo budgets
# ----------------------------------------------------------------------------------------------
def test_demo_budget_is_factor_times_the_quantile_of_demo_lengths():
    pool = [TaskInstance(index=i, seed=0, actions=[0] * n) for i, n in enumerate([10, 20, 30, 40, 100])]
    assert demo_budget(pool, factor=3.0) == int(np.ceil(3 * np.quantile([10, 20, 30, 40, 100], 0.75)))
    assert demo_budget(pool, factor=1.0, quantile=1.0) == 100
    assert demo_budget([TaskInstance(index=0, seed=0)], factor=3.0) is None


def test_protocol_refuses_two_caps_and_bad_budget_values():
    with pytest.raises(ValueError, match="not both"):
        EvalProtocol(max_episode_steps=10, demo_budget_factor=3.0)
    with pytest.raises(ValueError, match="> 0"):
        EvalProtocol(demo_budget_factor=0.0)
    with pytest.raises(ValueError, match="quantile"):
        EvalProtocol(demo_budget_factor=2.0, demo_budget_quantile=0.0)
    with pytest.raises(ValueError, match="prompt_split"):
        EvalProtocol(prompt_split="test")
    p = EvalProtocol(demo_budget_factor=3.0, prompt_split="heldout")
    assert EvalProtocol.from_dict(p.to_dict()) == p
    # results written before the fields existed still load
    legacy = {
        k: v for k, v in p.to_dict().items() if k not in ("demo_budget_factor", "demo_budget_quantile", "prompt_split")
    }
    assert EvalProtocol.from_dict(legacy) == EvalProtocol()


def test_evaluate_applies_the_demo_budget(monkeypatch):
    env = _ScriptedEnv(num_envs=1, schedule=[(None, 500, False)])
    pool = [
        TaskInstance(index=i, seed=0, state=_state(i), actions=[{}] * n, state_hash=str(i))
        for i, n in enumerate([4, 4, 6])
    ]
    from metasim.bench import evaluator

    monkeypatch.setattr(evaluator, "instance_pool", lambda e: pool)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=2, demo_budget_factor=2.0), task_name="t")
    cap = int(np.ceil(2.0 * np.quantile([4, 4, 6], 0.75)))
    assert [(e.steps, e.time_out) for e in result.episodes] == [(cap, True), (cap, True)]
    assert result.notes["episode_cap"] == cap and result.notes["episode_cap_source"] == "demos"
    # a budget above the task's own time-out is clipped to it, and the notes say so
    env = _ScriptedEnv(num_envs=1, schedule=[(None, 500, False)])
    env.max_episode_steps = 5
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1, demo_budget_factor=2.0), task_name="t")
    assert result.notes["episode_cap"] == 5 and result.notes["episode_cap_source"].startswith("task")
    # no demos: the task's own cap applies and the notes say so
    monkeypatch.setattr(evaluator, "instance_pool", lambda e: [])
    env = _ScriptedEnv(num_envs=1, schedule=[(None, 3, False)])
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1, demo_budget_factor=2.0), task_name="t")
    assert result.episodes[0].steps == 3 and result.notes["episode_cap_source"] == "task"


# ----------------------------------------------------------------------------------------------
# suites
# ----------------------------------------------------------------------------------------------
SUITE = BenchmarkSuite(
    name="toy",
    splits={"core": ("a", "b"), "heldout": (SuiteTask(task="c", protocol={"episodes": 5}),)},
    protocol=EvalProtocol(episodes=10, demo_budget_factor=3.0),
    simulator="fake",
)


def _result(task, successes, n, *, robots=("bot",), simulator="fake", notes=None, policy="p", protocol=None):
    from dataclasses import replace

    from metasim.bench import BenchmarkResult

    return BenchmarkResult(
        task=task,
        simulator=simulator,
        robots=list(robots),
        num_envs=1,
        protocol=(protocol or replace(SUITE.protocol, episodes=n)).to_dict(),
        policy={"name": policy},
        episodes=[_episode(i, i < successes) for i in range(n)],
        notes=dict(notes or {}),
    )


def test_suite_validates_and_applies_overrides():
    assert [(s, t.task) for s, t in SUITE.entries()] == [("core", "a"), ("core", "b"), ("heldout", "c")]
    assert SUITE.protocol_for(SUITE.splits["heldout"][0]).episodes == 5
    assert SUITE.protocol_for(SUITE.splits["core"][0]).name == "toy"
    with pytest.raises(ValueError, match="both"):
        BenchmarkSuite(name="x", splits={"s1": ("a",), "s2": ("a",)})
    with pytest.raises(ValueError, match="unknown protocol fields"):
        BenchmarkSuite(name="x", splits={"s": (SuiteTask(task="a", protocol={"episode": 3}),)})
    with pytest.raises(ValueError, match="no split"):
        SUITE.entries("val")


def test_suite_report_is_task_macro_and_flags_missing_tasks():
    # a: 9/10, b: 1/2 -> macro 0.7, pooled 10/12
    report = suite_report(SUITE, [_result("a", 9, 10), _result("b", 1, 2), _result("zzz", 1, 1)])
    core, held = report["splits"]["core"], report["splits"]["heldout"]
    assert core["complete"] and core["macro_success_rate"] == pytest.approx(0.7)
    assert core["pooled_success_rate"] == pytest.approx(10 / 12)
    assert not held["complete"] and held["macro_success_rate"] is None and held["missing"] == ["c"]
    assert "INCOMPLETE" in suite_table(report) and "task-macro 0.700" in suite_table(report)
    # runs of one task are pooled; results tagged for another suite/split do not count
    report = suite_report(
        SUITE,
        [
            _result("a", 1, 2),
            _result("a", 1, 2),
            _result("b", 2, 2, notes={"suite": {"name": "other", "split": "core"}}),
        ],
        split="core",
    )
    rows = {r["task"]: r for r in report["splits"]["core"]["tasks"]}
    assert rows["a"]["runs"] == 2 and rows["a"]["success_rate"] == 0.5 and rows["b"]["status"] == "missing"
    with pytest.raises(ValueError, match="several simulators"):
        suite_report(SUITE, [_result("a", 1, 1), _result("b", 1, 1, simulator="other")])


def test_suite_report_marks_undefined_success():
    report = suite_report(
        SUITE, [_result("a", 0, 3, notes={"success_defined": False}), _result("b", 1, 1)], split="core"
    )
    rows = {r["task"]: r for r in report["splits"]["core"]["tasks"]}
    assert rows["a"]["status"] == "undefined" and not report["splits"]["core"]["complete"]


def test_suite_registry_discovers_content_packages(monkeypatch, tmp_path):
    pkg = tmp_path / "toy_suites_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from metasim.bench import BenchmarkSuite, register_suite\n"
        "register_suite(BenchmarkSuite(name='discovered', splits={'core': ('x',)}))\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("METASIM_SUITE_PACKAGES", "toy_suites_pkg:missing_suites_pkg")
    suite_mod._reset_registry_for_tests()
    try:
        assert "discovered" in suite_mod.list_suites()
        assert suite_mod.get_suite("discovered").splits["core"][0].task == "x"
        with pytest.raises(ValueError, match="no suite named"):
            suite_mod.get_suite("nope")
        with pytest.raises(ValueError, match="different suite"):
            suite_mod.register_suite(BenchmarkSuite(name="discovered", splits={"core": ("y",)}))
    finally:
        suite_mod._reset_registry_for_tests()


# ----------------------------------------------------------------------------------------------
# served policies
# ----------------------------------------------------------------------------------------------
class _DictObsEnv(_ScriptedEnv):
    """The scripted env with a tensor observation dict, so there is something to put on the wire."""

    def _obs(self):
        return {
            "robots": {"bot": {"joint_pos": torch.arange(self.num_envs * 2, dtype=torch.float32).reshape(-1, 2)}},
            "cameras": {"front": {"rgb": torch.zeros(self.num_envs, 4, 4, 3, dtype=torch.uint8)}},
        }

    def reset(self, states=None, env_ids=None, seed=None):
        super().reset(states=states, env_ids=env_ids, seed=seed)
        return self._obs(), {}

    def _observation(self, states):
        return self._obs()

    def step(self, actions):
        _, reward, terminated, time_out, info = super().step(actions)
        return self._obs(), reward, terminated, time_out, info


class _ChunkPolicy:
    """Returns a 3-step chunk ``default + 0.01 * k`` and records what it was given."""

    name = "chunker"

    def __init__(self):
        self.prompts, self.obs_keys, self.calls = [], None, 0

    def reset(self, env_ids, instances, ctx):
        self.prompts.extend(i.prompt for i in instances)

    def act(self, obs, ctx):
        self.calls += 1
        self.obs_keys = sorted(obs.robots["bot"].keys()), tuple(obs.cameras.front.rgb.shape)
        base = ctx.default_action.unsqueeze(0).repeat(ctx.num_envs, 1)
        return torch.stack([base + 0.01 * k for k in range(3)], dim=1)  # (num_envs, 3, action_dim)


@pytest.fixture
def served():
    servers = []

    def start(policy, **metadata):
        server = PolicyServer(policy, port=0, metadata=metadata)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))
        return server

    yield start
    for server, thread in servers:
        server.shutdown()
        thread.join(timeout=5)


def test_remote_hold_policy_scores_like_the_in_process_one(served):
    server = served(HoldPolicy(), checkpoint="none")
    local_env = _DictObsEnv(num_envs=2, schedule=[(3, 5, True), (None, 4, False)], pool_size=2)
    local = evaluate(local_env, HoldPolicy(), EvalProtocol(episodes=4, seed=7), task_name="t")
    remote_env = _DictObsEnv(num_envs=2, schedule=[(3, 5, True), (None, 4, False)], pool_size=2)
    remote_policy = RemotePolicy(server.url, required_metadata={"checkpoint": "none"})
    remote = evaluate(remote_env, remote_policy, EvalProtocol(episodes=4, seed=7), task_name="t")
    assert [(e.success, e.steps, e.instance_index) for e in remote.episodes] == [
        (e.success, e.steps, e.instance_index) for e in local.episodes
    ]
    assert all(torch.equal(a, b) for a, b in zip(local_env.actions, remote_env.actions, strict=True))


def test_remote_policy_carries_the_served_family_into_the_result(served):
    """A served VLA is recorded as family "vla" like a local one; a policy without a family adds nothing."""

    class _Vla(HoldPolicy):
        name = "fake-vla"
        family = "vla"

    server = served(_Vla())
    assert server.metadata["family"] == "vla" and "family" not in served(HoldPolicy()).metadata
    policy = RemotePolicy(server.url)
    assert policy.family == "vla"
    result = evaluate(
        _DictObsEnv(num_envs=1, schedule=[(2, 3, True)], pool_size=1), policy, EvalProtocol(episodes=1), task_name="t"
    )
    assert result.policy["family"] == "vla" and result.policy["name"] == "fake-vla"


def test_remote_chunks_prompts_and_observation_paths(served):
    policy = _ChunkPolicy()
    server = served(policy)
    env = _DictObsEnv(num_envs=1, schedule=[(None, 7, False)], pool_size=1)
    env.prompt_bank = BANK
    result = evaluate(env, RemotePolicy(server.url), EvalProtocol(episodes=1, prompt_split="heldout"), task_name="t")
    assert result.episodes[0].steps == 7
    assert policy.calls == 3  # 7 steps from 3-step chunks
    offsets = [round(float(a[0, 0] - 0.5), 4) for a in env.actions]
    assert offsets == [0.0, 0.01, 0.02, 0.0, 0.01, 0.02, 0.0]
    assert policy.prompts == [result.episodes[0].prompt] and policy.prompts[0] in BANK.heldout
    assert policy.obs_keys == (["joint_pos"], (1, 4, 4, 3))


def test_remote_handshake_and_server_errors(served):
    server = served(HoldPolicy(), checkpoint="abc")
    with pytest.raises(ValueError, match="mismatch"):
        RemotePolicy(server.url, required_metadata={"checkpoint": "xyz"})

    class Broken(HoldPolicy):
        def act(self, obs, ctx):
            raise RuntimeError("model exploded")

    broken = served(Broken())
    env = _DictObsEnv(num_envs=1, schedule=[(None, 3, False)], pool_size=1)
    # a server failure is the policy's loss, not the run's: the episode ends as a time-out that names the error
    result = evaluate(env, RemotePolicy(broken.url), EvalProtocol(episodes=2))
    assert [e.policy_error for e in result.episodes] == [
        "PolicyError: policy server POST "
        + broken.url
        + "/act answered 500: "
        + '{"error": "RuntimeError: model exploded"}'
    ] * 2
    assert all(e.time_out and not e.success and e.steps == 0 for e in result.episodes)
    assert result.notes["policy_errors"] == 2
    validate_result(result.to_dict())
    # ... until the failures look systematic
    from metasim.bench import PolicyError

    with pytest.raises(PolicyError, match="2 consecutive policy failures"):
        evaluate(env, RemotePolicy(broken.url), EvalProtocol(episodes=5), max_policy_errors=2)
    with pytest.raises(ConnectionError):
        RemotePolicy("http://127.0.0.1:9", retries=0, timeout=2)


def test_manifest_problems_hold_a_result_to_the_suites_frozen_bytes():
    """A suite with an asset manifest refuses a result whose hashed assets or demo file differ from it."""
    from metasim.bench import manifest_problems

    manifest = {
        "hub_revision": "abc123",
        "assets": {
            "roboverse_data/robots/bot/mjcf/bot.xml": {"sha256": "a" * 64, "bytes": 10},
            "roboverse_data/trajs/t/v2/bot_v2.pkl.gz": {"sha256": "b" * 64, "bytes": 20},
        },
    }
    suite = BenchmarkSuite(name="pinned", splits={"core": ("t",)}, simulator="fake", manifest=manifest)
    result = _result("t", 1, 1)
    result.provenance = {
        "assets": {"bot": {"asset": {"path": "roboverse_data/robots/bot/mjcf/bot.xml", "sha256": "a" * 64}}},
        "hub": {"repos": ["x"], "revision": "abc123"},
    }
    result.notes["demo_file"] = {"path": "roboverse_data/trajs/t/v2/bot_v2.pkl.gz", "sha256": "b" * 64, "bytes": 20}
    assert manifest_problems(result, suite) == []
    # an unphysical start recorded by the evaluator is refused by the submission gate, whatever else is right
    from metasim.bench import submission_problems

    result.notes["instance_problems"] = ["instance 0: bot.j0=1.500 outside [0.000, 1.000]"]
    assert any("1 instance(s) start outside the robot's joint limits" in p for p in submission_problems(result, suite))
    result.notes.pop("instance_problems")
    assert not any("joint limits" in p for p in submission_problems(result, suite))
    result.notes["demo_file"]["sha256"] = "c" * 64
    assert manifest_problems(result, suite) == [
        "roboverse_data/trajs/t/v2/bot_v2.pkl.gz: sha256 cccccccccccc differs from the manifest's bbbbbbbbbbbb"
    ]
    result.notes.pop("demo_file")
    assert "was not recorded" in manifest_problems(result, suite)[0]
    result.provenance["assets"]["bot"]["asset"]["path"] = "roboverse_data/robots/other/x.xml"
    assert any("not in the suite's asset manifest" in p for p in manifest_problems(result, suite))
    result.provenance["hub"]["revision"] = "main"
    assert any("the suite pins 'abc123'" in p for p in manifest_problems(result, suite))
    assert manifest_problems(result, BenchmarkSuite(name="free", splits={"core": ("t",)})) == []


def test_hub_revision_is_pinnable_and_reaches_every_download(monkeypatch):
    from types import SimpleNamespace

    import metasim.utils.hf_util as hf_util

    seen = []
    listed = []
    monkeypatch.setattr(hf_util, "hf_hub_download", lambda **kw: seen.append(kw))

    def list_repo_tree(repo_id, **kw):
        listed.append(kw)
        return [SimpleNamespace(path="trajs/t/v2/bot_v2.pkl.gz", size=3)]

    monkeypatch.setattr(hf_util.hf_api, "list_repo_tree", list_repo_tree)
    monkeypatch.setattr(hf_util, "HUB_REVISION", None)
    assert hf_util._revision_kwargs(hf_util.REPO_ID) == {}
    hf_util.set_hub_revision("deadbeef")
    assert hf_util.hub_revision() == "deadbeef" and hf_util._revision_kwargs(hf_util.REPO_ID) == {
        "revision": "deadbeef"
    }
    assert hf_util._revision_kwargs("SomaStacksOrg/roboverse_data") == {}, (
        "a commit of REPO_ID does not exist in a mirror"
    )
    assert hf_util._download_tree("trajs/t/v2") is True
    assert listed and all(kw.get("revision") == "deadbeef" for kw in listed)
    assert seen and all(kw.get("revision") == "deadbeef" for kw in seen)
    hf_util.set_hub_revision(None)
    assert hf_util.hub_revision() is None
    assert hf_util._download_tree("trajs/t/v2") is True
    assert "revision" not in seen[-1] and "revision" not in listed[-1]


def test_served_policy_reports_usage_on_the_wire_and_requires_its_token():
    """`/act` carries the usage counters as deltas; a server with a token answers 401 without it."""
    import urllib.error

    from metasim.bench import PolicyServer

    class Counting(HoldPolicy):
        def __init__(self):
            self.calls = 0

        def act(self, obs, ctx):
            self.calls += 1
            return super().act(obs, ctx)

        def usage(self):
            return {"llm_calls": self.calls, "llm_tokens": 10 * self.calls, "ignored": 5}

    server = PolicyServer(Counting(), port=0, token="s3cret")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert server.metadata["features"] == ["usage", "auth"]
        with pytest.raises(RuntimeError, match="401"):
            RemotePolicy(server.url, retries=0, token=None)
        env = _DictObsEnv(num_envs=1, schedule=[(None, 3, False)], pool_size=1)
        policy = RemotePolicy(server.url, token="s3cret")
        result = evaluate(env, policy, EvalProtocol(episodes=2), task_name="t")
        assert policy.usage() == {"llm_calls": 6, "llm_tokens": 60}, "deltas summed over the run; unknown keys dropped"
        assert result.policy["usage"] == {"llm_calls": 6, "llm_tokens": 60}
        assert result.policy["usage_source"] == "self-reported"
        with pytest.raises(urllib.error.HTTPError, match="401"):
            urllib.request.urlopen(server.url + "/metadata", timeout=5)
    finally:
        server.shutdown()
        thread.join(timeout=5)


def test_observation_codec_roundtrip_and_key_filter():
    obs = {
        "robots": {"bot": {"joint_pos": torch.ones(2, 3), "name": "skip me"}},
        "cameras": {"front": {"rgb": np.zeros((2, 2, 2, 3), dtype=np.uint8), "depth": torch.zeros(2, 2, 2)}},
        "step": 4,
        "none": None,
    }
    flat = flatten_observation(obs)
    assert sorted(flat) == ["obs/cameras/front/depth", "obs/cameras/front/rgb", "obs/robots/bot/joint_pos", "obs/step"]
    tree = unflatten_observation(flat)
    assert torch.equal(tree.robots.bot.joint_pos, torch.ones(2, 3)) and tree.cameras["front"].rgb.dtype == torch.uint8
    only = flatten_observation(obs, keys=("robots", "cameras/front/rgb"))
    assert sorted(only) == ["obs/cameras/front/rgb", "obs/robots/bot/joint_pos"]


def test_actions_to_array_orders_dict_actions_by_joint():
    env = _ScriptedEnv(num_envs=2, schedule=[(None, 2, False)])
    from metasim.bench import build_context

    ctx = build_context(env, EvalProtocol())
    arr = actions_to_array([{"bot": {"dof_pos_target": {"j1": 1.5, "j0": -0.5}}}, {"bot": {"dof_pos_target": {}}}], ctx)
    assert arr.tolist() == [[-0.5, 1.5], [0.5, 1.0]]


def test_suite_report_refuses_mixed_policies_and_rejects_other_protocols():
    with pytest.raises(ValueError, match="several policies"):
        suite_report(SUITE, [_result("a", 1, 1, policy="replay"), _result("b", 0, 1, policy="hold")])
    only = suite_report(
        SUITE, [_result("a", 1, 1, policy="replay"), _result("a", 0, 1, policy="hold")], policy="replay"
    )
    assert only["policy"] == "replay" and only["splits"]["core"]["tasks"][0]["successes"] == 1
    other = _result("a", 10, 10, protocol=EvalProtocol(episodes=10, success_rule="final"))
    report = suite_report(SUITE, [other, _result("b", 1, 1)], split="core")
    rows = {r["task"]: r for r in report["splits"]["core"]["tasks"]}
    assert rows["a"]["status"] == "missing" and not report["splits"]["core"]["complete"]
    assert report["rejected"][0]["task"] == "a" and any("success_rule" in m for m in report["rejected"][0]["mismatch"])
    assert "protocol differs" in suite_table(report)
    # episode count and seed may differ (smoke runs still count)
    smoke = _result("a", 1, 2, protocol=EvalProtocol(episodes=2, seed=5, demo_budget_factor=3.0))
    assert suite_report(SUITE, [smoke], split="core")["splits"]["core"]["tasks"][0]["status"] == "scored"


def test_suite_discovery_retries_after_a_failed_import(monkeypatch, tmp_path):
    pkg = tmp_path / "flaky_suites_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise RuntimeError('broken on first import')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("METASIM_SUITE_PACKAGES", "flaky_suites_pkg")
    suite_mod._reset_registry_for_tests()
    try:
        with pytest.raises(RuntimeError, match="broken"):
            suite_mod.list_suites()
        (pkg / "__init__.py").write_text(
            "from metasim.bench import BenchmarkSuite, register_suite\n"
            "register_suite(BenchmarkSuite(name='flaky', splits={'core': ('x',)}))\n"
        )
        import sys

        sys.modules.pop("flaky_suites_pkg", None)
        assert "flaky" in suite_mod.list_suites()
    finally:
        suite_mod._reset_registry_for_tests()


def test_remote_chunks_are_finished_per_env_across_staggered_resets(served):
    policy = _ChunkPolicy()
    server = served(policy)
    # env 0's episode lasts 7 steps, env 1's 2 steps (it resets mid-chunk, twice)
    env = _DictObsEnv(num_envs=2, schedule=[(None, 7, False), (None, 2, False)], pool_size=2)
    evaluate(env, RemotePolicy(server.url), EvalProtocol(episodes=4), task_name="t")
    env0 = [round(float(a[0, 0] - 0.5), 4) for a in env.actions[:7]]
    assert env0 == [0.0, 0.01, 0.02, 0.0, 0.01, 0.02, 0.0]  # exactly as with num_envs=1


def test_server_rejects_bad_lengths_and_survives_a_stalled_client(served):
    import http.client
    import socket

    server = served(HoldPolicy())
    for headers, code in (({"Content-Length": "-1"}, 413), ({}, 411)):
        conn = http.client.HTTPConnection(server.host, server.port, timeout=5)
        conn.putrequest("POST", "/act")
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        assert conn.getresponse().status == code
        conn.close()
    stalled = socket.create_connection((server.host, server.port))
    stalled.sendall(b"POST /act HTTP/1.1\r\nContent-Length: 100\r\n\r\npartial")
    try:
        assert RemotePolicy(server.url, timeout=5, retries=0).metadata["name"] == "hold"
    finally:
        stalled.close()


def test_remote_posts_are_not_replayed_after_a_mid_request_failure(served, monkeypatch):
    import urllib.error

    server = served(HoldPolicy())
    client = RemotePolicy(server.url, retries=3, retry_wait_s=0)
    calls = []

    def flaky_open(req, timeout=None):
        calls.append(req.get_method())
        raise urllib.error.URLError(TimeoutError("read timed out"))

    monkeypatch.setattr(client._opener, "open", flaky_open)
    with pytest.raises(ConnectionError, match="mid-request"):
        client._request("POST", "/act", b"x")
    assert calls == ["POST"]
    calls.clear()
    with pytest.raises(ConnectionError, match="unreachable"):
        client._request("GET", "/metadata")
    assert calls == ["GET"] * 4


def test_observation_codec_refuses_what_it_cannot_carry():
    with pytest.raises(ValueError, match="list"):
        flatten_observation({"a": [torch.ones(1)]})
    assert flatten_observation({"body_names": ["a", "b"], "q": torch.ones(1)}).keys() == {"obs/q"}
    with pytest.raises(ValueError, match="'/'"):
        flatten_observation({"a/b": torch.ones(1)})
    with pytest.raises(ValueError, match="numeric"):
        flatten_observation({"names": np.asarray(["x", "y"])})
    flat = flatten_observation({"h": torch.ones(2, dtype=torch.bfloat16)})
    assert flat["obs/h"].dtype == np.float32


def test_results_leave_unset_prompts_out_of_the_file():
    result = _result("a", 1, 2)
    assert all("prompt" not in e and "prompt_variant" not in e for e in result.to_dict()["episodes"])


def test_context_instruction_is_withheld_under_a_paraphrase_split():
    from metasim.bench import build_context

    env = _ScriptedEnv(num_envs=1, schedule=[(None, 2, False)])
    env.prompt_bank = BANK
    assert build_context(env, EvalProtocol()).instruction == "do the thing"
    assert build_context(env, EvalProtocol(prompt_split="heldout")).instruction is None


def test_observation_codec_carries_a_real_tensor_state():
    from metasim.types import CameraState, RobotState, TensorState

    robot = RobotState(
        root_state=torch.zeros(2, 13),
        body_names=["link0", "link1"],
        body_state=torch.zeros(2, 2, 13),
        joint_pos=torch.ones(2, 9),
        joint_vel=torch.zeros(2, 9),
        joint_pos_target=torch.ones(2, 9),
        joint_vel_target=None,
        joint_effort_target=torch.zeros(2, 9),
    )
    camera = CameraState(
        rgb=torch.zeros(2, 4, 4, 3, dtype=torch.uint8),
        depth=None,
        instance_id_seg=torch.zeros(2, 4, 4, dtype=torch.int32),
        instance_id_seg_id2label={1: "cube"},
    )
    state = TensorState(objects={}, robots={"franka": robot}, cameras={"front": camera})
    tree = unflatten_observation(flatten_observation(state))
    assert torch.equal(tree.robots["franka"].joint_pos, torch.ones(2, 9))
    assert tree.cameras["front"].rgb.shape == (2, 4, 4, 3) and "body_names" not in tree.robots["franka"]


def test_suite_report_refuses_pooling_several_robots_into_one_task_row():
    """An unpinned task collects every robot's results; two robots in one row would be a wrong number."""
    suite = BenchmarkSuite(name="s", splits={"core": ("t",)}, protocol=EvalProtocol(episodes=2))
    franka = _result("t", 2, 2, robots=["franka"], protocol=EvalProtocol(episodes=2))
    yam = _result("t", 0, 2, robots=["yam"], protocol=EvalProtocol(episodes=2))
    assert suite_report(suite, [franka])["splits"]["core"]["tasks"][0]["success_rate"] == 1.0
    with pytest.raises(ValueError, match="several robots"):
        suite_report(suite, [franka, yam])


def test_a_task_cannot_be_both_pinned_and_unpinned_across_splits():
    with pytest.raises(ValueError, match="belongs to one split"):
        BenchmarkSuite(name="s", splits={"core": ("t",), "heldout": (SuiteTask("t", robots=("franka",)),)})
    BenchmarkSuite(
        name="ok", splits={"a": (SuiteTask("t", robots=("franka",)),), "b": (SuiteTask("t", robots=("yam",)),)}
    )


def test_per_task_instances_override_sets_its_own_episode_count_and_bad_overrides_fail_at_registration():
    suite = BenchmarkSuite(
        name="s",
        splits={"core": (SuiteTask("t", protocol={"instances": (0, 1, 2)}),)},
        protocol=EvalProtocol(episodes=10),
    )
    protocol = suite.protocol_for(suite.entries("core")[0][1])
    assert protocol.instances == (0, 1, 2) and protocol.episodes == 3
    with pytest.raises(ValueError, match="core/t protocol"):
        BenchmarkSuite(
            name="bad",
            splits={"core": (SuiteTask("t", protocol={"instances": (0, 1), "episodes": 5}),)},
            protocol=EvalProtocol(episodes=10),
        )


def test_remote_names_the_server_when_a_200_answer_is_not_an_action_array(served, monkeypatch):
    server = served(HoldPolicy())
    policy = RemotePolicy(server.url)
    env = _DictObsEnv(num_envs=1, schedule=[(1, 2, False)], pool_size=1)
    for reply in ({"error": "boom"}, [1, 2, 3], {"actions": "nope"}):
        monkeypatch.setattr(policy, "_request", lambda *a, _r=reply, **k: _r)
        result = evaluate(env, policy, EvalProtocol(episodes=1), task_name="t")
        assert "policy server" in result.episodes[0].policy_error and result.episodes[0].time_out

    class _Raw:
        def read(self):
            return b"<html>not json</html>"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.undo()
    monkeypatch.setattr(policy._opener, "open", lambda *a, **k: _Raw())
    with pytest.raises(RuntimeError, match="non-JSON"):
        policy._request("GET", "/metadata")


def test_conformance_passes_a_protocol_server_and_names_what_a_bad_one_gets_wrong():
    """`bench conformance` exercises metadata, reset, act (chunks too), partial reset and malformed input; no simulator."""
    import http.server
    import json as _json

    from metasim.bench import conformance

    class Chunky:
        name = "chunky"
        family = "il"

        def reset(self, env_ids, instances, ctx):
            pass

        def act(self, obs, ctx):
            return torch.zeros(ctx.num_envs, 4, ctx.action_dim) + 3.0  # a chunk of 4, outside the [-1, 1] box

    for policy, horizon in ((HoldPolicy(), None), (Chunky(), 4)):
        server = PolicyServer(policy, port=0, metadata={"checkpoint": "none"})
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            report = conformance(server.url, num_envs=3, action_dim=5)
        finally:
            server.shutdown()
        rows = {r.check: r for r in report.rows}
        assert report.ok, report.table()
        assert set(rows) == {
            "metadata",
            "reset",
            "act",
            "action box",
            "determinism",
            "latency",
            "partial reset",
            "malformed act",
            "unknown path",
        }
        assert "3 envs, 5 joints" in rows["reset"].detail
        if horizon:
            assert f"horizon {horizon}" in rows["act"].detail and "leave the box" in rows["action box"].detail
        else:
            assert rows["act"].detail == "shape (3, 5)" and "inside" in rows["action box"].detail
        assert "400" in rows["malformed act"].detail, "an undecodable body is the client's fault, not a server error"
        assert report.to_dict()["metadata"]["checkpoint"] == "none" and "verdict: pass" in report.table()

    class WrongProtocol(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            body = _json.dumps({"protocol": "something/else", "name": "x"}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), WrongProtocol)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        report = conformance(f"http://127.0.0.1:{httpd.server_address[1]}")
    finally:
        httpd.shutdown()
    assert not report.ok and [r.check for r in report.rows] == ["metadata"]
    assert "something/else" in report.rows[0].detail and "verdict: FAIL" in report.table()
    unreachable = conformance("http://127.0.0.1:9", timeout=2)
    assert not unreachable.ok and "unreachable" in unreachable.rows[0].detail


def test_conformance_uses_a_robot_config_action_box():
    from types import SimpleNamespace

    from metasim.bench.remote import synthetic_context, synthetic_observation

    cfg = SimpleNamespace(
        name="toy",
        actuators={"j1": None, "j0": None, "f": None},
        joint_limits={"j0": (-1.0, 2.0), "j1": (-3.0, 3.0), "f": (0.0, 0.04)},
        default_joint_positions={"j0": 0.5, "j1": 0.0, "f": 0.04},
    )
    ctx = synthetic_context(num_envs=2, robot_cfg=cfg)
    assert ctx.action_joint_names == {"toy": ["f", "j0", "j1"]} and ctx.action_dim == 3
    assert ctx.action_low.tolist() == [0.0, -1.0, -3.0]
    assert ctx.default_action.tolist() == pytest.approx([0.04, 0.5, 0.0])
    obs = synthetic_observation(ctx)
    assert obs["obs/robots/toy/joint_pos"].shape == (2, 3) and obs["obs/cameras/front/rgb"].shape == (2, 64, 64, 3)


# ----------------------------------------------------------------------------------------------
# every bench CLI entry, end to end through main(), on fabricated result files (no simulator)
# ----------------------------------------------------------------------------------------------


def _write_results(tmp_path):
    import json as _json

    files = []
    for name, task, succ, policy in (("a_p", "a", 9, "p"), ("b_p", "b", 1, "p"), ("c_q", "c", 3, "q")):
        path = tmp_path / f"{name}.json"
        path.write_text(_json.dumps(_result(task, succ, 10 if task != "c" else 5, policy=policy).to_dict()))
        files.append(str(path))
    return files


def test_cli_access_list_and_suite_list(monkeypatch, capsys):
    import json as _json

    import metasim.__main__ as cli
    from metasim.bench import suite as suite_mod
    from metasim.task import registry

    assert cli.main(["bench", "access"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| name | observation |") and "| privileged |" in out and "| visual |" in out

    monkeypatch.setattr(registry, "list_tasks", lambda: ["pick_cube", "push_cube", "walk"])
    assert cli.main(["bench", "list", "--json", "--filter", "cube"]) == 0
    data = _json.loads(capsys.readouterr().out)
    assert data == {"count": 2, "tasks": ["pick_cube", "push_cube"]}
    assert cli.main(["bench", "list"]) == 0
    assert capsys.readouterr().out.splitlines() == ["pick_cube", "push_cube", "walk"]

    monkeypatch.setattr(suite_mod, "list_suites", lambda: ["toy"])
    monkeypatch.setattr(suite_mod, "get_suite", lambda name: SUITE)
    import metasim.bench as bench

    monkeypatch.setattr(bench, "list_suites", lambda: ["toy"])
    monkeypatch.setattr(bench, "get_suite", lambda name: SUITE)
    assert cli.main(["bench", "suite", "list", "--json"]) == 0
    listed = _json.loads(capsys.readouterr().out)
    assert listed[0]["name"] == "toy" and listed[0]["splits"] == {"core": ["a", "b"], "heldout": ["c"]}
    assert listed[0]["protocol"]["episodes"] == 10
    assert cli.main(["bench", "suite", "list"]) == 0
    assert "toy  [fake]  core (2), heldout (1)" in capsys.readouterr().out


def test_cli_summarize_matrix_validate_on_result_files(tmp_path, capsys):
    import metasim.__main__ as cli

    files = _write_results(tmp_path)
    assert cli.main(["bench", "summarize", *files]) == 0
    out = capsys.readouterr().out
    assert out.startswith("|") and "| a |" in out and "| c |" in out, out

    assert cli.main(["bench", "matrix", str(tmp_path)]) == 0, "a directory is walked for result files"
    out = capsys.readouterr().out
    assert "| p |" in out and "| q |" in out, out

    broken = tmp_path / "broken.json"
    broken.write_text('{"task": "x"}')
    assert cli.main(["bench", "validate", files[0], str(broken)]) == 1
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("ok    ") and out.splitlines()[1].startswith("FAIL  ")
    assert cli.main(["bench", "validate", files[0]]) == 0

    assert cli.main(["bench", "summarize", str(tmp_path / "nothing_here")]) == 1
    assert "no result files found" in capsys.readouterr().err


def test_cli_suite_report_scores_files_against_a_suite(monkeypatch, tmp_path, capsys):
    import json as _json

    import metasim.__main__ as cli
    import metasim.bench as bench

    monkeypatch.setattr(bench, "get_suite", lambda name: SUITE)
    files = _write_results(tmp_path)
    # the heldout task c is scored by policy q only: with --policy p the heldout split is incomplete -> exit 1
    assert cli.main(["bench", "suite", "report", "--suite", "toy", "--policy", "p", *files]) == 1
    table = capsys.readouterr().out
    assert "### core" in table and "core: task-macro 0.500" in table, table  # a 0.9, b 0.1 -> macro 0.5
    assert "heldout: INCOMPLETE" in table
    out = tmp_path / "report"
    code = cli.main(["bench", "suite", "report", "--suite", "toy", "--policy", "q", "--out-dir", str(out), *files])
    report = _json.loads((out / "suite.json").read_text())
    assert (out / "suite.md").exists() and set(report["splits"]) == {"core", "heldout"}
    assert code == 1 and report["splits"]["heldout"]["complete"] and not report["splits"]["core"]["complete"]
    with pytest.raises(SystemExit, match="several policies"):
        cli.main(["bench", "suite", "report", "--suite", "toy", *files])


def test_cli_conformance_exits_on_the_verdict(capsys):
    import metasim.__main__ as cli

    server = PolicyServer(HoldPolicy(), port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert cli.main(["bench", "conformance", "--policy-url", server.url, "--num-envs", "1"]) == 0
        out = capsys.readouterr().out
        assert "verdict: pass" in out and "1 envs, 7 joints" in out
    finally:
        server.shutdown()
    assert cli.main(["bench", "conformance", "--policy-url", "http://127.0.0.1:9", "--timeout", "1"]) == 1
    assert "unreachable" in capsys.readouterr().out


def test_cli_suite_run_writes_one_result_per_task_and_reports_a_broken_one(monkeypatch, tmp_path, capsys):
    """`bench suite run` (in-process path): a result file per task, the suite report, errors.json, exit 1 when a task breaks."""
    import json as _json

    import metasim.__main__ as cli
    import metasim.bench as bench

    class _Env:
        def __init__(self, task):
            self.task = task
            self.scenario = SimpleNamespace(robots=[SimpleNamespace(name="bot")], simulator="fake")

        def close(self):
            pass

    def fake_make_env(task, **kwargs):
        if task == "c":
            raise RuntimeError("asset missing for c")
        return _Env(task)

    def fake_evaluate(
        env, policy, protocol, policy_info=None, on_episode=None, task_name=None, on_observation=None, **_kw
    ):
        return _result(task_name, 2, protocol.episodes, policy=policy.name, protocol=protocol)

    monkeypatch.setattr(bench, "get_suite", lambda name: SUITE)
    monkeypatch.setattr(bench, "evaluate", fake_evaluate)
    monkeypatch.setattr(cli, "_make_env", fake_make_env)
    monkeypatch.setattr(cli, "_make_policy", lambda args: (HoldPolicy(), {}))
    out = tmp_path / "suite"
    code = cli.main([
        "bench",
        "suite",
        "run",
        "--suite",
        "toy",
        "--policy",
        "hold",
        "--out-dir",
        str(out),
        "--episodes",
        "3",
        "--isolate",
        "never",
    ])
    assert code == 1, "a task that cannot be built fails the run"
    files = sorted(p.name for p in out.glob("*.json"))
    assert files == ["core__a__bot__hold.json", "core__b__bot__hold.json", "errors.json", "suite.json"], files
    assert _json.loads((out / "errors.json").read_text()) == [
        {"split": "heldout", "task": "c", "error": "RuntimeError: asset missing for c"}
    ]
    saved = _json.loads((out / "core__a__bot__hold.json").read_text())
    assert saved["notes"]["suite"] == {"name": "toy", "split": "core"} and saved["protocol"]["episodes"] == 3
    report = _json.loads((out / "suite.json").read_text())
    assert report["splits"]["core"]["complete"] and not report["splits"]["heldout"]["complete"]
    err = capsys.readouterr().err
    assert "=== toy/core: a" in err and "c: ERROR RuntimeError: asset missing for c" in err

    monkeypatch.setattr(cli, "_make_env", lambda task, **kw: _Env(task))
    assert (
        cli.main([
            "bench",
            "suite",
            "run",
            "--suite",
            "toy",
            "--policy",
            "hold",
            "--out-dir",
            str(out),
            "--isolate",
            "never",
        ])
        == 0
    )
    assert not (out / "errors.json").exists() or _json.loads((out / "errors.json").read_text()) == [], (
        "a clean run leaves no stale errors"
    )


def test_cli_record_drives_the_recorder_and_prints_what_was_kept(monkeypatch, tmp_path, capsys):
    """`bench record` builds the env, hands the policy and provenance to record_demos and reports the summary."""
    import metasim.__main__ as cli
    import metasim.bench.record as record_mod

    class _Env:
        scenario = SimpleNamespace(robots=[SimpleNamespace(name="bot")], simulator="fake")
        closed = False

        def close(self):
            self.closed = True

    env = _Env()
    calls = {}

    def fake_record(env_, policy, protocol, *, out, success_only, task_name, on_episode, policy_info):
        calls.update(policy=policy.name, out=out, success_only=success_only, task=task_name, info=policy_info)
        result = _result(task_name, 3, protocol.episodes, policy=policy.name, protocol=protocol)
        return result, {"robot": "bot", "kept": 3, "dropped": protocol.episodes - 3, "path": out}

    monkeypatch.setattr(record_mod, "record_demos", fake_record)
    monkeypatch.setattr(cli, "_make_env", lambda *a, **k: env)
    monkeypatch.setattr(cli, "_make_policy", lambda args: (HoldPolicy(), {"spec": "hold"}))
    monkeypatch.setattr(cli, "_apply_demos_override", lambda env, demos: None)
    out = str(tmp_path / "demos.pkl.gz")
    code = cli.main([
        "bench",
        "record",
        "--task",
        "t",
        "--sim",
        "mujoco",
        "--policy",
        "hold",
        "--episodes",
        "4",
        "--out",
        out,
    ])
    assert code == 0 and env.closed
    assert calls == {"policy": "hold", "out": out, "success_only": True, "task": "t", "info": {"spec": "hold"}}
    line = capsys.readouterr().out
    assert line.startswith("t [bot @ mujoco] hold:") and "kept 3 demo(s), dropped 1" in line, line
    assert (
        cli.main([
            "bench",
            "record",
            "--task",
            "t",
            "--sim",
            "mujoco",
            "--policy",
            "hold",
            "--episodes",
            "4",
            "--out",
            out,
            "--keep-failures",
        ])
        == 0
    )
    assert calls["success_only"] is False


def test_submission_gate_holds_a_result_to_the_suites_instance_set():
    from metasim.bench import SuiteTask, submission_problems

    pinned = BenchmarkSuite(
        name="pinned",
        splits={"core": (SuiteTask("t", demos="roboverse_pack/suites/instances/pinned/t/bot_v2.json.gz"), "u")},
        simulator="fake",
    )
    result = _result("t", 1, 1)
    result.notes["demos"] = {"path": "roboverse_pack/suites/instances/pinned/t/bot_v2.json.gz", "sha256": "a" * 64}
    assert not any("instance set" in p or "--demos override" in p for p in submission_problems(result, pinned))
    result.notes["demos"]["path"] = "scratch/my_demos/bot_v2.pkl.gz"
    assert any("the suite scores 't' on its instance set" in p for p in submission_problems(result, pinned))
    result.notes.pop("demos")
    assert any("scored on the task's own demos; the suite scores 't'" in p for p in submission_problems(result, pinned))
    other = _result("u", 1, 1)
    other.notes["demos"] = {"path": "scratch/x/bot_v2.pkl.gz", "sha256": "a" * 64}
    assert any("--demos override" in p for p in submission_problems(other, pinned))


def test_gzip_json_is_a_trajectory_format(tmp_path):
    """The repository's instance sets are gzip JSON: readable, pickle-free, and resolved like any other demo file."""
    from metasim.utils.demo_util import load_traj_file, save_traj_file
    from metasim.utils.demo_util.demo_util import _resolve_traj_file
    from metasim.utils.demo_util.loader import TRAJ_SUFFIXES

    assert ".json.gz" in TRAJ_SUFFIXES
    data = {
        "bot": [
            {
                "init_state": {"bot": {"pos": [0.0, 0.0, 0.0], "rot": [1.0, 0.0, 0.0, 0.0], "dof_pos": {"j0": 0.5}}},
                "actions": [{"bot": {"dof_pos_target": {"j0": 0.6}}}],
                "states": None,
            }
        ]
    }
    folder = tmp_path / "v2"
    folder.mkdir()
    save_traj_file(data, str(folder / "bot_v2.json.gz"))
    assert load_traj_file(str(folder / "bot_v2.json.gz")) == data
    assert _resolve_traj_file(str(folder), "bot") == str(folder / "bot_v2.json.gz")
    assert (folder / "bot_v2.json.gz").read_bytes()[:2] == b"\x1f\x8b", "gzip, not a pickle"


def test_submission_gate_checks_the_set_hash_the_batch_size_and_preset_tiers(tmp_path, monkeypatch):
    """A row that claims the suite's instance set must carry its pool hash; batches and renamed presets are refused."""
    import json

    from metasim.bench import ACCESS_PROFILES, SuiteTask, instance_set_hash, submission_problems

    demos = "roboverse_pack/suites/instances/pinned/t/bot_v2.json.gz"
    pinned = BenchmarkSuite(name="pinned", splits={"core": (SuiteTask("t", demos=demos),)}, simulator="fake")
    monkeypatch.chdir(tmp_path)  # sidecars are repository-relative, like every asset path
    assert instance_set_hash(demos) is None, "no sidecar, nothing to compare against"
    sidecar = tmp_path / (demos + ".json")
    sidecar.parent.mkdir(parents=True)
    sidecar.write_text(json.dumps({"count": 1, "instance_pool_hash": "a" * 64}))
    assert instance_set_hash(demos) == "a" * 64
    result = _result("t", 1, 1)
    result.notes["demos"] = {"path": demos, "sha256": "b" * 64}
    result.notes["instance_pool_hash"] = "a" * 64
    assert not any("did not run on the set" in p for p in submission_problems(result, pinned))
    result.notes["instance_pool_hash"] = "c" * 64
    assert any("the episodes did not run on the set" in p for p in submission_problems(result, pinned))
    result.notes["instance_pool_hash"] = "a" * 64
    result.num_envs = 4
    assert any(
        "num_envs=4" in p and "official protocol is num_envs=1" in p for p in submission_problems(result, pinned)
    )
    result.num_envs = 1
    visual = ACCESS_PROFILES["visual"].to_dict()
    result.protocol["access"] = visual
    assert not any("differs from that preset" in p for p in submission_problems(result, pinned))
    result.protocol["access"] = {**visual, "observation": "privileged"}  # a "visual" tier that sees everything
    assert any("named 'visual' but differs from that preset" in p for p in submission_problems(result, pinned))


def test_files_shipped_inside_an_installed_package_resolve_from_any_directory(tmp_path, monkeypatch):
    """A `roboverse_pack/...` path is found next to the installed package when the working directory lacks it."""

    from metasim.utils import hf_util
    from metasim.utils.demo_util.demo_util import _resolve_traj_file
    from metasim.utils.trajectory import _resolve_dir, resolve_demo_file

    site = tmp_path / "site"
    pkg = site / "fake_content_pack" / "suites" / "instances" / "s" / "t"
    pkg.mkdir(parents=True)
    (site / "fake_content_pack" / "__init__.py").write_text("")
    (pkg / "bot_v2.json.gz").write_bytes(b"\x1f\x8b")
    monkeypatch.syspath_prepend(str(site))
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    rel = "fake_content_pack/suites/instances/s/t/bot_v2.json.gz"
    assert hf_util.shipped_path(rel) == str(pkg / "bot_v2.json.gz")
    assert hf_util.shipped_path("fake_content_pack/suites/instances/s/t") == str(pkg)
    assert hf_util.shipped_path("roboverse_data/robots/x.xml") is None, "the Hub store is not a package"
    assert hf_util.shipped_path("no_such_package/x") is None and hf_util.shipped_path("/abs/path") is None
    configured, found = resolve_demo_file(rel, [])
    assert configured == rel and found == pkg / "bot_v2.json.gz", "the configured string stays repository-relative"
    assert _resolve_dir("fake_content_pack/suites/instances/s/t") == pkg
    assert _resolve_traj_file("fake_content_pack/suites/instances/s/t", "bot") == str(pkg / "bot_v2.json.gz")
    # the Hub is never asked for a shipped file
    monkeypatch.setattr(hf_util, "_find_data_repo", lambda *a, **k: pytest.fail("the Hub was asked for a shipped file"))
    hf_util.check_and_download_single(rel)
