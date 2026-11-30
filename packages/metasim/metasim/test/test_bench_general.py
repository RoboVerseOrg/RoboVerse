"""``metasim.bench``: the protocol rules, the result schema and the evaluator loop, without a simulator.

The evaluator is driven here by a scripted fake env whose per-step success / termination schedule is
known, in both reset styles (``auto_reset`` False like ``BaseTaskEnv``, True like ``RLTaskEnv``), so
the counting rules are pinned independently of any backend.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
import torch

from metasim.bench import (
    BenchmarkResult,
    EpisodeResult,
    EvalProtocol,
    HoldPolicy,
    PolicyContext,
    RandomPolicy,
    ReplayPolicy,
    TaskInstance,
    evaluate,
    hash_state,
    load_policy,
    plan_instances,
    summarize,
    validate_result,
    wilson_interval,
)
from metasim.bench.result import SCHEMA, SCHEMA_VERSION

pytestmark = pytest.mark.general


# ----------------------------------------------------------------------------------------------
# protocol
# ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("rule", "hold", "flags", "expected"),
    [
        ("first", 1, [False, True, False], True),
        ("first", 1, [False, False], False),
        ("final", 1, [True, True, False], False),
        ("final", 1, [False, True], True),
        ("held", 3, [True, True, False, True, True, True], True),
        ("held", 3, [True, True, False, True, True], False),
        ("held", 1, [False, True], True),
        ("first", 1, [], False),
    ],
)
def test_episode_success_rules(rule, hold, flags, expected):
    assert EvalProtocol(success_rule=rule, hold_steps=hold).episode_success(flags) is expected


def test_protocol_validation_and_roundtrip():
    with pytest.raises(ValueError, match="success_rule"):
        EvalProtocol(success_rule="sometimes")
    with pytest.raises(ValueError, match="hold_steps"):
        EvalProtocol(hold_steps=0)
    with pytest.raises(ValueError, match="episodes"):
        EvalProtocol(episodes=0)
    with pytest.raises(ValueError, match="disagrees"):
        EvalProtocol(episodes=3, instances=(0, 1))
    p = EvalProtocol(instances=[2, 0], seed=7, success_rule="held", hold_steps=4)
    assert p.episodes == 2 and p.instances == (2, 0)
    assert EvalProtocol.from_dict(json.loads(json.dumps(p.to_dict()))) == p


# ----------------------------------------------------------------------------------------------
# instances
# ----------------------------------------------------------------------------------------------
def _state(x: float) -> dict:
    return {"objects": {"cube": {"pos": torch.tensor([x, 0.0, 0.0]), "rot": torch.tensor([1.0, 0, 0, 0])}}}


def test_hash_state_is_content_addressed_and_device_free():
    a = hash_state(_state(0.1))
    assert a == hash_state({"objects": {"cube": {"rot": [1.0, 0, 0, 0], "pos": [0.1, 0.0, 0.0]}}})
    assert a != hash_state(_state(0.2))
    assert hash_state(_state(0.1)) == hash_state({
        "objects": {"cube": {"pos": torch.tensor([0.1, 0, 0], dtype=torch.float64), "rot": [1, 0, 0, 0]}}
    })


def test_plan_instances_cycles_pool_and_seeds_per_episode():
    pool = [TaskInstance(index=i, seed=0, state=_state(i), state_hash=hash_state(_state(i))) for i in range(2)]
    plan = plan_instances(pool, EvalProtocol(episodes=5, seed=10))
    assert [p.index for p in plan] == [0, 1, 0, 1, 0]
    assert [p.seed for p in plan] == [10, 11, 12, 13, 14]
    # the draw does not depend on the seed: no seed can start the cycle on the easy instances
    assert [p.index for p in plan_instances(pool, EvalProtocol(episodes=3, seed=11))] == [0, 1, 0]
    assert [p.seed for p in plan_instances(pool, EvalProtocol(episodes=3, seed=11))] == [11, 12, 13]
    # a protocol read back from a result of an older revision can be compared but not run
    old = EvalProtocol.from_dict({"success_rule": "first", "episodes": 2})
    assert old.revision == 1
    with pytest.raises(ValueError, match="revision 1 cannot be run"):
        plan_instances(pool, old)
    assert plan[0].instance_id.startswith("0:10:") and plan[2].instance_id.startswith("0:12:")
    explicit = plan_instances(pool, EvalProtocol(instances=(1, 1)))
    assert [p.index for p in explicit] == [1, 1]
    with pytest.raises(ValueError, match="outside the pool"):
        plan_instances(pool, EvalProtocol(instances=(5,)))
    with pytest.raises(ValueError, match="no instance pool"):
        plan_instances([], EvalProtocol(instances=(0,)))
    seed_only = plan_instances([], EvalProtocol(episodes=2, seed=3))
    assert [(p.index, p.seed, p.state) for p in seed_only] == [(0, 3, None), (1, 4, None)]
    assert seed_only[0].instance_id == "0:3:default"


# ----------------------------------------------------------------------------------------------
# result
# ----------------------------------------------------------------------------------------------
def _episode(i: int, success: bool, steps: int = 10) -> EpisodeResult:
    return EpisodeResult(
        index=i,
        env_id=0,
        instance_index=i,
        instance_id=f"{i}:0:abc",
        seed=i,
        success=success,
        steps=steps,
        terminated=success,
        time_out=not success,
        return_sum=1.5,
    )


def test_wilson_interval_edges():
    assert wilson_interval(0, 0) == (0.0, 0.0)
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0.0) and 0.2 < high < 0.4
    low, high = wilson_interval(10, 10)
    assert high == pytest.approx(1.0) and 0.6 < low < 0.8
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high


def test_result_roundtrip_summary_and_validation(tmp_path):
    r = BenchmarkResult(
        task="t",
        simulator="mujoco",
        robots=["franka"],
        num_envs=2,
        protocol=EvalProtocol(episodes=3).to_dict(),
        policy={"name": "hold", "kind": "HoldPolicy"},
        episodes=[_episode(0, True), _episode(1, False), _episode(2, True, steps=20)],
        provenance={"simulator": "mujoco"},
    )
    s = r.summary
    assert s["episodes"] == 3 and s["successes"] == 2 and s["success_rate"] == pytest.approx(2 / 3)
    assert s["mean_steps"] == pytest.approx(40 / 3) and s["time_outs"] == 1
    path = r.save(tmp_path / "sub" / "r.json")
    data = json.loads(path.read_text())
    assert data["schema"] == SCHEMA and data["schema_version"] == SCHEMA_VERSION and "summary" in data
    back = BenchmarkResult.load(path)
    assert back.episodes == r.episodes and back.policy == r.policy and back.summary == s

    bad = dict(data)
    bad["schema_version"] = 99
    with pytest.raises(ValueError, match="schema_version"):
        validate_result(bad)
    bad = dict(data)
    del bad["protocol"]
    with pytest.raises(ValueError, match="missing"):
        validate_result(bad)
    bad = json.loads(json.dumps(data))
    bad["episodes"][0]["extra"] = 1
    with pytest.raises(ValueError, match="unknown fields"):
        validate_result(bad)


def test_summarize_pools_runs_with_the_same_key():
    proto = EvalProtocol(episodes=2).to_dict()
    mk = lambda eps, policy="hold", sim="mujoco": BenchmarkResult(  # noqa: E731
        task="t", simulator=sim, robots=["franka"], num_envs=1, protocol=proto, policy={"name": policy}, episodes=eps
    )
    table = summarize([
        mk([_episode(0, True), _episode(1, False)]),
        mk([_episode(0, True), _episode(1, True)]),
        mk([_episode(0, False)], policy="random"),
        mk([_episode(0, True)], sim="newton"),
    ])
    rows = [line for line in table.splitlines() if line.startswith("| t ")]
    assert len(rows) == 3
    pooled = next(r for r in rows if "| hold | 2 | 4 |" in r)
    assert "0.750" in pooled


# ----------------------------------------------------------------------------------------------
# evaluator, on a scripted env
# ----------------------------------------------------------------------------------------------
class _Handler:
    def __init__(self, num_envs):
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.scenario = SimpleNamespace(simulator="fake", robots=[], objects=[], sim_params=None, decimation=1)

    def get_action_joint_names(self):
        return {"bot": ["j0", "j1"]}

    def get_states(self, env_ids=None, mode="tensor"):
        return "states"


class _ScriptedEnv:
    """Success at ``success_at`` steps into every episode, episodes end after ``length`` steps.

    ``schedule[instance_index] = (success_at | None, length, terminated_at_end)``.
    """

    auto_reset = False
    success_is_termination = False
    max_episode_steps = 1000
    traj_filepath = None
    task_desc = "do the thing"

    def __init__(self, num_envs, schedule, pool_size=0):
        self.num_envs = num_envs
        self.handler = _Handler(num_envs)
        self.device = torch.device("cpu")
        robot = SimpleNamespace(
            name="bot", joint_limits={"j0": (-1, 1), "j1": (0, 2)}, default_joint_positions={"j0": 0.5, "j1": 1.0}
        )
        self.scenario = SimpleNamespace(simulator="fake", robots=[robot])
        self.schedule = schedule
        self._initial_states = [_state(i) for i in range(pool_size)] if pool_size else None
        self.slot_instance = [None] * num_envs
        self.steps = torch.zeros(num_envs, dtype=torch.int32)
        self.resets: list[tuple[list[int], list | None, int | None]] = []
        self.actions = []

    actions_are_joint_targets = True

    def reset(self, states=None, env_ids=None, seed=None):
        env_ids = list(range(self.num_envs)) if env_ids is None else env_ids
        self.resets.append((list(env_ids), states, seed))
        for k, i in enumerate(env_ids):
            self.steps[i] = 0
            if states is not None:
                # the backends' rule: a full batch is indexed by env id, a partial one by position
                row = states[i] if len(states) == self.num_envs else states[k]
                self.slot_instance[i] = int(row["objects"]["cube"]["pos"][0].item())
            else:
                self.slot_instance[i] = 0
        return ("obs", len(env_ids)), {}  # BaseTaskEnv-style: only the reset rows

    def _observation(self, states):
        return ("obs", self.num_envs)

    def _entry(self, i):
        return self.schedule[self.slot_instance[i] % len(self.schedule)]

    def step(self, actions):
        self.actions.append(actions)
        self.steps += 1
        n = self.num_envs
        success = torch.zeros(n, dtype=torch.bool)
        terminated = torch.zeros(n, dtype=torch.bool)
        time_out = torch.zeros(n, dtype=torch.bool)
        for i in range(n):
            success_at, length, term_end = self._entry(i)
            s = int(self.steps[i])
            if success_at is not None and s >= success_at:
                success[i] = True
            if s >= length:
                (terminated if term_end else time_out)[i] = True
        done = terminated | time_out
        info = {"success": success.clone()}
        if self.auto_reset:
            for i in done.nonzero().flatten().tolist():
                self.reset(env_ids=[i])
        return ("obs", n), torch.ones(n), terminated, time_out, info


def test_evaluate_scores_each_planned_instance_once_in_order():
    # instance 0: success from step 3, ends at 5 (terminated); instance 1: never, times out at 4
    env = _ScriptedEnv(num_envs=2, schedule=[(3, 5, True), (None, 4, False)], pool_size=2)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=4, seed=100), task_name="scripted")
    assert result.task == "scripted" and result.simulator == "fake" and result.robots == ["bot"]
    assert [e.index for e in result.episodes] == [0, 1, 2, 3]
    assert [e.instance_index for e in result.episodes] == [0, 1, 0, 1]
    assert [e.success for e in result.episodes] == [True, False, True, False]
    assert [e.steps for e in result.episodes] == [5, 4, 5, 4]
    assert [e.terminated for e in result.episodes] == [True, False, True, False]
    assert [e.time_out for e in result.episodes] == [False, True, False, True]
    assert [e.first_success_step for e in result.episodes] == [3, None, 3, None]
    # episodes 0 and 1 started in one batched reset and share its seed (the handler RNG is global);
    # instance 1 is shorter, so episode 2 lands on env 1 and episode 3 on env 0, each seeded on its own
    assert [e.seed for e in result.episodes] == [100, 100, 102, 103]
    assert result.summary["success_rate"] == 0.5 and result.notes["instance_pool"] == 2
    assert result.notes["instruction"] == "do the thing"
    assert [(ids, seed) for ids, _, seed in env.resets] == [([0, 1], 100), ([1], 102), ([0], 103)]
    assert [e.env_id for e in result.episodes] == [0, 1, 1, 0]
    # explicit states always travel as a full batch (row k = env k), whatever subset is written
    assert all(states is not None and len(states) == 2 for _, states, _ in env.resets)
    # every hold action covered both env slots with the default joint positions
    assert all(a.shape == (2, 2) and torch.equal(a[0], torch.tensor([0.5, 1.0])) for a in env.actions)


def test_evaluate_final_and_held_rules_change_the_verdict():
    env = _ScriptedEnv(num_envs=1, schedule=[(2, 3, False)], pool_size=1)  # success at steps 2,3; times out at 3
    assert evaluate(env, HoldPolicy(), EvalProtocol(episodes=1, success_rule="final")).episodes[0].success
    env = _ScriptedEnv(num_envs=1, schedule=[(2, 3, False)], pool_size=1)
    assert (
        not evaluate(env, HoldPolicy(), EvalProtocol(episodes=1, success_rule="held", hold_steps=3)).episodes[0].success
    )
    env = _ScriptedEnv(num_envs=1, schedule=[(2, 3, False)], pool_size=1)
    assert evaluate(env, HoldPolicy(), EvalProtocol(episodes=1, success_rule="held", hold_steps=2)).episodes[0].success


def test_evaluate_cap_ends_episode_as_time_out_and_resets():
    env = _ScriptedEnv(num_envs=1, schedule=[(None, 50, True)], pool_size=1)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=2, max_episode_steps=7))
    assert [(e.steps, e.time_out, e.terminated) for e in result.episodes] == [(7, True, False), (7, True, False)]
    assert [seed for _, _, seed in env.resets] == [0, 1]  # initial + one between the episodes, each seeded


def test_evaluate_auto_reset_env_episodes_are_seeded_by_the_evaluator():
    env = _ScriptedEnv(num_envs=2, schedule=[(1, 2, True)], pool_size=0)
    env.auto_reset = True
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=4, seed=10))
    assert all(e.success for e in result.episodes) and len(result.episodes) == 4
    # both slots finish on the same step, so each pair of episodes starts in one seeded reset
    assert [e.seed for e in result.episodes] == [10, 10, 12, 12]
    # the env's own auto-resets carry no seed; the evaluator re-seeds every batch of started episodes
    seeded = [(ids, seed) for ids, _, seed in env.resets if seed is not None]
    assert seeded == [([0, 1], 10), ([0, 1], 12)]


def test_evaluate_auto_reset_env_gets_explicit_instance_state_after_its_own_reset():
    env = _ScriptedEnv(num_envs=1, schedule=[(1, 2, True), (None, 3, False)], pool_size=2)
    env.auto_reset = True
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=2))
    assert [e.instance_index for e in result.episodes] == [0, 1]
    assert [e.success for e in result.episodes] == [True, False]
    # the second instance's state was written after the env's auto-reset, seeded with its episode seed
    explicit = [r for r in env.resets if r[1] is not None]
    assert len(explicit) == 2 and explicit[1][0] == [0] and explicit[1][2] == 1


def test_evaluate_env_whose_reset_takes_no_states():
    """The manager-based RL env resets with ``(env_ids, seed)`` only; default-reset instances must still work."""

    class _NoStates(_ScriptedEnv):
        auto_reset = True

        def reset(self, env_ids=None, seed=None):
            return super().reset(None, env_ids, seed)

    env = _NoStates(num_envs=2, schedule=[(1, 2, True)], pool_size=0)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=3))
    assert len(result.episodes) == 3 and all(e.success for e in result.episodes)
    # an explicit instance state cannot be honoured by such an env: say so instead of guessing
    env = _NoStates(num_envs=1, schedule=[(1, 2, True)], pool_size=1)
    with pytest.raises(TypeError, match="cannot start from an explicit task instance"):
        evaluate(env, HoldPolicy(), EvalProtocol(episodes=1))


def test_evaluate_idle_slots_get_default_resets_and_are_not_scored():
    env = _ScriptedEnv(num_envs=4, schedule=[(1, 2, True), (None, 3, False)], pool_size=2)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=2))
    assert [e.instance_index for e in result.episodes] == [0, 1]
    first, second = env.resets[0], env.resets[1]
    assert first[0] == [0, 1] and len(first[1]) == 4  # the two planned slots, from a full 4-row batch
    assert second[0] == [2, 3] and second[1] is None  # idle slots: default reset, same call sequence
    # a slot that finishes with nothing left to run is put back to the default state, not left mid-episode
    assert all(states is None for _, states, _ in env.resets[2:])


def test_context_uses_the_env_action_space_only_when_the_env_maps_actions_itself():
    import gymnasium as gym
    import numpy as np

    from metasim.bench import build_context
    from metasim.task.base import BaseTaskEnv
    from metasim.task.rl_task import RLTaskEnv

    assert BaseTaskEnv.actions_are_joint_targets is True and RLTaskEnv.actions_are_joint_targets is True

    env = _ScriptedEnv(num_envs=1, schedule=[(None, 2, False)])
    env.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
    ctx = build_context(env, EvalProtocol())  # joint targets: the declared box is ignored
    assert ctx.action_dim == 2 and ctx.default_action.tolist() == [0.5, 1.0]
    env.actions_are_joint_targets = False  # an action manager owns the mapping: the box is the contract
    ctx = build_context(env, EvalProtocol())
    assert ctx.action_dim == 1 and ctx.default_action.tolist() == [0.0]
    assert ctx.action_low.tolist() == [-1.0] and ctx.action_high.tolist() == [1.0]
    assert ctx.default_joint_positions == {"bot": {"j0": 0.5, "j1": 1.0}}
    env.action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(0,))  # BaseTaskEnv's default: unusable
    assert build_context(env, EvalProtocol()).action_dim == 2


def test_policy_always_sees_a_full_batch_observation():
    """Two reset calls in one start (explicit + default slots) must not leak a partial observation."""
    seen = []

    class _Spy(HoldPolicy):
        def act(self, obs, ctx):
            seen.append(obs)
            return super().act(obs, ctx)

    # both envs time out together; the one remaining instance restarts env 0 explicitly, env 1 idles
    env = _ScriptedEnv(num_envs=2, schedule=[(None, 2, False)], pool_size=1)
    evaluate(env, _Spy(), EvalProtocol(episodes=3))
    assert seen and all(obs == ("obs", 2) for obs in seen)


def test_summary_and_table_say_undefined_without_a_success_signal():
    eps = [_episode(0, False), _episode(1, False)]
    r = BenchmarkResult(
        task="t",
        simulator="mujoco",
        robots=[],
        num_envs=1,
        protocol=EvalProtocol().to_dict(),
        policy={"name": "random"},
        episodes=eps,
        notes={"success_defined": False},
    )
    assert r.summary["success_defined"] is False and r.summary["success_rate"] is None
    row = next(line for line in summarize([r]).splitlines() if line.startswith("| t "))
    assert "| undefined |" in row and "0.000" not in row
    r.notes["success_defined"] = True
    assert r.summary["success_rate"] == 0.0


def test_protocol_episodes_default_and_explicit_instances():
    assert EvalProtocol().episodes == 10
    assert EvalProtocol(instances=(3, 1)).episodes == 2
    assert EvalProtocol(episodes=2, instances=(3, 1)).episodes == 2
    with pytest.raises(ValueError, match="disagrees"):
        EvalProtocol(episodes=10, instances=(0, 1))
    assert EvalProtocol.from_dict(EvalProtocol(instances=(0,)).to_dict()).episodes == 1


def test_validate_rejects_unknown_top_level_keys():
    r = BenchmarkResult(
        task="t",
        simulator="mujoco",
        robots=[],
        num_envs=1,
        protocol=EvalProtocol().to_dict(),
        policy={"name": "p"},
        episodes=[_episode(0, True)],
    )
    data = r.to_dict()
    data["comment"] = "hand-written"
    with pytest.raises(ValueError, match="unknown top-level keys"):
        validate_result(data)


def test_step_to_host_packs_tensors_and_accepts_scalars():
    from metasim.bench.evaluator import _step_to_host

    t = torch.tensor([True, False])
    out = _step_to_host(t, ~t, t, torch.tensor([1.5, 2.5]), 2)
    assert out == ([True, False], [False, True], [True, False], [1.5, 2.5])
    assert _step_to_host(True, False, False, 1.0, 2) == ([True, True], [False, False], [False, False], [1.0, 1.0])


def test_instance_pool_reads_an_rl_tensor_state_batch(monkeypatch):
    from metasim.bench import instance_pool
    from metasim.utils import state as state_mod

    env = _ScriptedEnv(num_envs=2, schedule=[(1, 2, True)], pool_size=0)
    env._initial_states = SimpleNamespace(robots={"bot": object()}, objects={})  # stands in for a TensorState
    monkeypatch.setattr(state_mod, "state_tensor_to_nested", lambda handler, ts: [_state(0), _state(1), _state(0)])
    pool = instance_pool(env)
    assert [p.index for p in pool] == [0, 1]
    env = _ScriptedEnv(num_envs=2, schedule=[(1, 2, True)], pool_size=0)
    env._initial_states = SimpleNamespace(robots={}, objects={})  # a scene-only task: nothing to draw from
    assert instance_pool(env) == []


def test_evaluate_without_success_info_falls_back_to_the_termination_reading():
    class _NoInfo(_ScriptedEnv):
        success_is_termination = True

        def step(self, actions):
            obs, r, t, to, _ = super().step(actions)
            return obs, r, t, to, {}

    env = _NoInfo(num_envs=1, schedule=[(None, 2, True), (None, 2, False)], pool_size=2)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=2))
    assert [e.success for e in result.episodes] == [True, False]


def test_replay_policy_feeds_instance_actions_then_holds(monkeypatch):
    pool_actions = [[{"bot": {"dof_pos_target": {"j0": 0.1 * t, "j1": 0.0}}} for t in range(3)]]
    env = _ScriptedEnv(num_envs=2, schedule=[(None, 5, False)], pool_size=1)
    inst = TaskInstance(index=0, seed=0, state=_state(0), actions=pool_actions[0], state_hash="h")
    env._initial_states = None
    from metasim.bench import evaluator

    monkeypatch.setattr(evaluator, "instance_pool", lambda e: [inst])
    result = evaluate(env, ReplayPolicy(), EvalProtocol(episodes=1))
    assert len(result.episodes) == 1 and result.episodes[0].steps == 5
    first = env.actions[0]
    assert first[0]["bot"]["dof_pos_target"]["j0"] == 0.0 and first[1]["bot"]["dof_pos_target"] == {
        "j0": 0.5,
        "j1": 1.0,
    }
    assert env.actions[2][0]["bot"]["dof_pos_target"]["j0"] == pytest.approx(0.2)
    assert env.actions[4][0]["bot"]["dof_pos_target"]["j0"] == pytest.approx(0.2)  # held after the demo ends


def test_random_policy_is_reproducible_and_within_limits():
    ctx = PolicyContext(
        task="t",
        simulator="fake",
        robots=["bot"],
        num_envs=3,
        device=torch.device("cpu"),
        seed=5,
        max_episode_steps=10,
        action_joint_names={"bot": ["j0", "j1"]},
        action_low=torch.tensor([-1.0, 0.0]),
        action_high=torch.tensor([1.0, 2.0]),
        default_action=torch.tensor([0.0, 1.0]),
    )
    a, b = RandomPolicy(), RandomPolicy()
    a.reset([0], [], ctx)
    b.reset([0], [], ctx)
    x, y = a.act(None, ctx), b.act(None, ctx)
    assert torch.equal(x, y) and x.shape == (3, 2)
    assert (x[:, 0] >= -1).all() and (x[:, 0] <= 1).all() and (x[:, 1] >= 0).all() and (x[:, 1] <= 2).all()
    with pytest.raises(RuntimeError, match="before reset"):
        RandomPolicy().act(None, ctx)


def test_load_policy_builtin_and_import_path():
    assert isinstance(load_policy("hold"), HoldPolicy)
    assert isinstance(load_policy("random", seed=3), RandomPolicy)
    assert isinstance(load_policy("metasim.bench.policy:HoldPolicy"), HoldPolicy)
    with pytest.raises(ValueError, match="unknown policy"):
        load_policy("nope")
    with pytest.raises(ValueError, match="no attribute"):
        load_policy("metasim.bench.policy:Missing")
    with pytest.raises(TypeError, match="does not satisfy"):
        load_policy("metasim.bench.policy:checkpoint_sha256", path=None)


def test_task_env_step_reports_success_by_class_flag():
    from metasim.task.base import BaseTaskEnv
    from metasim.task.rl_task import RLTaskEnv

    assert BaseTaskEnv.success_is_termination is True and BaseTaskEnv.auto_reset is False
    assert RLTaskEnv.success_is_termination is False and RLTaskEnv.auto_reset is True
    env = BaseTaskEnv.__new__(BaseTaskEnv)
    env.device = torch.device("cpu")
    env.num_envs = 2
    env.handler = SimpleNamespace(num_envs=2)
    terminated = torch.tensor([True, False])
    assert torch.equal(env._step_success("states", terminated), terminated)

    class _Separate(BaseTaskEnv):
        success_is_termination = False

        def _success(self, env_states):
            return [False, True]

    env = _Separate.__new__(_Separate)
    env.device = torch.device("cpu")
    env.num_envs = 2
    env.handler = SimpleNamespace(num_envs=2)
    assert env._step_success("states", terminated).tolist() == [False, True]
    assert env.defines_success is True
    assert BaseTaskEnv.__new__(BaseTaskEnv).defines_success is True  # terminated is read as success
    assert RLTaskEnv.__new__(RLTaskEnv).defines_success is False  # neither flag nor override


def test_evaluate_records_whether_the_task_defines_success():
    env = _ScriptedEnv(num_envs=1, schedule=[(1, 2, True)], pool_size=1)
    env.defines_success = False
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1))
    assert result.notes["success_defined"] is False
    env = _ScriptedEnv(num_envs=1, schedule=[(1, 2, True)], pool_size=1)
    assert evaluate(env, HoldPolicy(), EvalProtocol(episodes=1)).notes["success_defined"] is True


def test_cli_constants_mirror_the_bench_package():
    from metasim import __main__ as cli
    from metasim.bench import BUILTIN_POLICIES, SUCCESS_RULES

    assert cli._SUCCESS_RULES == SUCCESS_RULES
    assert tuple(cli._BUILTIN_POLICIES) == tuple(BUILTIN_POLICIES)


def test_evaluate_broadcasts_a_scalar_reward_and_terminated():
    class _ScalarAll(_ScriptedEnv):
        def step(self, actions):
            obs, r, t, to, info = super().step(actions)
            return obs, 1.0, bool(t[0]), bool(to[0]), {"success": bool(info["success"][0])}

    env = _ScalarAll(num_envs=1, schedule=[(2, 3, True)], pool_size=1)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1))
    assert result.episodes[0].success and result.episodes[0].return_sum == 3.0 and result.episodes[0].terminated


def test_evaluate_broadcasts_a_scalar_success_flag():
    """Native wrappers (robosuite, LIBERO) report ``{"success": bool}`` for their single env."""

    class _Scalar(_ScriptedEnv):
        def step(self, actions):
            obs, r, t, to, info = super().step(actions)
            info["success"] = bool(info["success"][0])
            return obs, r, t, to, info

    env = _Scalar(num_envs=1, schedule=[(2, 3, True)], pool_size=1)
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1))
    assert result.episodes[0].success and result.episodes[0].first_success_step == 2


def test_hold_dict_action_uses_joint_defaults_even_with_a_reduced_action_box():
    from metasim.bench.policy import _hold_dict_action

    ctx = PolicyContext(
        task="t",
        simulator="fake",
        robots=["bot"],
        num_envs=1,
        device=torch.device("cpu"),
        seed=0,
        max_episode_steps=1,
        action_joint_names={"bot": ["j0", "j1"]},
        action_low=torch.tensor([-1.0]),
        action_high=torch.tensor([1.0]),
        default_action=torch.tensor([0.0]),
        default_joint_positions={"bot": {"j0": 0.5, "j1": 1.0}},
    )
    assert _hold_dict_action(ctx) == {"bot": {"dof_pos_target": {"j0": 0.5, "j1": 1.0}}}


def test_instance_pool_dedupes_tiled_initial_states():
    from metasim.bench import instance_pool

    env = _ScriptedEnv(num_envs=4, schedule=[(1, 2, True)], pool_size=0)
    env._initial_states = [_state(0), _state(1), _state(0), _state(1)]  # a task base tiled 2 demos to 4 envs
    pool = instance_pool(env)
    assert [p.index for p in pool] == [0, 1] and len({p.state_hash for p in pool}) == 2
    assert instance_pool(env) == pool  # cached on the env


def test_random_policy_refuses_unbounded_joints():
    ctx = PolicyContext(
        task="t",
        simulator="fake",
        robots=["bot"],
        num_envs=1,
        device=torch.device("cpu"),
        seed=0,
        max_episode_steps=1,
        action_joint_names={"bot": ["j0"]},
        action_low=torch.tensor([-float("inf")]),
        action_high=torch.tensor([float("inf")]),
        default_action=torch.tensor([0.0]),
    )
    policy = RandomPolicy()
    policy.reset([0], [], ctx)
    with pytest.raises(ValueError, match="finite action bounds"):
        policy.act(None, ctx)


def test_reset_kwargs_come_from_the_signature_not_the_error_text():
    from metasim.bench.evaluator import _reset

    class _Buggy(_ScriptedEnv):
        def reset(self, states=None, env_ids=None, seed=None):
            raise TypeError("unsupported operand for states and seed")  # a real bug inside reset

    env = _Buggy(num_envs=1, schedule=[(1, 2, True)], pool_size=1)
    with pytest.raises(TypeError, match="unsupported operand"):
        _reset(env, [0], [_state(0)], 0)


def test_step_success_does_not_alias_terminated():
    from metasim.task.base import BaseTaskEnv

    env = BaseTaskEnv.__new__(BaseTaskEnv)
    env.device = torch.device("cpu")
    env.num_envs = 2
    env.handler = SimpleNamespace(num_envs=2)
    terminated = torch.tensor([False, False])
    success = env._step_success("states", terminated)
    terminated |= torch.tensor([True, True])  # a learner folding time-outs into done, in place
    assert success.tolist() == [False, False]


def test_summarize_keeps_hand_picked_instances_apart():
    eps = [_episode(0, True)]
    pooled = BenchmarkResult(
        task="t",
        simulator="mujoco",
        robots=["franka"],
        num_envs=1,
        protocol=EvalProtocol(episodes=1).to_dict(),
        policy={"name": "p"},
        episodes=eps,
    )
    picked = BenchmarkResult(
        task="t",
        simulator="mujoco",
        robots=["franka"],
        num_envs=1,
        protocol=EvalProtocol(instances=(0,)).to_dict(),
        policy={"name": "p"},
        episodes=eps,
    )
    rows = [line for line in summarize([pooled, picked]).splitlines() if line.startswith("| t ")]
    assert len(rows) == 2 and any("instances [0]" in r for r in rows)


def test_health_task_classifies_outcomes(monkeypatch, tmp_path):
    """One row per task: ok / low / undefined by replay success, unsupported, no-demos, and error for a crash."""
    from types import SimpleNamespace

    import metasim.__main__ as cli
    from metasim.task import registry

    args = SimpleNamespace(
        sim="mujoco",
        task=None,
        robot=None,
        num_envs=1,
        episodes=2,
        max_steps=None,
        seed=0,
        threshold=0.8,
        device="cpu",
        out_dir=str(tmp_path),
    )

    class _Env(_ScriptedEnv):
        def __init__(self, scenario, device):
            super().__init__(num_envs=1, schedule=[(None, 2, False)], pool_size=0)
            self.scenario = scenario

        def close(self):
            return None

    def task_class(name):
        cls = type(name, (_Env,), {"scenario": SimpleNamespace(replace=lambda **kw: SimpleNamespace(**kw))})
        if name == "fresh":
            cls.traj_filepath = None
        else:
            cls.traj_filepath = "demo.pkl"
        if name == "newton_only":
            cls.supported_simulators = ("newton",)
        if name == "broken":
            cls.__init__ = lambda self, scenario, device: (_ for _ in ()).throw(RuntimeError("asset missing"))
        return cls

    monkeypatch.setattr(registry, "get_task_class", task_class)

    results = {
        "healthy": [_episode(0, True), _episode(1, True)],
        "sick": [_episode(0, False), _episode(1, True)],
        "mute": [_episode(0, False), _episode(1, False)],
    }

    def fake_evaluate(
        env, policy, protocol, policy_info=None, on_episode=None, task_name=None, on_observation=None, **_kw
    ):
        return BenchmarkResult(
            task=task_name,
            simulator="mujoco",
            robots=["bot"],
            num_envs=1,
            protocol=protocol.to_dict(),
            policy={"name": policy.name},
            episodes=results[task_name],
            notes={"success_defined": task_name != "mute"},
        )

    import metasim.bench as bench

    monkeypatch.setattr(bench, "evaluate", fake_evaluate)

    rows = {
        name: cli._health_task(name, args) for name in ("healthy", "sick", "mute", "newton_only", "fresh", "broken")
    }
    assert rows["healthy"]["status"] == "ok" and rows["healthy"]["success_rate"] == 1.0
    assert rows["sick"]["status"] == "low" and rows["sick"]["success_rate"] == 0.5
    assert rows["mute"]["status"] == "undefined" and rows["mute"]["success_rate"] is None
    assert rows["newton_only"]["status"] == "unsupported" and "newton" in rows["newton_only"]["detail"]
    assert rows["fresh"]["status"] == "no-demos"
    assert rows["broken"]["status"] == "error" and "asset missing" in rows["broken"]["detail"]
    assert (tmp_path / "healthy__bot__mujoco__replay.json").exists(), "a health run leaves ordinary result files"

    table = cli._health_table(list(rows.values()), 0.8)
    lines = table.splitlines()
    assert lines[2].startswith("| healthy | ok | 1.000 |") and lines[3].startswith("| sick | low | 0.500 |")
    assert "1 ok, 1 low, 1 undefined, 1 unsupported, 1 no-demos, 1 error" in lines[-1]


def test_bench_health_gates_on_low_and_error(monkeypatch, tmp_path):
    import metasim.__main__ as cli
    from metasim.task import registry

    monkeypatch.setattr(registry, "list_tasks", lambda: ["a", "b", "c"])
    canned = {
        "a": {"task": "a", "status": "ok", "success_rate": 1.0, "episodes": 2, "result": None, "detail": ""},
        "b": {"task": "b", "status": "no-demos", "success_rate": None, "episodes": 0, "result": None, "detail": ""},
        "c": {"task": "c", "status": "low", "success_rate": 0.0, "episodes": 2, "result": None, "detail": ""},
    }
    monkeypatch.setattr(cli, "_health_task", lambda name, args: canned[name])

    out = tmp_path / "health"
    code = cli.main(["bench", "health", "--sim", "mujoco", "--out-dir", str(out), "--episodes", "2"])
    assert code == 1, "a low task fails the gate"
    data = json.loads((out / "health.json").read_text())
    assert [r["task"] for r in data["rows"]] == ["a", "c"], "the default sweep skips tasks without demos"
    assert (out / "health.md").read_text().startswith("| task | status |")

    canned["c"]["status"] = "ok"
    assert cli.main(["bench", "health", "--sim", "mujoco", "--task", "b", "--task", "c", "--out-dir", str(out)]) == 0
    data = json.loads((out / "health.json").read_text())
    assert [r["task"] for r in data["rows"]] == ["b", "c"], "an explicit --task is always reported"


def test_health_reliability_flags_a_checker_the_hold_policy_satisfies_and_a_flaky_replay(monkeypatch):
    """--floor: a task the hold policy succeeds on is `unreliable`; --repeat: a replay that changes verdict is `flaky`."""
    from types import SimpleNamespace

    import metasim.__main__ as cli
    import metasim.bench as bench

    verdicts = {"replay": [[True, True], [True, True]], "hold": [[False, True]]}

    def fake_evaluate(
        env, policy, protocol, policy_info=None, on_episode=None, task_name=None, on_observation=None, **_kw
    ):
        flags = verdicts[policy.name].pop(0)
        return BenchmarkResult(
            task=task_name, simulator="mujoco", robots=["bot"], num_envs=1, protocol=protocol.to_dict(),
            policy={"name": policy.name}, episodes=[_episode(i, f) for i, f in enumerate(flags)],
        )  # fmt: skip

    monkeypatch.setattr(bench, "evaluate", fake_evaluate)
    first = fake_evaluate(None, SimpleNamespace(name="replay"), EvalProtocol(episodes=2), task_name="t")
    row = {"task": "t", "status": "ok", "detail": ""}
    cli._health_reliability(None, "t", EvalProtocol(episodes=2), first, row, SimpleNamespace(repeat=2, floor=True))
    assert row["status"] == "unreliable" and row["floor_rate"] == 0.5 and "hold policy" in row["detail"]

    verdicts.update(replay=[[True, False]], hold=[[False, False]])
    row = {"task": "t", "status": "ok", "detail": ""}
    cli._health_reliability(None, "t", EvalProtocol(episodes=2), first, row, SimpleNamespace(repeat=2, floor=True))
    assert row["status"] == "flaky" and "1/2 against 2/2" in row["detail"]

    row = {"task": "t", "status": "ok", "detail": ""}
    cli._health_reliability(None, "t", EvalProtocol(episodes=2), first, row, SimpleNamespace(repeat=1, floor=False))
    assert row["status"] == "ok", "without the flags the gate is the replay score alone"
    assert cli.HEALTH_FAILING == ("low", "unreliable", "flaky", "invalid", "error")


def test_health_error_status_tells_unsupported_and_missing_demos_from_errors():
    from metasim.__main__ import _health_error_status

    assert (
        _health_error_status("ValueError: object cube has no mujoco asset path set for the mujoco backend")
        == "unsupported"
    )
    assert (
        _health_error_status(
            "Exception: File roboverse_data/trajs/maniskill/peg_insertion_side_9/v2/franka_v2.pkl neither exists in the "
            "local directory nor exists in the HuggingFace dataset"
        )
        == "no-demos"
    )
    assert _health_error_status("Exception: File roboverse_data/robots/g1/mjcf/g1.xml neither exists ...") == "error"
    assert _health_error_status("RuntimeError: boom") == "error"


def test_bench_run_streams_each_episode_then_saves_the_result(monkeypatch, tmp_path, capsys):
    """`bench run` appends every finished episode to <out>.episodes.jsonl and removes it once the result is saved."""
    import argparse

    import metasim.__main__ as cli
    import metasim.bench as bench

    class _Env:
        scenario = SimpleNamespace(robots=[SimpleNamespace(name="bot")], simulator="mujoco")

        def close(self):
            # Isaac Sim's fast shutdown ends the process here: the result must already be on disk
            assert (tmp_path / "r.json").exists(), "bench run must save the result before closing the simulator"

    seen = []

    def fake_evaluate(
        env, policy, protocol, policy_info=None, on_episode=None, task_name=None, on_observation=None, **_kw
    ):
        for ep in (_episode(0, True), _episode(1, False)):
            on_episode(ep)  # the stream must accept a real EpisodeResult
            seen.append((tmp_path / "r.json.episodes.jsonl").read_text().count("\n"))
        return BenchmarkResult(
            task=task_name,
            simulator="mujoco",
            robots=["bot"],
            num_envs=1,
            protocol=protocol.to_dict(),
            policy={"name": policy.name},
            episodes=[_episode(0, True), _episode(1, False)],
        )

    monkeypatch.setattr(bench, "evaluate", fake_evaluate)
    monkeypatch.setattr(cli, "_make_env", lambda *a, **k: _Env())
    monkeypatch.setattr(cli, "_make_policy", lambda args: (HoldPolicy(), {}))
    monkeypatch.setattr(cli, "_apply_demos_override", lambda env, demos: None)  # the fake env has no demo file
    args = argparse.Namespace(
        task="t",
        sim="mujoco",
        robot=None,
        num_envs=1,
        demos="demos/t/v2",
        episodes=2,
        success_rule="first",
        hold_steps=1,
        max_steps=None,
        seed=0,
        instance=None,
        protocol_name="default",
        demo_budget=None,
        demo_budget_quantile=0.75,
        prompt_split="canonical",
        access=None,
        device="cpu",
        gui=False,
        out=str(tmp_path / "r.json"),
        policy="hold",
        policy_arg=None,
        checkpoint=None,
        policy_url=None,
        require_metadata=None,
        obs_key=None,
    )
    assert cli._bench_run(args) == 0
    assert seen == [1, 2], "one JSON line per finished episode, written as each ends"
    assert (tmp_path / "r.json").exists() and not (tmp_path / "r.json.episodes.jsonl").exists()
    demos_note = json.loads((tmp_path / "r.json").read_text())["notes"]["demos"]
    assert demos_note["path"] == "demos/t/v2" and len(demos_note["sha256"]) == 64, "scored from an overridden set"
    assert capsys.readouterr().out.startswith("t [bot @ mujoco] hold:"), "the score line names task, robot, sim, policy"


def test_record_demos_writes_the_v2_layout_the_gate_replays(tmp_path):
    """Successful episodes become ``{robot: [{"init_state", "actions", "states"}]}``; failures are dropped by default."""
    import gzip
    import pickle

    from metasim.bench import record_demos

    env = _ScriptedEnv(num_envs=1, schedule=[(3, 5, True), (None, 4, False)], pool_size=2)
    out = tmp_path / "demos" / "v2" / "bot_v2.pkl.gz"
    result, summary = record_demos(env, HoldPolicy(), EvalProtocol(episodes=4, seed=3), out=out, task_name="t")
    assert summary["kept"] == 2 and summary["dropped"] == 2 and result.summary["episodes"] == 4
    data = pickle.load(gzip.open(out))
    assert list(data) == ["bot"] and len(data["bot"]) == 2
    demo = data["bot"][0]
    assert set(demo) == {"init_state", "actions", "states"} and demo["states"] is None
    assert demo["init_state"]["cube"]["pos"] == [0.0, 0.0, 0.0] or isinstance(demo["init_state"]["cube"]["pos"], list)
    assert len(demo["actions"]) == 5, "one action per step of the successful 5-step episode"
    assert demo["actions"][0] == {"dof_pos_target": {"j0": 0.5, "j1": 1.0}}, "v2 layout: the robot's own dict"
    sidecar = out.with_name(out.name + ".json")
    assert sidecar.exists() and '"kept": 2' in sidecar.read_text()
    # --keep-failures keeps every episode
    _, summary_all = record_demos(
        _ScriptedEnv(num_envs=1, schedule=[(3, 5, True), (None, 4, False)], pool_size=2), HoldPolicy(),
        EvalProtocol(episodes=4, seed=3), out=tmp_path / "all.pkl", success_only=False, task_name="t",
    )  # fmt: skip
    assert summary_all["kept"] == 4 and len(pickle.load(open(tmp_path / "all.pkl", "rb"))["bot"]) == 4


def test_flatten_initial_state_accepts_both_layouts():
    from metasim.bench import flatten_initial_state

    nested = {
        "objects": {"cube": {"pos": torch.tensor([1.0, 2.0, 3.0]), "rot": torch.tensor([1.0, 0, 0, 0]), "vel": torch.zeros(3)}},
        "robots": {"bot": {"pos": torch.zeros(3), "rot": torch.tensor([1.0, 0, 0, 0]), "dof_pos": {"j0": torch.tensor(0.5)}}},
    }  # fmt: skip
    flat = flatten_initial_state(nested)
    assert flat == {
        "cube": {"pos": [1.0, 2.0, 3.0], "rot": [1.0, 0.0, 0.0, 0.0]},
        "bot": {"pos": [0.0, 0.0, 0.0], "rot": [1.0, 0.0, 0.0, 0.0], "dof_pos": {"j0": 0.5}},
    }
    assert flatten_initial_state(flat) == flat, "the flat layout passes through unchanged"


def test_suite_task_isolated_runs_bench_run_with_the_entry_protocol(monkeypatch, tmp_path):
    """The child gets every protocol field as a flag and its result file is loaded; a child without a file is an error."""
    import subprocess
    from types import SimpleNamespace

    import metasim.__main__ as cli
    from metasim.bench import AccessProfile, SuiteTask

    calls = []

    def fake_run(cmd, check, stdout, stderr):
        calls.append(cmd)
        out = cmd[cmd.index("--out") + 1]
        if "broken" not in cmd:
            BenchmarkResult(
                task="t", simulator="isaacsim", robots=["franka"], num_envs=1,
                protocol=EvalProtocol(episodes=1).to_dict(), policy={"name": "hold"}, episodes=[_episode(0, True)],
            ).save(out)  # fmt: skip
        return SimpleNamespace(returncode=0 if "broken" not in cmd else 1)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = SimpleNamespace(
        num_envs=2, camera=["front"], policy_url=None, policy="hold", policy_arg=["k=v"], checkpoint=None, device="cuda:0",
        require_metadata=None, obs_key=None,
    )  # fmt: skip
    protocol = EvalProtocol(
        seed=3,
        demo_budget_factor=2.0,
        instances=(1, 4),
        access=AccessProfile(name="visual", observation="rgb"),
    )
    entry = SuiteTask(task="t", robots=("franka",), demos="roboverse_pack/suites/instances/s/t/franka_v2.json.gz")
    result = cli._suite_task_isolated(entry, protocol, args, "isaacsim", str(tmp_path / "r.json"))
    cmd = calls[-1]
    assert cmd[1:6] == ["-m", "metasim", "bench", "run", "--task"] and "isaacsim" in cmd
    for flag, value in (
        ("--demos", "roboverse_pack/suites/instances/s/t/franka_v2.json.gz"),
        ("--episodes", "2"),
        ("--seed", "3"),
        ("--demo-budget", "2.0"),
        ("--num-envs", "2"),
        ("--robot", "franka"),
        ("--camera", "front"),
        ("--policy", "hold"),
        ("--policy-arg", "k=v"),
        ("--device", "cuda:0"),
    ):
        assert cmd[cmd.index(flag) + 1] == value, flag
    assert [cmd[i + 1] for i, v in enumerate(cmd) if v == "--instance"] == ["1", "4"]
    access_arg = cmd[cmd.index("--access") + 1]
    assert access_arg.endswith("access__visual.json"), "a tier that is not a preset travels as a file"
    assert os.path.basename(os.path.dirname(access_arg)) == "logs", "not next to the results: readers glob *.json there"
    assert result.task == "t" and (tmp_path / "r.json").exists()

    # a custom profile equal to a preset is passed by name
    cli._suite_task_isolated(entry, EvalProtocol(access=AccessProfile()), args, "isaacsim", str(tmp_path / "r2.json"))
    assert calls[-1][calls[-1].index("--access") + 1] == "privileged"

    with pytest.raises(RuntimeError, match="before saving a result"):
        cli._suite_task_isolated(SuiteTask(task="broken"), EvalProtocol(), args, "isaacsim", str(tmp_path / "r3.json"))


# ----------------------------------------------------------------------------------------------
# instance validity, the recorder's guards, the isolated health child
# ----------------------------------------------------------------------------------------------
def _limited_env(pool_states):
    env = _ScriptedEnv(num_envs=1, schedule=[(3, 5, True)], pool_size=0)
    env.scenario.robots[0].joint_limits = {"j0": (0.0, 1.0), "j1": (-1.0, 1.0)}
    env._bench_instance_pool = tuple(
        TaskInstance(index=i, seed=0, state=s, state_hash=hash_state(s)) for i, s in enumerate(pool_states)
    )
    return env


def test_validate_instances_names_each_out_of_limit_joint():
    from metasim.bench import validate_instances

    good = {"objects": {}, "robots": {"bot": {"dof_pos": {"j0": 0.5, "j1": torch.tensor(-1.0)}}}}
    bad = {"objects": {}, "robots": {"bot": {"dof_pos": {"j0": 1.0 + 0.5, "j1": 0.0}}}}
    flat_bad = {"bot": {"dof_pos": {"j0": -0.2, "j1": 0.0}}}
    env = _limited_env([good, bad, flat_bad])
    problems = validate_instances(env, list(env._bench_instance_pool))
    assert problems == [
        "instance 1: bot.j0=1.500 outside [0.000, 1.000]",
        "instance 2: bot.j0=-0.200 outside [0.000, 1.000]",
    ], "both layouts are judged; the good state and the in-range joint are silent"
    assert validate_instances(env, [TaskInstance(index=0, seed=0, state=None)]) == [], "a default reset is not judged"
    env.scenario.robots[0].joint_limits = {}
    assert validate_instances(env, list(env._bench_instance_pool)) == [], "no declared limits, no judgement"


def test_record_demos_refuses_unphysical_starts_and_non_joint_actions(tmp_path):
    from metasim.bench import record_demos

    bad = {"objects": {}, "robots": {"bot": {"dof_pos": {"j0": 7.0, "j1": 0.0}}}}
    with pytest.raises(ValueError, match=r"outside its limits \(instance 0: bot.j0=7.000"):
        record_demos(_limited_env([bad]), HoldPolicy(), EvalProtocol(episodes=1), out=tmp_path / "x.pkl", task_name="t")
    env = _ScriptedEnv(num_envs=1, schedule=[(3, 5, True)], pool_size=1)
    env.actions_are_joint_targets = False
    with pytest.raises(ValueError, match="normalized or delta actions"):
        record_demos(env, HoldPolicy(), EvalProtocol(episodes=1), out=tmp_path / "y.pkl", task_name="t")


def test_record_demos_keeps_the_policy_provenance(tmp_path):
    from metasim.bench import record_demos

    env = _ScriptedEnv(num_envs=1, schedule=[(3, 5, True)], pool_size=1)
    result, _ = record_demos(
        env, HoldPolicy(), EvalProtocol(episodes=1), out=tmp_path / "d.pkl", task_name="t",
        policy_info={"spec": "pkg.mod:Policy", "checkpoint": "ckpt.pt", "checkpoint_sha256": "ab" * 32},
    )  # fmt: skip
    assert result.policy["spec"] == "pkg.mod:Policy" and result.policy["checkpoint_sha256"] == "ab" * 32
    sidecar = json.loads((tmp_path / "d.pkl.json").read_text())
    assert sidecar["policy"]["checkpoint"] == "ckpt.pt", "the sidecar says which checkpoint produced the demos"


def test_health_task_isolated_forwards_the_gate_flags(monkeypatch, tmp_path):
    """The child must receive --demos, --floor and --repeat, or the isolated gate can never say unreliable/flaky."""
    import subprocess
    from types import SimpleNamespace

    import metasim.__main__ as cli

    calls = []

    def fake_run(cmd, check, stdout, stderr, env):
        calls.append(cmd)
        out_dir = cmd[cmd.index("--out-dir") + 1]
        cli._write_health_row(out_dir, {"task": "t", "status": "ok", "success_rate": 1.0, "episodes": 2, "detail": ""})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    args = SimpleNamespace(
        sim="isaacsim", num_envs=1, episodes=2, seed=5, threshold=0.8, out_dir=str(tmp_path), robot=["franka"],
        max_steps=None, device=None, demos="demos/t/v2", floor=True, repeat=3,
    )  # fmt: skip
    row = cli._health_task_isolated("t", args)
    cmd = calls[-1]
    assert cmd[cmd.index("--demos") + 1] == "demos/t/v2" and "--floor" in cmd and cmd[cmd.index("--repeat") + 1] == "3"
    assert row["status"] == "ok"
    # without the flags nothing is forwarded
    calls.clear()
    cli._health_task_isolated("t", SimpleNamespace(**{**vars(args), "demos": None, "floor": False, "repeat": 1}))
    assert "--demos" not in calls[-1] and "--floor" not in calls[-1] and "--repeat" not in calls[-1]
    assert "invalid" in cli.HEALTH_STATUSES and "invalid" in cli.HEALTH_FAILING


def test_instance_pool_treats_a_missing_demo_file_as_no_recorded_instances(tmp_path):
    """A task whose demo file nobody recorded yet (bench record is about to) evaluates from its own initial states."""
    from metasim.bench.instances import _build_instance_pool

    env = SimpleNamespace(
        traj_filepath=str(tmp_path / "trajs" / "new_task" / "v2"),
        scenario=SimpleNamespace(robots=[SimpleNamespace(name="bot")]),
        handler=None,
    )
    assert _build_instance_pool(env) == []


def test_validate_instances_tolerates_float32_round_off_at_a_limit():
    """0.0400013 at a 0.04 limit is a recorded state that went through float32, not an unphysical start."""
    from metasim.bench.instances import JOINT_LIMIT_TOL, TaskInstance, validate_instances

    robot = SimpleNamespace(name="franka", joint_limits={"f1": (0.0, 0.04), "j1": (-2.0, 2.0)})
    env = SimpleNamespace(scenario=SimpleNamespace(robots=[robot]))

    def inst(f1, j1=0.0):
        return TaskInstance(index=0, seed=0, state={"robots": {"franka": {"dof_pos": {"f1": f1, "j1": j1}}}})

    assert validate_instances(env, [inst(0.04000125825405121)]) == []
    assert validate_instances(env, [inst(-0.00005)]) == [], "inside the tolerance on the low side too"
    assert JOINT_LIMIT_TOL == 1e-4
    assert validate_instances(env, [inst(0.0402)]) and validate_instances(env, [inst(-0.034)])
    assert "j1=3.000 outside [-2.000, 2.000]" in validate_instances(env, [inst(0.0, 3.0)])[0]


# ----------------------------------------------------------------------------------------------
# trust layer: a result file is checked against itself, pooled only with its equals, budgeted on policy time
# ----------------------------------------------------------------------------------------------
def _valid_result_dict(**overrides) -> dict:
    result = BenchmarkResult(
        task="t",
        simulator="fake",
        robots=["bot"],
        num_envs=1,
        protocol=EvalProtocol(episodes=2, seed=3).to_dict(),
        policy={"name": "hold"},
        episodes=[_episode(0, True), _episode(1, False)],
        provenance={"git_commit": "abc", "git_dirty": False},
        notes={"success_defined": True},
    )
    data = json.loads(json.dumps(result.to_dict()))
    data.update(overrides)
    return data


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["summary"].update(success_rate=1.0, successes=2), "summary.successes"),
        (lambda d: d["episodes"].pop(), "planned 2"),
        (lambda d: d["episodes"][1].update(index=0), "index is 0"),
        (lambda d: d["episodes"][0].update(success="yes"), "episodes[0].success is str"),
        (lambda d: d["episodes"][0].update(steps=0), "at least one step"),
        (lambda d: d["episodes"][0].update(return_sum=float("nan")), "finite"),
        (lambda d: d["episodes"][0].update(first_success_step=99), "outside 1 .. steps"),
        (lambda d: d["protocol"].update(bogus=1), "protocol does not parse"),
        (lambda d: d["protocol"]["access"].update(observation="lidar"), "protocol does not parse"),
        (lambda d: d["protocol"].update(revision=99), "revision 99 is unknown"),
        (lambda d: d["policy"].update(checkpoint="w.pt"), "sha256"),
        (lambda d: d["policy"].update(name="x | <img src=x>"), "policy must be an object"),
        (lambda d: d.update(task="pick cube"), "not a registry name"),
        (lambda d: d.update(num_envs=0), "num_envs is 0"),
        (lambda d: d.update(provenance={"error": "boom"}), "not reproducible"),
    ],
)
def test_validate_result_checks_the_file_against_itself(mutate, message):
    data = _valid_result_dict()
    validate_result(data)
    mutate(data)
    with pytest.raises(ValueError, match=__import__("re").escape(message)):
        validate_result(data)


def test_validate_result_requires_provenance_only_as_a_submission_gate():
    data = _valid_result_dict(provenance={})
    validate_result(data)
    with pytest.raises(ValueError, match="provenance is empty"):
        validate_result(data, require_provenance=True)
    explicit = _valid_result_dict(protocol=EvalProtocol(instances=(1, 0), seed=3).to_dict())
    with pytest.raises(ValueError, match="names instances \\[1, 0\\] but the episodes ran \\[0, 1\\]"):
        validate_result(explicit)


def test_a_revision_one_result_still_loads_and_keys_apart(tmp_path):
    """A file written before protocols carried a revision reads as revision 1 and never pools with revision 2."""
    old = _valid_result_dict()
    old["protocol"].pop("revision")
    for episode in old["episodes"]:
        episode.pop("policy_time_s", None)
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old))
    loaded = BenchmarkResult.load(path)
    assert "revision" not in loaded.protocol and EvalProtocol.from_dict(loaded.protocol).revision == 1
    from metasim.bench import result_key

    assert result_key(loaded) != result_key(BenchmarkResult.from_dict(_valid_result_dict()))


def test_protocol_refuses_hold_steps_outside_the_held_rule():
    with pytest.raises(ValueError, match="only applies to success_rule='held'"):
        EvalProtocol(success_rule="first", hold_steps=3)
    assert EvalProtocol(success_rule="held", hold_steps=3).hold_steps == 3


def test_save_refuses_a_nan_and_evaluate_reports_non_finite_rewards(tmp_path):
    bad = BenchmarkResult.from_dict(_valid_result_dict())
    bad.episodes[0].return_sum = float("nan")
    with pytest.raises(ValueError):
        bad.save(tmp_path / "nan.json")

    class _NanRewardEnv(_ScriptedEnv):
        def step(self, actions):
            obs, reward, terminated, time_out, info = super().step(actions)
            return obs, torch.full_like(reward, float("nan")), terminated, time_out, info

    env = _NanRewardEnv(1, schedule=[(2, 3, True)])
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1))
    assert result.episodes[0].return_sum is None and result.notes["non_finite_rewards"] == 3
    assert result.summary["mean_return"] == 0.0
    path = result.save(tmp_path / "ok.json")
    validate_result(json.loads(path.read_text()))


def test_checkpoint_sha256_refuses_a_missing_file(tmp_path):
    from metasim.bench import checkpoint_sha256

    assert checkpoint_sha256(None) is None
    with pytest.raises(FileNotFoundError, match="is not a file"):
        checkpoint_sha256(tmp_path / "missing.pt")
    (tmp_path / "w.pt").write_bytes(b"weights")
    assert len(checkpoint_sha256(tmp_path / "w.pt")) == 64


def test_replay_refuses_instances_without_actions():
    from metasim.bench import build_context, get_access_profile

    env = _ScriptedEnv(1, schedule=[(1, 2, True)], pool_size=2)
    with pytest.raises(ValueError, match="nothing to play"):
        evaluate(env, ReplayPolicy(), EvalProtocol(episodes=1))
    ctx = build_context(env, EvalProtocol(access=get_access_profile("visual")))
    with pytest.raises(ValueError, match="withholds"):
        ReplayPolicy().reset([0], [TaskInstance(index=0, seed=0)], ctx)


def test_evaluate_clips_a_protocol_cap_above_the_task_cap():
    env = _ScriptedEnv(1, schedule=[(None, 50, False)])
    env.max_episode_steps = 3
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1, max_episode_steps=500))
    assert result.episodes[0].steps == 3 and result.episodes[0].time_out
    assert result.notes["episode_cap"] == 3 and result.notes["task_cap"] == 3
    assert result.notes["episode_cap_source"] == "task (below the protocol cap)"


def test_policy_time_budget_charges_the_policy_not_the_simulator():
    import time as _time

    from metasim.bench import AccessProfile

    class _SlowEnv(_ScriptedEnv):
        def step(self, actions):
            _time.sleep(0.02)
            return super().step(actions)

    budget = AccessProfile(name="clock", wall_time_s=0.05)
    env = _SlowEnv(1, schedule=[(None, 5, False)])
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1, access=budget))
    episode = result.episodes[0]
    assert episode.steps == 5 and episode.over_budget is None, "a slow simulator is not the policy's time"
    assert episode.wall_time_s > 0.08 and episode.policy_time_s < 0.05

    class _SlowPolicy(HoldPolicy):
        def act(self, obs, ctx):
            _time.sleep(0.03)
            return super().act(obs, ctx)

    result = evaluate(
        _ScriptedEnv(1, schedule=[(None, 5, False)]), _SlowPolicy(), EvalProtocol(episodes=1, access=budget)
    )
    episode = result.episodes[0]
    assert episode.over_budget is True and episode.time_out and episode.steps == 2
    assert episode.policy_time_s > 0.05


def test_notes_record_pool_hash_seeding_mode_and_what_the_tier_enforces():
    one = evaluate(_ScriptedEnv(1, schedule=[(1, 2, True)], pool_size=2), HoldPolicy(), EvalProtocol(episodes=2))
    two = evaluate(_ScriptedEnv(2, schedule=[(1, 2, True)], pool_size=2), HoldPolicy(), EvalProtocol(episodes=2))
    assert (
        len(one.notes["instance_pool_hash"]) == 64
        and one.notes["instance_pool_hash"] == two.notes["instance_pool_hash"]
    )
    assert one.notes["seeding"] == "per-episode" and two.notes["seeding"] == "per-batch"
    assert "observation" in one.notes["access_enforced"] and "tools" in one.notes["access_declared"]
    from metasim.bench import result_key

    assert result_key(one) != result_key(two), "num_envs changes the seeding, so it changes the experiment"
    none = evaluate(_ScriptedEnv(1, schedule=[(1, 2, True)]), HoldPolicy(), EvalProtocol(episodes=1))
    assert none.notes["instance_pool_hash"] is None


def test_evaluate_refuses_a_missing_demo_file_unless_recording(monkeypatch):
    import metasim.bench.evaluator as ev

    env = _ScriptedEnv(1, schedule=[(1, 2, True)])
    env.traj_filepath = "roboverse_data/trajs/t/v2/bot_v2.pkl.gz"
    monkeypatch.setattr(ev, "instance_pool", lambda env: [])
    with pytest.raises(ValueError, match=r"no demo file at roboverse_data/trajs/t/v2/bot_v2\.pkl\.gz could be read"):
        evaluate(env, HoldPolicy(), EvalProtocol(episodes=1))
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=1), allow_default_instances=True)
    assert result.notes["instance_pool"] == 0


def test_summaries_pool_only_equals_and_name_checkpoints_apart():
    from metasim.bench import escape_cell, matrix

    def make(name, sha=None, num_envs=1, robots=("bot",), task="t"):
        return BenchmarkResult(
            task=task,
            simulator="fake",
            robots=list(robots),
            num_envs=num_envs,
            protocol=EvalProtocol(episodes=2).to_dict(),
            policy={"name": name, **({"checkpoint_sha256": sha} if sha else {})},
            episodes=[_episode(0, True), _episode(1, True)],
        )

    table = summarize([make("pi", "a" * 64), make("pi", "b" * 64), make("pi", "a" * 64)])
    rows = [line for line in table.splitlines() if line.startswith("| t |")]
    assert len(rows) == 2, "two checkpoints under one name are two rows"
    assert any("pi#aaaaaaaa" in r and "| 2 | 4 |" in r for r in rows) and any("pi#bbbbbbbb" in r for r in rows)
    table = summarize([make("hold"), make("hold", num_envs=2)])
    assert len([line for line in table.splitlines() if line.startswith("| t |")]) == 2, "num_envs is part of the key"
    assert "num_envs 2" in table
    # per-task checkpoints of one method stay one method
    table = summarize([make("pi", "a" * 64, task="t1"), make("pi", "b" * 64, task="t2")])
    assert "pi#" not in table
    # the headline matrix refuses to pool results that are not comparable
    page = matrix([make("pi", robots=("bot",)), make("pi", robots=("other",))])
    assert "mixed protocols" in page
    assert escape_cell("a | b `c` <d> [e]") == "a \\| b \\`c\\` &lt;d&gt; \\[e\\]"


def test_summarize_rows_and_matrix_cells_are_the_data_behind_the_tables():
    import json

    from metasim.bench import matrix, matrix_cells, summarize_rows
    from metasim.bench.access import ACCESS_PROFILES

    def make(name, task="t", successes=(True, False), access=None, family=None, sim="fake"):
        protocol = EvalProtocol(episodes=len(successes), **({"access": access} if access else {})).to_dict()
        policy = {"name": name, **({"family": family} if family else {})}
        return BenchmarkResult(
            task=task,
            simulator=sim,
            robots=["bot"],
            num_envs=1,
            protocol=protocol,
            policy=policy,
            episodes=[_episode(i, s) for i, s in enumerate(successes)],
        )

    visual = ACCESS_PROFILES["visual"]
    results = [
        make("hold"),
        make("hold"),  # pooled with the first: same key, same identity
        make("pi", family="il", successes=(True, True)),
        make("pi", family="il", task="u", successes=(False, False)),
        make("pi", family="il", access=visual, successes=(True, False, False, False)),
    ]
    rows = summarize_rows(results)
    json.dumps(rows)  # plain data
    hold = next(r for r in rows if r["policy"] == "hold")
    assert hold["runs"] == 2 and hold["episodes"] == 4 and hold["successes"] == 2 and hold["success_rate"] == 0.5
    assert hold["ci_low"] < 0.5 < hold["ci_high"] and hold["access"] == "privileged" and hold["revision"] == 2
    assert {(r["policy"], r["task"], r["access"]) for r in rows} == {
        ("hold", "t", "privileged"),
        ("pi", "t", "privileged"),
        ("pi", "u", "privileged"),
        ("pi", "t", "visual"),
    }

    cells = matrix_cells(results)
    json.dumps(cells)
    assert cells["tiers"] == ["privileged", "visual"] and cells["tasks"] == ["t", "u"]
    methods = {m["method"]: m for m in cells["methods"]}
    assert methods["pi"]["family"] == "il" and methods["hold"]["family"] is None
    assert methods["pi"]["macro"]["privileged"] == {
        "macro_success_rate": 0.5,
        "tasks": 2,
        "episodes": 4,
        "partial": False,
    }
    assert methods["pi"]["macro"]["visual"]["partial"] is True, "scored on one of two tasks"
    assert methods["hold"]["macro"]["visual"] is None
    assert methods["pi"]["tasks"]["visual"]["t"]["episodes"] == 4 and "ci_low" in methods["pi"]["tasks"]["visual"]["t"]
    # the suite's task list widens what "partial" is judged against
    assert matrix_cells(results, tasks=["t", "u", "w"])["methods"][0]["macro"]["privileged"]["partial"] is True
    # the Markdown view says the same thing
    page = matrix(results)
    assert "| pi (il) | 0.500 (2 tasks, 4 ep) | 0.250* (1 tasks, 4 ep) |" in page
    # a cell that received incomparable results is mixed in both views
    other = make("pi")
    other.robots = ["other"]
    mixed = matrix_cells([make("pi"), other])
    assert mixed["methods"][0]["macro"]["privileged"] == {"mixed": True}
    assert mixed["methods"][0]["tasks"]["privileged"]["t"]["mixed"] is True


def test_evaluate_refuses_a_name_the_result_file_could_not_carry():
    env = _ScriptedEnv(1, schedule=[(1, 2, True)])
    policy = HoldPolicy()
    policy.name = "Diffusion Policy v2"  # a space: validate_result would refuse the saved file after the run
    with pytest.raises(ValueError, match=r"policy name 'Diffusion Policy v2' is not a result-file name"):
        evaluate(env, policy, EvalProtocol(episodes=1))
    with pytest.raises(ValueError, match=r"task name 'my task' is not"):
        evaluate(env, HoldPolicy(), EvalProtocol(episodes=1), task_name="my task")


def test_demo_file_is_resolved_by_the_loaders_rule(tmp_path, monkeypatch):
    """A directory's demo file is whatever the loader would pick (``<robot>_v2.pkl`` too), not only ``_v2.pkl.gz``."""
    from metasim.bench.evaluator import _demo_file
    from metasim.utils.trajectory import resolve_demo_file

    folder = tmp_path / "roboverse_data" / "trajs" / "t" / "v2"
    folder.mkdir(parents=True)
    (folder / "bot_v2.pkl").write_bytes(b"demo")
    monkeypatch.chdir(tmp_path)
    configured, path = resolve_demo_file("roboverse_data/trajs/t/v2", ["bot"])
    assert configured == "roboverse_data/trajs/t/v2/bot_v2.pkl" and path.resolve() == folder / "bot_v2.pkl"
    assert resolve_demo_file("roboverse_data/trajs/t/v2", ["other"]) is None
    configured, path = resolve_demo_file("roboverse_data/trajs/t/v2/bot_v2.pkl", [])
    assert configured == "roboverse_data/trajs/t/v2/bot_v2.pkl" and path.resolve() == folder / "bot_v2.pkl"
    # ROBOVERSE_DATA_DIR replaces the roboverse_data/ root for directories as it does for files
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.setenv("ROBOVERSE_DATA_DIR", str(tmp_path / "roboverse_data"))
    assert resolve_demo_file("roboverse_data/trajs/t/v2", ["bot"])[1].resolve() == folder / "bot_v2.pkl"
    env = _ScriptedEnv(1, schedule=[(1, 2, True)])
    env.traj_filepath = "roboverse_data/trajs/t/v2"
    env.scenario = SimpleNamespace(robots=[SimpleNamespace(name="bot")])
    note = _demo_file(env)
    assert note["path"] == "roboverse_data/trajs/t/v2/bot_v2.pkl" and note["bytes"] == 4 and len(note["sha256"]) == 64


def test_evaluate_records_out_of_limit_initial_states_in_the_result():
    """A pool whose states put a joint outside its limits is scored, but the result says so and cannot be submitted."""
    good = {**_state(0), "robots": {"bot": {"dof_pos": {"j0": 0.5, "j1": 0.0}}}}
    bad = {**_state(1), "robots": {"bot": {"dof_pos": {"j0": 1.5, "j1": 0.0}}}}
    env = _limited_env([good, bad])
    result = evaluate(env, HoldPolicy(), EvalProtocol(episodes=2))
    assert result.notes["instance_problems"] == ["instance 1: bot.j0=1.500 outside [0.000, 1.000]"]
    validate_result(result.to_dict())
    env = _limited_env([good, good])
    assert "instance_problems" not in evaluate(env, HoldPolicy(), EvalProtocol(episodes=2)).notes
