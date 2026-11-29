"""Task instances: the fixed initial conditions an evaluation runs on.

A benchmark number is only comparable when every submission starts from the same conditions. An
instance is one initial state (plus the demo actions that were recorded from it, when there are
any) with a content-addressed id, so a result can say *which* conditions it was scored on and a
second machine can draw the same ones. The pool comes from the task itself: its demo trajectory
file when it has one (``traj_filepath``), otherwise the task's own per-env initial states; a task
with neither is evaluated from its default reset, and the instance then carries only its seed.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .prompts import PromptBank
from .protocol import PROTOCOL_REVISION, EvalProtocol


def _canonical(value: Any) -> Any:
    """Nested state → JSON-able structure with a fixed key order and float32-rounded numbers."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float32).round(6).tolist()
    if isinstance(value, dict):
        return {str(k): _canonical(value[k]) for k in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in value):
            return np.asarray(value, dtype=np.float32).round(6).tolist()  # a plain list of numbers == a tensor
        return [_canonical(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (np.number, int, float)):
        return float(np.float32(value).round(6))
    return repr(value)


def hash_state(state: Any) -> str:
    """SHA-256 of a nested initial state (dict of tensors / floats), stable across devices and dtypes."""
    payload = json.dumps(_canonical(state), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class TaskInstance:
    """One initial condition to evaluate from."""

    index: int
    """Index into the task's instance pool; with an empty pool, the episode number."""
    seed: int
    state: Any | None = None
    """A nested initial state accepted by ``env.reset(states=[state], env_ids=[i])``; ``None`` = default reset."""
    actions: list | None = None
    """Demo actions recorded from ``state`` (the replay baseline consumes them); ``None`` when unknown."""
    state_hash: str = ""
    prompt: str | None = None
    """The instruction this episode is given (``EvalProtocol.prompt_split``); ``None`` for a task without one."""
    prompt_variant: str | None = None
    """Which entry of the task's prompt bank ``prompt`` is (``"canonical"``, ``"train_03"``, ``"heldout_01"``)."""

    @property
    def instance_id(self) -> str:
        """``index:seed:hash12`` — the id written into results."""
        return f"{self.index}:{self.seed}:{self.state_hash[:12] or 'default'}"


def instance_pool(env) -> list[TaskInstance]:
    """Every distinct initial condition the task ships, in file order, with their demo actions.

    Reads the demo file (``get_traj``) rather than ``env._initial_states``, because the task bases tile
    that list to ``num_envs`` and the distinct instances are lost in the process; a task without a demo
    file falls back to ``_initial_states`` (a list, or RLTaskEnv's ``TensorState`` batch) de-duplicated by
    content, so the pool does not change with ``num_envs``. The pool is cached on the env (``_bench_instance_pool``): the demo file is read once
    per env, however many times it is evaluated (the task's own ``__init__`` read it once more already).
    """
    cached = getattr(env, "_bench_instance_pool", None)
    if cached is not None:
        return list(cached)
    pool = _build_instance_pool(env)
    try:
        env._bench_instance_pool = tuple(pool)
    except AttributeError:
        pass  # an env that forbids new attributes is simply not cached
    return pool


def _build_instance_pool(env) -> list[TaskInstance]:
    traj = getattr(env, "traj_filepath", None)
    scenario = getattr(env, "scenario", None)
    robots = list(getattr(scenario, "robots", []) or [])
    if traj and robots:
        from metasim.utils.demo_util import get_traj

        robot = robots[0] if len(robots) == 1 else robots
        try:
            init_states, all_actions, _ = get_traj(traj, robot, getattr(env, "handler", None))
        except FileNotFoundError as err:
            # a task that names a demo file nobody has recorded yet (``bench record`` is about to): the pool is the
            # task's own initial states, exactly as for a task without demos
            from loguru import logger as log

            log.warning(
                f"{type(env).__name__}: no demo file at {traj} ({err}); evaluating from the task's own initial states"
            )
            return []
        except (KeyError, ValueError) as err:
            names = [r.name for r in robots]
            raise ValueError(
                f"{type(env).__name__}: cannot build the instance pool for robot(s) {names} from {traj}: {err}. "
                "The demo file has no entry for this robot, so there are no recorded instances to evaluate on; "
                "pick a robot the task ships demos for."
            ) from err
        actions = list(all_actions) + [None] * len(init_states)
        return [
            TaskInstance(index=i, seed=0, state=s, actions=list(a) if a is not None else None, state_hash=hash_state(s))
            for i, (s, a) in enumerate(zip(init_states, actions, strict=False))
        ]
    states = getattr(env, "_initial_states", None)
    if states is not None and not isinstance(states, list) and hasattr(states, "robots"):
        # RLTaskEnv keeps its initial states as one TensorState batch; back to one nested dict per env.
        # An empty batch (a scene-MJCF task with no named robot or object) has no instances to offer.
        from metasim.utils.state import state_tensor_to_nested

        if not getattr(states, "robots", None) and not getattr(states, "objects", None):
            return []
        states = state_tensor_to_nested(env.handler, states)
    if isinstance(states, list) and states:
        pool, seen = [], set()
        for s in states:
            h = hash_state(s)
            if h in seen:
                continue
            seen.add(h)
            pool.append(TaskInstance(index=len(pool), seed=0, state=s, state_hash=h))
        return pool
    return []


def pool_fingerprint(pool: list[TaskInstance]) -> str | None:
    """SHA-256 over the pool's initial states and demo actions, in order; ``None`` for an empty pool.

    Written into every result (``notes["instance_pool_hash"]``) and part of what makes two results comparable:
    the same task evaluated on another demo file, or on a re-recorded one, is another experiment.
    """
    if not pool:
        return None
    digest = hashlib.sha256()
    for inst in pool:
        digest.update(inst.state_hash.encode())
        digest.update(b"|")
        digest.update((hash_state(inst.actions) if inst.actions else "-").encode())
        digest.update(b"\n")
    return digest.hexdigest()


def expects_instances(env) -> bool:
    """Whether the task names a demo file, i.e. whether an empty pool means the file is missing, not that there are none."""
    return bool(getattr(env, "traj_filepath", None)) and bool(getattr(getattr(env, "scenario", None), "robots", None))


def demo_budget(pool: list[TaskInstance], *, factor: float, quantile: float = 0.75) -> int | None:
    """``ceil(factor x quantile(demo lengths))`` over the pool's instances that carry demo actions.

    ``None`` when no instance has demo actions (the caller then keeps the task's own cap).
    """
    lengths = [len(inst.actions) for inst in pool if inst.actions]
    if not lengths:
        return None
    return max(1, math.ceil(factor * float(np.quantile(np.asarray(lengths, dtype=np.float64), quantile))))


def plan_instances(
    pool: list[TaskInstance], protocol: EvalProtocol, *, prompts: PromptBank | None = None, task: str = ""
) -> list[TaskInstance]:
    """The instances of one run, in episode order, each with its episode seed and instruction.

    Explicit ``protocol.instances`` are taken as given (and must exist in the pool); otherwise the
    pool is cycled from index 0 so ``episodes <= len(pool)`` sees every instance once. An empty pool
    yields seed-only instances. With a prompt bank, episode ``i`` gets ``prompts.draw(task=task,
    episode=i, seed=seed + i, split=protocol.prompt_split)``; a held-out split without a bank is refused.
    A protocol of an older :data:`~metasim.bench.protocol.PROTOCOL_REVISION` is refused: its results can
    be read, but this evaluator does not reproduce the rules they were run under.
    """
    if protocol.revision != PROTOCOL_REVISION:
        raise ValueError(
            f"protocol revision {protocol.revision} cannot be run by this MetaSim (it implements revision "
            f"{PROTOCOL_REVISION}); build the protocol afresh instead of re-using one read from an old result"
        )
    if prompts is None and protocol.prompt_split == "heldout":
        raise ValueError(f"{task or 'the task'} has no prompt bank; prompt_split='heldout' has nothing to draw from")
    planned: list[TaskInstance] = []
    if protocol.instances is not None:
        if not pool:
            raise ValueError("protocol names explicit instances but the task has no instance pool")
        bad = [i for i in protocol.instances if i >= len(pool)]
        if bad:
            raise ValueError(f"instance indices {bad} are outside the pool of {len(pool)}")
        chosen = [pool[i] for i in protocol.instances]
    elif pool:
        # episode i always runs pool[i % len(pool)]: the seed drives the simulator's randomness only, so no seed
        # starts the cycle on the easy instances; pooling runs under different seeds repeats the instances with
        # other noise, which is what more trials of the same experiment means
        chosen = [pool[i % len(pool)] for i in range(protocol.episodes)]
    else:
        chosen = [TaskInstance(index=i, seed=0) for i in range(protocol.episodes)]
    for episode, inst in enumerate(chosen):
        seed = protocol.seed + episode
        drawn = prompts.draw(task=task, episode=episode, seed=seed, split=protocol.prompt_split) if prompts else None
        planned.append(
            TaskInstance(
                index=inst.index,
                seed=seed,
                state=inst.state,
                actions=inst.actions,
                state_hash=inst.state_hash,
                prompt=drawn.prompt if drawn else None,
                prompt_variant=drawn.variant if drawn else None,
            )
        )
    return planned


JOINT_LIMIT_TOL = 1e-4
"""How far outside a joint limit a recorded initial state may sit and still be physical: recorded states went through
float32, so a gripper closed at its 0.04 m limit comes back as 0.0400013 (the RLBench close_box demos). 0.1 mm or
0.1 mrad is round-off; the states this check exists for are off by whole radians (1.0 in a 0 to 0.04 range)."""


def validate_instances(env, instances: list[TaskInstance]) -> list[str]:
    """The initial states a task ships must be physical: every robot joint inside its limits.

    An out-of-range joint (a Franka finger at 1.0 when its range is 0 to 0.04) is resolved differently by
    every consumer of the state: one backend clamps, another settles for a few steps, a third leaves it
    penetrating; the same demo then replays to different outcomes in the gate and in the data pipeline.
    Returns one line per problem (``"instance 3: franka.panda_finger_joint1=1.000 outside [0.000, 0.040]"``),
    empty when every state is inside the limits. States without a robot entry and robots without declared
    limits are not judged.
    """
    robots = {r.name: r for r in (getattr(getattr(env, "scenario", None), "robots", None) or [])}
    problems: list[str] = []
    for inst in instances:
        state = inst.state
        if not isinstance(state, dict):
            continue
        entries = state.get("robots") if isinstance(state.get("robots"), dict) else state
        for name, cfg in robots.items():
            limits = getattr(cfg, "joint_limits", None) or {}
            entry = entries.get(name) if isinstance(entries, dict) else None
            dof = entry.get("dof_pos") if isinstance(entry, dict) else None
            if not limits or not isinstance(dof, dict):
                continue
            for joint, value in dof.items():
                lo_hi = limits.get(joint)
                if lo_hi is None:
                    continue
                try:
                    q = float(value.item() if hasattr(value, "item") else value)
                except (TypeError, ValueError):
                    continue
                lo, hi = float(lo_hi[0]), float(lo_hi[1])
                if not (lo - JOINT_LIMIT_TOL <= q <= hi + JOINT_LIMIT_TOL):
                    problems.append(f"instance {inst.index}: {name}.{joint}={q:.3f} outside [{lo:.3f}, {hi:.3f}]")
    return problems
