"""The one evaluation loop: harness-owned, protocol-scored, provenance-stamped.

``evaluate`` drives any ``BaseTaskEnv`` (auto-resetting or not) with any :class:`Policy` over the
instances a protocol plans, reads the task's per-step ``info["success"]``, and returns a
:class:`BenchmarkResult`. Every evaluation script in the tree should be a thin caller of this
function, so that "success rate" means one thing.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import math
import secrets
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import torch
from loguru import logger as log

from metasim.utils.log import warn_once

from .access import AccessProfile, restrict_observation, usage_report
from .instances import (
    TaskInstance,
    demo_budget,
    expects_instances,
    instance_pool,
    plan_instances,
    pool_fingerprint,
    validate_instances,
)
from .policy import Policy, PolicyContext, PolicyError
from .prompts import DRAW_REVISION, task_prompt_bank
from .protocol import EvalProtocol
from .result import NAME_PATTERN, BenchmarkResult, EpisodeResult


@dataclasses.dataclass
class _Running:
    """Book-keeping for an episode in flight."""

    episode: int
    instance: TaskInstance
    seed: int
    """The seed the env was given by the reset that started this episode (see :func:`evaluate`)."""
    flags: list[bool] = dataclasses.field(default_factory=list)
    steps: int = 0
    return_sum: float = 0.0
    non_finite: int = 0
    """Step rewards that were not finite (left out of ``return_sum``, which is then reported as ``None``)."""
    started_at: float = 0.0
    """``time.perf_counter()`` when the episode was ready to act, for ``EpisodeResult.wall_time_s``."""
    policy_time_s: float = 0.0
    """Seconds spent inside ``policy.reset`` / ``policy.act`` for this episode: the access tier's budget runs on this."""


def _declared_action_box(env) -> tuple[list[float], list[float]] | None:
    """``env.action_space`` as ``(low, high)`` lists when it is a non-empty, finite 1-D Box; else None.

    ``BaseTaskEnv`` declares an empty Box by default (its actions are joint targets in handler order,
    bounded by the joint limits); the manager-based RL env declares the normalised box the learner
    acts in, which may have fewer slots than the robot has joints (one actuator of two).
    """
    try:
        space = env.action_space
    except Exception:  # a task whose space needs a live property the stub lacks: fall back to joint limits
        return None
    low = getattr(space, "low", None)
    high = getattr(space, "high", None)
    shape = getattr(space, "shape", None)
    if low is None or high is None or not shape or len(shape) != 1 or shape[0] == 0:
        return None
    low_l = [float(v) for v in low.reshape(-1)]
    high_l = [float(v) for v in high.reshape(-1)]
    if any(v in (float("inf"), float("-inf")) for v in low_l + high_l):
        return None
    return low_l, high_l


def build_context(env, protocol: EvalProtocol, *, max_episode_steps: int | None = None) -> PolicyContext:
    """The :class:`PolicyContext` of ``env``: joint order, limits and defaults from the robot configs.

    ``max_episode_steps`` is the cap the evaluator applies when it differs from the protocol's own
    (a demo-derived budget); by default the protocol's cap, else the task's.

    The action bounds are the env's declared ``action_space`` when the env maps actions itself
    (``actions_are_joint_targets`` is False) and declares a finite one; otherwise the joint limits in
    action order, with the robots' default joint positions as the "hold" action.
    """
    handler = env.handler
    scenario = env.scenario
    robots = list(getattr(scenario, "robots", []) or [])
    joint_names = handler.get_action_joint_names()
    low, high, default = [], [], []
    default_joint_positions: dict[str, dict[str, float]] = {}
    by_name = {r.name: r for r in robots}
    for robot_name, joints in joint_names.items():
        cfg = by_name.get(robot_name)
        limits = getattr(cfg, "joint_limits", None) or {}
        defaults = getattr(cfg, "default_joint_positions", None) or {}
        default_joint_positions[robot_name] = {j: float(defaults.get(j, 0.0)) for j in joints}
        for j in joints:
            lo, hi = limits.get(j, (-float("inf"), float("inf")))
            low.append(float(lo))
            high.append(float(hi))
            default.append(float(defaults.get(j, 0.0)))
    device = torch.device(getattr(env, "device", None) or handler.device)
    cap = max_episode_steps or protocol.max_episode_steps or int(getattr(env, "max_episode_steps", 0) or 0)
    box = None if getattr(env, "actions_are_joint_targets", True) else _declared_action_box(env)
    if box is not None:
        low, high = box
        default = [(lo + hi) / 2.0 for lo, hi in zip(low, high, strict=True)]  # "hold" = the middle of the box
    return PolicyContext(
        task=type(env).__name__,
        simulator=str(getattr(scenario, "simulator", "")),
        robots=[r.name for r in robots],
        num_envs=int(env.num_envs),
        device=device,
        seed=protocol.seed,
        max_episode_steps=cap,
        action_joint_names={k: list(v) for k, v in joint_names.items()},
        action_low=torch.tensor(low, dtype=torch.float32, device=device),
        action_high=torch.tensor(high, dtype=torch.float32, device=device),
        default_action=torch.tensor(default, dtype=torch.float32, device=device),
        default_joint_positions=default_joint_positions,
        # under a train / held-out split the instruction of an episode is its instance's prompt; a canonical
        # text here would let a policy that reads the context run every episode on the training text
        instruction=None
        if protocol.prompt_split != "canonical"
        else (getattr(env, "task_desc", None) or (bank.canonical if (bank := task_prompt_bank(env)) else None)),
        # for adapters that need the robot configs or the camera set-up; below "privileged" the object
        # list goes with the object states (names and default poses are state too)
        extras={"scenario": _policy_scenario(scenario, protocol.access)},
        access=protocol.access.to_dict() if protocol.access != AccessProfile() else None,
    )


def _policy_scenario(scenario, access: AccessProfile):
    """``scenario`` as a restricted tier may see it: a copy without ``objects``.

    The scenario itself when the tier is unrestricted or the scenario has no object list.
    """
    if not access.restricts_observation or not hasattr(scenario, "objects"):
        return scenario
    if dataclasses.is_dataclass(scenario) and not isinstance(scenario, type):
        return dataclasses.replace(scenario, objects=[])
    stripped = copy.copy(scenario)
    stripped.objects = []
    return stripped


def _policy_instance(inst: TaskInstance, access: AccessProfile, *, episode: int, nonce: str) -> TaskInstance:
    """``inst`` as the tier allows ``policy.reset`` to see it.

    Below "privileged" the initial state and the demo actions are removed, and so is the instance's identity
    (pool index, seed, state hash): the pool is the task's public demo file, so an index would let a policy look
    the initial state up offline. The policy gets an opaque per-run handle instead (``index``), different on every
    run, so nothing can be memorised against it either.
    """
    if not access.restricts_observation:
        return inst
    handle = int.from_bytes(hashlib.blake2b(f"{nonce}:{episode}".encode(), digest_size=4).digest(), "big")
    return dataclasses.replace(inst, index=handle, seed=0, state=None, actions=None, state_hash="")


def _reset_kwargs(env) -> set[str]:
    """Which of ``states`` / ``env_ids`` / ``seed`` the env's ``reset`` accepts (``**kwargs`` accepts all)."""
    try:
        params = inspect.signature(env.reset).parameters
    except (TypeError, ValueError):
        return {"states", "env_ids", "seed"}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {"states", "env_ids", "seed"}
    return {"states", "env_ids", "seed"} & set(params)


def _reset(env, env_ids: list[int], states: list | None, seed: int):
    """``env.reset`` of ``env_ids``, from ``states`` (a full batch, one row per env slot) or the defaults.

    The full-batch form is the one every backend reads the same way: row ``k`` belongs to env ``k``
    and only the rows of ``env_ids`` are written (``ParallelSimWrapper._set_states`` documents the
    rule; Genesis and Isaac Gym index the list by env id). Returns what ``env.reset`` returned.
    """
    accepted = _reset_kwargs(env)
    kwargs: dict[str, Any] = {}
    if "env_ids" in accepted:
        kwargs["env_ids"] = env_ids
    elif env_ids != list(range(env.num_envs)):
        raise TypeError(f"{type(env).__name__}.reset() takes no `env_ids`; it can only be evaluated with num_envs=1")
    if states is not None:
        if "states" not in accepted:
            raise TypeError(
                f"{type(env).__name__}.reset() takes no `states`, so it cannot start from an explicit task "
                "instance; evaluate it with an empty instance pool (default resets) or add `states` to its reset"
            )
        kwargs["states"] = states
    if "seed" in accepted:
        kwargs["seed"] = seed
    else:
        warn_once(("bench.reset_no_seed", type(env)), f"{type(env).__name__}.reset() takes no seed; seeding skipped")
    return env.reset(**kwargs)


def _fresh_obs(env):
    """The observation rebuilt through the task's ``_observation`` hook from the handler state."""
    return env._observation(env.handler.get_states(mode="tensor"))


def _obs_after_reset(env, returned, covered_all: bool, previous_obs):
    """The full observation after a reset.

    What ``reset`` returned when one call covered every env (a single env, or an auto-resetting env,
    whose ``reset`` reads the whole batch); otherwise the observation rebuilt from the handler state
    through ``_observation``. For an env whose ``step`` returns something else than ``_observation``
    does (a native wrapper returning its own tensor or dict), that rebuild differs in type from the step
    observation: say so once rather than hand the policy the wrong thing silently.
    """
    if covered_all and isinstance(returned, tuple) and returned:
        return returned[0]
    fresh = _fresh_obs(env)
    if previous_obs is not None and type(previous_obs) is not type(fresh):
        warn_once(
            ("bench.obs_type_after_reset", type(env)),
            f"{type(env).__name__}: step() returns {type(previous_obs).__name__} observations but a partial reset "
            f"can only be rebuilt through _observation() ({type(fresh).__name__}); the first observation of an "
            "episode started mid-run has that type. Evaluate with num_envs=1 to avoid it.",
        )
    return fresh


def _step_to_host(terminated, time_out, success, reward, num_envs: int):
    """The four per-step vectors as host lists in one device-to-host copy when they are tensors on one device."""
    tensors = [terminated, time_out, success, reward]
    if (
        all(isinstance(t, torch.Tensor) and t.numel() == num_envs for t in tensors)
        and len({t.device for t in tensors}) == 1
    ):
        packed = torch.stack([t.reshape(-1).to(torch.float64) for t in tensors]).cpu().tolist()
        return [bool(v) for v in packed[0]], [bool(v) for v in packed[1]], [bool(v) for v in packed[2]], packed[3]
    return (
        _as_bools(terminated, num_envs),
        _as_bools(time_out, num_envs),
        _as_bools(success, num_envs),
        _as_floats(reward, num_envs),
    )


def _per_env(value, num_envs: int, cast, what: str) -> list:
    """``value`` as one ``cast`` per env; a scalar (a native env's ``{"success": True}``, reward ``1.0``) is broadcast."""
    if isinstance(value, torch.Tensor):
        value = value.reshape(-1).tolist()
    elif isinstance(value, (bool, int, float)) or value is None:
        value = [value] * num_envs
    elif hasattr(value, "tolist"):
        value = list(value.reshape(-1).tolist()) if hasattr(value, "reshape") else list(value.tolist())
    out = [cast(v) for v in value]
    if len(out) == 1 and num_envs > 1:
        out = out * num_envs
    if len(out) != num_envs:
        raise ValueError(f"expected one {what} per env ({num_envs}), got {len(out)}")
    return out


def _as_bools(value, num_envs: int) -> list[bool]:
    return _per_env(value, num_envs, lambda v: bool(v), "flag")


def _as_floats(value, num_envs: int) -> list[float]:
    return _per_env(value, num_envs, lambda v: float(v), "reward")


def _step_success(env, info: Any, terminated):
    """``info["success"]`` of the step (unconverted); the ``success_is_termination`` reading for envs that predate it."""
    if isinstance(info, dict) and "success" in info:
        return info["success"]
    warn_once(
        ("bench.no_success_info", type(env)),
        f"{type(env).__name__}.step() reports no info['success']; scoring "
        + ("`terminated` as success" if getattr(env, "success_is_termination", True) else "every step as not succeeded")
        + " (see BaseTaskEnv.success_is_termination)",
    )
    if getattr(env, "success_is_termination", True):
        return terminated
    return False


def evaluate(
    env,
    policy: Policy,
    protocol: EvalProtocol,
    *,
    policy_info: dict[str, Any] | None = None,
    on_episode: Callable[[EpisodeResult], None] | None = None,
    task_name: str | None = None,
    on_observation: Callable[[Any, dict[int, int]], None] | None = None,
    allow_default_instances: bool = False,
    max_policy_errors: int = 3,
) -> BenchmarkResult:
    """Score ``policy`` on ``env`` under ``protocol``.

    Args:
        env: A launched task env (``BaseTaskEnv`` or ``RLTaskEnv`` subclass).
        policy: Anything satisfying :class:`Policy`.
        protocol: Episode count, scoring rule, seed, instance selection.
        policy_info: Extra fields for the result's ``policy`` record (``checkpoint``, ``checkpoint_sha256``,
            hyper-parameters). ``name`` and ``kind`` are filled from the policy when absent.
        on_episode: Called with every finished :class:`EpisodeResult` (progress bars, streaming logs).
        task_name: The registry name of the task (the class name is used when not given).
        on_observation: Called with every observation the policy is about to act on (after the resets that
            start episodes and after every step) and ``{env slot: episode index}`` for the slots that are
            scoring an episode at that moment; idle slots are absent. Video recorders and observation logs
            hang here (:class:`metasim.bench.video.EpisodeVideoRecorder`); the hook sees the full observation,
            not the access-restricted one the policy gets.
        allow_default_instances: A task that names a demo file whose instances cannot be loaded is refused
            (a run on default resets would pool with runs on the real instances); ``bench record``, which exists
            to create that file, passes ``True`` and evaluates from the task's own initial states.
        max_policy_errors: A :class:`~metasim.bench.PolicyError` from ``policy.act`` (a served policy's time-out
            or 5xx, an adapter's crash) ends every episode in flight as a time-out with ``policy_error`` set and
            the run goes on; after this many consecutive failures the error propagates and no result is written.
            A failure in ``policy.reset`` always propagates.

    Seeding: a handler's ``set_seed`` is one RNG for the whole batch, so the episodes started by one
    reset call share a seed, the lowest planned seed among them (``protocol.seed + episode``); with
    ``num_envs=1`` that is exactly ``seed + i`` for episode ``i``. ``EpisodeResult.seed`` records the
    seed the reset that started the episode was given, never a seed that was not applied. Runs are
    reproducible for a given ``num_envs``, which is therefore part of what makes results comparable
    (``notes["seeding"]`` says which mode applied); the official protocol of a suite is ``num_envs=1``.

    Budget: the access tier's ``wall_time_s`` is judged on the time spent inside the policy (``reset`` and
    ``act``), recorded per episode as ``policy_time_s``; simulator stepping, rendering and recording hooks
    are not charged to the policy. ``wall_time_s`` stays the episode's full wall clock.

    Returns:
        The run, with one row per planned episode. Env slots beyond the remaining plan keep stepping
        (the policy still acts for them) but are not scored.
    """
    started = time.perf_counter()
    num_envs = int(env.num_envs)
    success_defined = bool(getattr(env, "defines_success", True))
    if not success_defined:
        log.warning(
            f"bench: {type(env).__name__} defines no success signal (success_is_termination is False and "
            "_success is not overridden); every episode will score as not succeeded"
        )
    pool = instance_pool(env)
    name = task_name or type(env).__name__
    robot_names = [r.name for r in (getattr(getattr(env, "scenario", None), "robots", None) or [])]
    _check_names(name, robot_names, getattr(policy, "name", type(policy).__name__))
    if not pool and expects_instances(env) and not allow_default_instances:
        raise ValueError(
            f"{name}: no demo file at {env.traj_filepath} could be read, so its instances are unknown; a run on default "
            "resets would not be comparable with runs on the recorded instances. Download the demos, pass --demos, or "
            "record them with `bench record` (which evaluates from the task's own initial states on purpose)"
        )
    instance_problems = validate_instances(env, pool)
    if instance_problems:
        log.warning(
            f"bench: {len(instance_problems)} instance(s) of {name} start outside the robot's joint limits; the result "
            f"records them (notes.instance_problems) and cannot enter the leaderboard. First: {instance_problems[0]}"
        )
    bank = task_prompt_bank(env)
    plan = plan_instances(pool, protocol, prompts=bank, task=name)
    task_cap = int(getattr(env, "max_episode_steps", 0) or 0)
    cap, cap_source = protocol.max_episode_steps, "protocol" if protocol.max_episode_steps else "task"
    if protocol.demo_budget_factor is not None:
        cap = demo_budget(pool, factor=protocol.demo_budget_factor, quantile=protocol.demo_budget_quantile)
        cap_source = "demos" if cap is not None else "task"
        if cap is None:
            log.warning(f"bench: {name} has no demo actions to derive a budget from; the task's own cap applies")
    if cap is not None and task_cap and cap > task_cap:
        # the task ends episodes first: report the cap that actually applied, whichever way the longer one was asked
        warn_once(
            ("bench.cap_over_task_cap", name, cap_source),
            f"bench: {name}'s {cap_source} cap ({cap} steps) exceeds the task's own time-out ({task_cap}); the task "
            f"ends episodes first, so the effective cap is {task_cap}",
        )
        cap, cap_source = task_cap, f"task (below the {'demo budget' if cap_source == 'demos' else 'protocol cap'})"
    ctx = build_context(env, protocol, max_episode_steps=cap)
    auto_reset = bool(getattr(env, "auto_reset", False))
    access = protocol.access
    if num_envs > 1 and access.wall_time_s is not None:
        warn_once(
            ("bench.wall_time_shared", name),
            f"bench: access profile {access.name!r} sets a per-episode policy-time budget but num_envs={num_envs}; "
            "one policy call serves the whole batch, so its time is charged to every episode in flight and a budget "
            "is only comparable between runs with the same num_envs (use num_envs=1 for a fair budget)",
        )
    if num_envs > 1 and access.budgets:
        warn_once(
            ("bench.usage_shared", name),
            f"bench: access profile {access.name!r} sets usage budgets but num_envs={num_envs}; usage is pooled "
            "over every policy call, including the env slots that step idle while the plan drains, and divided "
            "by the scored episodes, so the per-episode means overstate a batch (use num_envs=1 for a fair budget)",
        )

    queue: deque[tuple[int, TaskInstance]] = deque(enumerate(plan))
    running: dict[int, _Running] = {}
    results: list[EpisodeResult] = []
    non_finite_total = [0]
    nonce = secrets.token_hex(8)  # per-run salt of the opaque instance handles a restricted policy sees
    consecutive_errors = 0
    policy_errors = 0

    def finish(env_id: int, run: _Running, *, terminated: bool, time_out: bool, over_time: bool, error: str | None):
        """Close the episode in ``env_id`` with the protocol's verdict over the steps it took."""
        first_hit = next((i + 1 for i, f in enumerate(run.flags) if f), None)
        episode = EpisodeResult(
            index=run.episode,
            env_id=env_id,
            instance_index=run.instance.index,
            instance_id=run.instance.instance_id,
            seed=run.seed,
            success=protocol.episode_success(run.flags),
            steps=run.steps,
            terminated=terminated,
            time_out=time_out,
            return_sum=None if run.non_finite else run.return_sum,
            first_success_step=first_hit,
            prompt=run.instance.prompt,
            prompt_variant=run.instance.prompt_variant,
            wall_time_s=time.perf_counter() - run.started_at,
            over_budget=over_time or None,
            policy_time_s=run.policy_time_s,
            policy_error=error,
        )
        non_finite_total[0] += run.non_finite
        results.append(episode)
        if on_episode is not None:
            on_episode(episode)
        del running[env_id]

    slot_state: list[Any] = [None] * num_envs  # the explicit state each slot last started from, for full batches

    def start(env_ids: list[int], obs_before):
        """Hand the next planned instances to ``env_ids`` and reset those slots (one batched, seeded call).

        Slots with nothing left to run are put back to the task's default state in the same call (an
        auto-resetting env already did that itself) rather than left mid-episode; they are never scored.
        Returns the observation to act on next, or ``obs_before`` when nothing was reset.
        """
        started: list[tuple[int, int, TaskInstance]] = []
        for env_id in env_ids:
            if not queue:
                break
            episode, inst = queue.popleft()
            started.append((env_id, episode, inst))
        seed = min((inst.seed for _, _, inst in started), default=protocol.seed)
        for env_id, episode, inst in started:
            running[env_id] = _Running(episode=episode, instance=inst, seed=seed, started_at=time.perf_counter())
            slot_state[env_id] = inst.state
        started_ids = [env_id for env_id, _, _ in started]
        if started_ids:
            t0 = time.perf_counter()
            visible = [_policy_instance(inst, access, episode=episode, nonce=nonce) for _, episode, inst in started]
            policy.reset(started_ids, visible, ctx)
            spent = time.perf_counter() - t0
            for env_id in started_ids:
                running[env_id].policy_time_s += spent
        idle = [i for i in env_ids if i not in started_ids]
        explicit = [i for i in started_ids if slot_state[i] is not None]
        default = [i for i in started_ids if slot_state[i] is None] + ([] if auto_reset else idle)
        calls = 0
        returned = None
        if explicit:
            filler = next(s for s in slot_state if s is not None)
            batch = [s if s is not None else filler for s in slot_state]  # rows outside env_ids are not written
            returned = _reset(env, explicit, batch, seed)
            calls += 1
        if default:
            returned = _reset(env, default, None, seed)
            calls += 1
        now = time.perf_counter()  # the wall-clock budget starts once the episode is ready to act
        for env_id in started_ids:
            running[env_id].started_at = now
        if calls == 0:
            return obs_before
        covered_all = calls == 1 and (sorted(explicit or default) == list(range(num_envs)) or auto_reset)
        return _obs_after_reset(env, returned, covered_all, obs_before)

    def observed(obs, slots: list[int] | None = None) -> None:
        """Hand ``obs`` to ``on_observation`` for the scoring slots (``slots`` narrows it to the ones just reset)."""
        if on_observation is not None:
            chosen = running.items() if slots is None else ((i, running[i]) for i in slots if i in running)
            on_observation(obs, {env_id: run.episode for env_id, run in chosen})

    obs = start(list(range(num_envs)), None)
    observed(obs)

    while running:
        t0 = time.perf_counter()
        try:
            actions = policy.act(restrict_observation(obs, access), ctx)
        except PolicyError as err:
            # the policy, not the harness, failed: every episode it was acting for ends here as a time-out,
            # scored over the steps it took, and the run goes on until the failures look systematic
            spent = time.perf_counter() - t0
            consecutive_errors += 1
            policy_errors += 1
            message = f"{type(err).__name__}: {err}"
            log.warning(f"bench: policy failed ({message}); {len(running)} episode(s) end as time-outs")
            failed = list(running)
            for env_id in failed:
                running[env_id].policy_time_s += spent
                finish(env_id, running[env_id], terminated=False, time_out=True, over_time=False, error=message)
            if consecutive_errors >= max_policy_errors:
                raise PolicyError(
                    f"{consecutive_errors} consecutive policy failures (max_policy_errors={max_policy_errors}); "
                    f"last: {message}"
                ) from err
            if not queue and not running:
                break
            obs = start(failed, obs)
            observed(obs, failed)
            continue
        consecutive_errors = 0
        spent = time.perf_counter() - t0
        for run in running.values():
            run.policy_time_s += spent
        obs, reward, terminated, time_out, info = env.step(actions)
        observed(obs)  # the frame that ends an episode belongs to it: the hook runs before the slot is released
        term, tout, succ, rew = _step_to_host(
            terminated, time_out, _step_success(env, info, terminated), reward, num_envs
        )

        finished: list[int] = []
        for env_id, run in list(running.items()):
            run.steps += 1
            if math.isfinite(rew[env_id]):
                run.return_sum += rew[env_id]
            else:
                run.non_finite += 1
            run.flags.append(succ[env_id])
            over_time = access.wall_time_s is not None and run.policy_time_s > access.wall_time_s
            capped = (cap is not None and run.steps >= cap) or over_time
            if term[env_id] or tout[env_id] or capped:
                finish(
                    env_id,
                    run,
                    terminated=term[env_id],
                    time_out=tout[env_id] or (capped and not term[env_id]),
                    over_time=over_time,
                    error=None,
                )
                finished.append(env_id)

        if finished:
            if not queue and not running:
                break  # the plan is exhausted; nothing left to put the finished slots back into
            obs = start(finished, obs)
            observed(obs, finished)  # the slots still mid-episode already saw this step's frame

    results.sort(key=lambda e: e.index)
    policy_record = {"name": getattr(policy, "name", type(policy).__name__), "kind": type(policy).__qualname__}
    family = getattr(policy, "family", None)
    if isinstance(family, str) and family:
        policy_record["family"] = (
            family  # method family (vla / il / rl / agent / scripted / baseline) for cross-method reports
        )
    described = getattr(policy, "metadata", None)  # what the policy says identifies it (model id, weights revision)
    if isinstance(described, dict):
        policy_record.update({str(k): v for k, v in described.items() if k not in ("name", "kind", "family")})
    policy_record.update(policy_info or {})
    usage = _policy_usage(policy)
    if usage:
        policy_record["usage"] = usage
        policy_record["usage_source"] = "self-reported"  # the harness cannot see inside the policy; it records
    budget = usage_report(usage, access, len(results))
    provenance = _provenance(env, protocol.seed)
    scenario = env.scenario
    return BenchmarkResult(
        task=name,
        simulator=str(getattr(scenario, "simulator", "")),
        robots=ctx.robots,
        num_envs=num_envs,
        protocol=protocol.to_dict(),
        policy=policy_record,
        episodes=results,
        provenance=provenance,
        wall_time_s=time.perf_counter() - started,
        notes={
            "instance_pool": len(pool),
            "instance_pool_hash": pool_fingerprint(pool),
            **({"instance_problems": instance_problems} if instance_problems else {}),
            **({"demo_file": demo_file} if (demo_file := _demo_file(env)) else {}),
            "instruction": ctx.instruction or (bank.canonical if bank else None),
            "task_class": type(env).__qualname__,
            "success_defined": success_defined,
            "episode_cap": cap or (ctx.max_episode_steps or None),
            "episode_cap_source": cap_source,
            "task_cap": task_cap or None,
            "seeding": "per-episode" if num_envs == 1 else "per-batch",
            "access": access.name,
            # which of the tier's guarantees the harness enforced itself, and which only the policy can honour
            "access_enforced": ["observation", "cameras", "proprioception", "instance_identity", "wall_time_s"],
            "access_declared": ["tools", "memory", "llm_calls", "llm_tokens", "tool_calls"],
            **({"non_finite_rewards": non_finite_total[0]} if non_finite_total[0] else {}),
            **({"policy_errors": policy_errors} if policy_errors else {}),
            **({"budget": budget} if budget else {}),
            **({"prompt_draw_revision": DRAW_REVISION} if protocol.prompt_split != "canonical" else {}),
        },
    )


def _policy_usage(policy) -> dict[str, Any] | None:
    """``policy.usage()`` when the policy reports its tool / model consumption; a failure is logged, not raised."""
    usage = getattr(policy, "usage", None)
    if not callable(usage):
        return None
    try:
        report = usage()
    except Exception as err:  # the scores are in hand; a broken counter must not lose them
        log.warning(f"bench: policy.usage() failed ({type(err).__name__}: {err})")
        return None
    if not isinstance(report, dict):
        log.warning(f"bench: policy.usage() returned a {type(report).__name__}, not a dict; usage not recorded")
        return None
    clean: dict[str, Any] = {}
    for key, value in report.items():
        number = _usage_number(value)
        if number is None:
            log.warning(f"bench: policy.usage()[{key!r}] is {value!r}, not a finite number; dropped")
            continue
        clean[str(key)] = number
    return clean or None


def _usage_number(value: Any) -> int | float | None:
    """``value`` as a finite int / float (a one-element tensor or array counts), else ``None``."""
    if isinstance(value, bool):
        return int(value)
    if not isinstance(value, (int, float)):
        item = getattr(value, "item", None)
        try:
            value = item() if callable(item) else None
        except (TypeError, ValueError, RuntimeError):
            return None
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
    return value if math.isfinite(value) else None


def _check_names(task: str, robots: list[str], policy: str) -> None:
    """Refuse, before the first episode, a name the result file could not carry (``validate_result`` would refuse it)."""
    for what, value in (("task", task), ("policy", policy), *(("robot", r) for r in robots)):
        if not isinstance(value, str) or not NAME_PATTERN.match(value):
            raise ValueError(
                f"bench: the {what} name {value!r} is not a result-file name (letters, digits, `_ . + : - [ ]`, at most "
                "80 characters); rename it before running, the result could not be saved or loaded"
            )


def _demo_file(env) -> dict[str, Any] | None:
    """``{"path", "sha256", "bytes"}`` of the demo file the instances came from, or None when the task has none here.

    A task may name a directory (``trajs/<task>/v2``); the file is then the robot's own, found by the loader's rule.
    """
    traj = getattr(env, "traj_filepath", None)
    if not isinstance(traj, str) or not traj:
        return None
    from metasim.utils.trajectory import _sha256, resolve_demo_file

    robots = [r.name for r in (getattr(getattr(env, "scenario", None), "robots", None) or [])]
    found = resolve_demo_file(traj, robots)
    if found is None:
        return None
    configured, path = found
    return {"path": configured, "sha256": _sha256(path), "bytes": path.stat().st_size}


def _provenance(env, seed: int) -> dict[str, Any]:
    """``Provenance`` of the handler as a dict; a provenance failure must not lose the run."""
    try:
        from metasim.utils.trajectory import provenance_from_handler

        return dataclasses.asdict(provenance_from_handler(env.handler, seed=seed))
    except Exception as err:  # recorded, not raised: the scores are already in hand
        log.warning(f"bench: provenance not recorded ({type(err).__name__}: {err})")
        return {"error": f"{type(err).__name__}: {err}"}
