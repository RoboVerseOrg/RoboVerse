"""The evaluation protocol: how a task's per-step success flags become one verdict per episode.

A task reports whether its success predicate holds *right now* (``info["success"]``, see
``BaseTaskEnv.success_is_termination``). Whether an episode counts as solved when the predicate
was true once, at the final step, or for ``hold_steps`` consecutive steps is a property of the
*benchmark*, declared here once and written into every result, instead of being re-decided by
each evaluation script.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from .access import AccessProfile

SuccessRule = Literal["first", "final", "held"]
SUCCESS_RULES: tuple[str, ...] = ("first", "final", "held")
PromptSplit = Literal["canonical", "train", "heldout"]
PROMPT_SPLITS: tuple[str, ...] = ("canonical", "train", "heldout")
DEFAULT_EPISODES = 10

PROTOCOL_REVISION = 2
"""Revision of the evaluator semantics a protocol dict stands for, written into every result as ``protocol.revision``.

The same protocol fields can mean different experiments when the rules that turn them into episodes change, so the
rules carry a number and two results are only pooled (:func:`metasim.bench.result.result_key`) when it agrees:

1. instances were drawn round-robin starting at ``seed`` (a protocol dict without ``revision`` is this one);
2. episode ``i`` always runs ``pool[i % len(pool)]``; the seed drives randomness only and cannot choose instances.

A protocol of an older revision can be read (results stay loadable and comparable among themselves) but not run.
"""
KNOWN_REVISIONS: tuple[int, ...] = (1, 2)


@dataclass(frozen=True)
class EvalProtocol:
    """What an evaluation run consists of and how it is scored.

    Attributes:
        episodes: Number of episodes to score (default 10). Instances are drawn round-robin from the
            task's instance pool (``metasim.bench.instances``) unless ``instances`` names them, in which
            case the count is theirs.
        success_rule: ``"first"`` — solved if the predicate held at any step; ``"final"`` — solved if
            it held at the last step of the episode; ``"held"`` — solved if it held for
            ``hold_steps`` consecutive steps at some point.
        hold_steps: Run length for ``"held"``; ignored by the other rules.
        max_episode_steps: Cap on the episode length enforced by the evaluator; ``None`` leaves it to
            the task's own ``max_episode_steps`` / ``_time_out``. A cap shorter than the task's makes
            the evaluator end the episode as a time-out.
        seed: Base seed; episode ``i`` uses ``seed + i`` for the simulator's randomness. Which instance an
            episode runs is fixed by its position (``pool[i % len(pool)]``), so a seed cannot pick instances
            and two runs of the same protocol on the same task run the same instances in the same order.
        revision: Which evaluator rules the protocol was run under (:data:`PROTOCOL_REVISION`); results of
            different revisions are not pooled. Set automatically; only a protocol read back from an older
            result carries another value.
        instances: Explicit instance indices into the task's pool, one per episode (overrides the
            round-robin draw and ``episodes`` must equal its length when both are given).
        name: Free label written into the result (e.g. ``"libero-50x3"``).
        demo_budget_factor: Derive the episode cap from the task's demos: ``ceil(factor x`` the
            ``demo_budget_quantile`` quantile of the demo lengths ``)``. A budget that scales with how long
            the task takes a demonstrator keeps a slow-but-correct policy from timing out on long tasks
            and a dithering one from being given 10x the time on short ones. ``None`` (default) leaves the
            cap to ``max_episode_steps`` / the task; the two cannot both be set. A task without demos
            falls back to its own cap, and the result's notes say which cap was applied.
        demo_budget_quantile: Quantile of the demo lengths the budget is scaled from (default 0.75).
        prompt_split: Which instruction each episode gets from the task's prompt bank
            (``metasim.bench.prompts``): ``"canonical"`` (default) the task's own instruction,
            ``"train"`` the canonical one or a training paraphrase drawn per episode, ``"heldout"`` a
            paraphrase reserved for evaluation, so language generalisation is measured on text a
            policy was not trained on.
    """

    episodes: int | None = None
    """``None`` means 10, or the length of ``instances`` when those are given."""
    success_rule: SuccessRule = "first"
    hold_steps: int = 1
    max_episode_steps: int | None = None
    seed: int = 0
    instances: tuple[int, ...] | None = None
    name: str = "default"
    demo_budget_factor: float | None = None
    demo_budget_quantile: float = 0.75
    prompt_split: PromptSplit = "canonical"
    access: AccessProfile = field(default_factory=AccessProfile)
    """The information-access tier the policy is evaluated under (:mod:`metasim.bench.access`); the default is
    today's unrestricted evaluation. Enforced where the harness can (observation, wall time), recorded always."""
    revision: int = PROTOCOL_REVISION

    def __post_init__(self) -> None:
        if isinstance(self.access, dict):
            object.__setattr__(self, "access", AccessProfile.from_dict(self.access))
        if not isinstance(self.access, AccessProfile):
            raise ValueError(f"access must be an AccessProfile, got {type(self.access).__name__}")
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision not in KNOWN_REVISIONS
        ):
            raise ValueError(
                f"protocol revision {self.revision!r} is unknown to this MetaSim (it knows {list(KNOWN_REVISIONS)}); "
                "the result was written by a newer release, read it with that release"
            )
        if self.success_rule not in SUCCESS_RULES:
            raise ValueError(f"success_rule must be one of {SUCCESS_RULES}, got {self.success_rule!r}")
        if self.hold_steps != 1 and self.success_rule != "held":
            raise ValueError(
                f"hold_steps={self.hold_steps} only applies to success_rule='held' (got {self.success_rule!r}); "
                "the other rules ignore it, and two protocols that differ only there would not be pooled"
            )
        if self.prompt_split not in PROMPT_SPLITS:
            raise ValueError(f"prompt_split must be one of {PROMPT_SPLITS}, got {self.prompt_split!r}")
        if self.demo_budget_factor is not None:
            if not self.demo_budget_factor > 0:
                raise ValueError(f"demo_budget_factor must be > 0 or None, got {self.demo_budget_factor}")
            if self.max_episode_steps is not None:
                raise ValueError("set either max_episode_steps or demo_budget_factor, not both")
        if not 0.0 < self.demo_budget_quantile <= 1.0:
            raise ValueError(f"demo_budget_quantile must be in (0, 1], got {self.demo_budget_quantile}")
        if self.hold_steps < 1:
            raise ValueError(f"hold_steps must be >= 1, got {self.hold_steps}")
        if self.max_episode_steps is not None and self.max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be >= 1 or None, got {self.max_episode_steps}")
        if self.instances is not None:
            instances = tuple(int(i) for i in self.instances)
            if not instances:
                raise ValueError("instances must name at least one instance when given")
            if any(i < 0 for i in instances):
                raise ValueError(f"instance indices must be >= 0, got {instances}")
            object.__setattr__(self, "instances", instances)
            if self.episodes is None:
                object.__setattr__(self, "episodes", len(instances))
            elif self.episodes != len(instances):
                raise ValueError(
                    f"episodes={self.episodes} disagrees with {len(instances)} explicit instances; drop one"
                )
        elif self.episodes is None:
            object.__setattr__(self, "episodes", DEFAULT_EPISODES)
        if self.episodes < 1:
            raise ValueError(f"episodes must be >= 1, got {self.episodes}")

    def episode_success(self, flags: Sequence[bool]) -> bool:
        """Apply ``success_rule`` to the per-step success flags of one finished episode."""
        flags = [bool(f) for f in flags]
        if not flags:
            return False
        if self.success_rule == "first":
            return any(flags)
        if self.success_rule == "final":
            return flags[-1]
        run = 0
        for flag in flags:
            run = run + 1 if flag else 0
            if run >= self.hold_steps:
                return True
        return False

    def to_dict(self) -> dict:
        """JSON-ready form, written into every result."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> EvalProtocol:
        """Inverse of :meth:`to_dict`; a dict written before protocols carried a ``revision`` is revision 1."""
        kwargs = dict(data)
        kwargs.setdefault("revision", 1)
        if kwargs.get("instances") is not None:
            kwargs["instances"] = tuple(kwargs["instances"])
        if isinstance(kwargs.get("access"), dict):
            kwargs["access"] = AccessProfile.from_dict(kwargs["access"])
        return cls(**kwargs)
