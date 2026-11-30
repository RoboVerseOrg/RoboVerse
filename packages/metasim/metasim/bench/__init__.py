"""``metasim.bench`` — the benchmark protocol: instances, policy contract, evaluator, result schema.

A benchmark that can be *run* needs the same four things whichever task, robot or simulator is
involved: fixed initial conditions (:mod:`~metasim.bench.instances`), one policy contract
(:mod:`~metasim.bench.policy`), one scoring protocol (:mod:`~metasim.bench.protocol`) and one
self-describing result (:mod:`~metasim.bench.result`). :func:`evaluate` ties them together;
``python -m metasim bench`` is its command line. On top of that: multi-task suites with splits and
task-macro scoring (:mod:`~metasim.bench.suite`), per-episode instructions with held-out paraphrases
(:mod:`~metasim.bench.prompts`) and policies served from another process (:mod:`~metasim.bench.remote`).
"""

from __future__ import annotations

from .access import ACCESS_PROFILES, AccessProfile, get_access_profile, restrict_observation
from .evaluator import build_context, evaluate
from .instances import (
    TaskInstance,
    demo_budget,
    hash_state,
    instance_pool,
    plan_instances,
    pool_fingerprint,
    validate_instances,
)
from .policy import (
    BUILTIN_POLICIES,
    HoldPolicy,
    Policy,
    PolicyContext,
    PolicyError,
    RandomPolicy,
    ReplayPolicy,
    checkpoint_sha256,
    load_policy,
)
from .prompts import PromptBank, PromptDraw, task_prompt_bank
from .protocol import PROMPT_SPLITS, PROTOCOL_REVISION, SUCCESS_RULES, EvalProtocol
from .record import RecordingPolicy, flatten_initial_state, record_demos
from .remote import ConformanceReport, PolicyServer, RemotePolicy, conformance
from .result import (
    SCHEMA,
    SCHEMA_VERSION,
    BenchmarkResult,
    EpisodeResult,
    escape_cell,
    matrix,
    matrix_cells,
    policy_identity,
    result_key,
    summarize,
    summarize_episodes,
    summarize_rows,
    validate_result,
    wilson_interval,
)
from .suite import (
    BenchmarkSuite,
    SuiteTask,
    get_suite,
    instance_set_hash,
    list_suites,
    manifest_problems,
    register_suite,
    submission_problems,
    suite_report,
    suite_table,
)
from .video import EpisodeVideoRecorder

__all__ = [
    "ACCESS_PROFILES",
    "BUILTIN_POLICIES",
    "PROMPT_SPLITS",
    "PROTOCOL_REVISION",
    "SCHEMA",
    "SCHEMA_VERSION",
    "SUCCESS_RULES",
    "AccessProfile",
    "BenchmarkResult",
    "BenchmarkSuite",
    "ConformanceReport",
    "EpisodeResult",
    "EpisodeVideoRecorder",
    "EvalProtocol",
    "HoldPolicy",
    "Policy",
    "PolicyContext",
    "PolicyError",
    "PolicyServer",
    "PromptBank",
    "PromptDraw",
    "RandomPolicy",
    "RecordingPolicy",
    "RemotePolicy",
    "ReplayPolicy",
    "SuiteTask",
    "TaskInstance",
    "build_context",
    "checkpoint_sha256",
    "conformance",
    "demo_budget",
    "escape_cell",
    "evaluate",
    "flatten_initial_state",
    "get_access_profile",
    "get_suite",
    "hash_state",
    "instance_pool",
    "instance_set_hash",
    "list_suites",
    "load_policy",
    "manifest_problems",
    "matrix",
    "matrix_cells",
    "plan_instances",
    "policy_identity",
    "pool_fingerprint",
    "record_demos",
    "register_suite",
    "restrict_observation",
    "result_key",
    "submission_problems",
    "suite_report",
    "suite_table",
    "summarize",
    "summarize_episodes",
    "summarize_rows",
    "task_prompt_bank",
    "validate_instances",
    "validate_result",
    "wilson_interval",
]
