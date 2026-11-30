# Benchmark

RoboVerse is an evaluation entry: one evaluator, one result schema, explicit information-access tiers,
suites whose every task passed the release gate, and a leaderboard that accepts only rows it could re-run.
This page says what is scored and what a number means; [usage](usage.md) lists every command, and
[evaluate a policy in ten minutes](../../start/evaluate_a_policy.md) is the hands-on path.

## What is scored

An **episode** starts from a fixed **instance** (an initial state with a content-addressed id and a reference
demo) and runs the policy until the task reports success, the task's own time-out, or the protocol's episode
cap. A suite scores each task on an **instance set that ships with the repository**
(`roboverse_pack/suites/instances/<suite>/<task>/<robot>_v2.json.gz`, gzip JSON, one instance per protocol
episode), frozen by `tools/bench/freeze_instances.py` from the task's published demos: the first instances in
file order whose initial state is inside the robot's joint limits and whose reference demo replays on the
suite's engine, with a sidecar naming the source file, the kept indices and every skipped one with its reason.
The replay baseline of a set is therefore 1.0 by construction, and a number does not depend on what a path on
the Hub holds today. The task's per-step success predicate becomes one verdict per episode through the
protocol's **success rule** (`first`: held at any step; `final`: at the last step; `held`: for *n*
consecutive steps). A run's **success rate** is the fraction of solved episodes, always reported with a
95% Wilson interval; a suite's number is the **task-macro** mean over its tasks and is `INCOMPLETE` until
every task has a defined score.

Episode `i` of a run always starts from instance `i mod n` of the pool, so no seed can choose the easy
instances; the seed drives the simulator's randomness only. The protocol carries a **revision** number
(`metasim.bench.PROTOCOL_REVISION`) that changes whenever these rules change, and results of different
revisions are never pooled.

## What a policy may see

Two policies are comparable only when they were given the same information. The **access tier** is part of
the protocol and of every result:

| tier | observation | tools the policy may call | memory across episodes |
|---|---|---|---|
| `privileged` | the full simulator state | simulator queries | yes |
| `visual` | RGB of the allowed cameras + the robot's own state | none | no |
| `visual-depth` | RGB + depth + robot state | none | no |
| `agent-skills` | RGB + robot state | scripted skills | no |
| `agent-planner` | RGB + depth + robot state | a motion planner | no |
| `agent-privileged` | the full state | simulator queries | no |

The harness **enforces** the observation (object states, extras and segmentation never reach a policy below
`privileged`), the camera set, the proprioception, the instance identity (a restricted policy gets an opaque
per-run handle, not the pool index) and the per-episode compute budget (judged on the time spent inside the
policy, not on simulator stepping). It **records** what only the policy can honour: the tools it called and
the model calls and tokens it reports. Every result says which is which (`notes.access_enforced`,
`notes.access_declared`), and a leaderboard column is one tier.

## What a result file guarantees

`python -m metasim bench run` and `bench suite run` write one JSON file per task
(`metasim.bench.BenchmarkResult`, schema `roboverse.bench.result`, version 1). It is readable without
RoboVerse and checked against itself by `bench validate`: the episode count matches the protocol, the
indices and instances are the ones planned, every number is finite, a named checkpoint carries its sha256,
and the embedded summary is what the episode rows give. It records:

- the **protocol** (rule, cap and where the cap came from, seed, instances, instruction split, tier, revision);
- the **policy** (name, family, checkpoint hash, a served policy's metadata, self-reported usage);
- one row per **episode** (instance id, seed, success, steps, time-out, reward, first success step, prompt,
  wall time, policy time, a policy failure when one ended the episode);
- **provenance**: simulator and package versions, physics time step, the robot asset's sha256, the Hub
  revision the assets were fetched at, the git commit and whether the tree was dirty, the exact command,
  the hash of the instance pool and of the demo file it came from.

Assets live on the Hugging Face Hub, where a path can change under a name. A suite therefore carries an
**asset manifest** (`roboverse_pack/suites/manifests/<suite>.json`, frozen by
`tools/assets/freeze_suite_manifest.py`): every file its tasks load with its sha256, and the Hub revision.
`bench suite run` pins downloads to that revision and exits 1 when the loaded bytes differ from the manifest
(`--allow-unpinned-assets` for a local experiment, which the result then says); the leaderboard refuses such a
row, and a row scored on anything but the suite's instance set. Re-publishing an asset, or re-freezing an
instance set, means re-freezing the manifest in the same pull request; a new instance set is a new instance
pool, so earlier rows stop being comparable with new ones.

Two results are **comparable** (`metasim.bench.result_key`) when task, robots, simulator, `num_envs`,
instance pool and protocol agree; `bench summarize` pools exactly those, and names a policy with its
checkpoint hash when two checkpoints share a name.

## Baselines every task carries

| baseline | what it is | what it bounds |
|---|---|---|
| `replay` | the task's own demo actions | the ceiling a task allows on this backend; a healthy task replays at 0.9 or better |
| `hold` | the robot keeps its default pose | the floor; a task the hold policy "solves" has a broken success check |
| `random` | uniform joint targets inside the limits | noise |
| `metasim.bench.skills:ScriptedPolicy` | closed-loop IK skills on the true object poses | what a perfect perception stack could reach |
| `metasim.bench.agent:LLMAgentPolicy` | a language-model agent that calls the skills as tools | the perception gap between `agent-privileged` and `agent-skills` |

`python -m metasim bench health` runs the replay baseline, the hold floor and a determinism check on every
task that ships demos; a task that fails it is not in any suite. The nightly gate runs it on the engines the
release stands behind and opens an issue on a red night.

## How a number reaches the leaderboard

1. Run the suite under one tier: `python -m metasim bench suite run --suite tabletop-mujoco ...`.
2. Check it the way the build will: `python -m metasim bench validate --suite tabletop-mujoco <out-dir>`.
3. Assemble the submission: `python -m metasim bench submit <out-dir> --suite tabletop-mujoco --name <YYYY-MM-DD>-<name>`.
4. Commit `results/tabletop-mujoco/<name>/`, run `python tools/bench/leaderboard.py`, open a pull request.

The generator refuses a row that cannot be re-run from its file: the suite's protocol on the suite's
backend with `num_envs=1`, a clean commit that exists in this repository, the recorded command, the suite's
instance set with the instance-pool hash its sidecar records, an access tier that is a preset (or carries its
own name), and the policy's weights (a checkpoint URL and hash, or a served policy's checkpoint or model
revision) are all required. A submission
that cannot meet that carries a `PROVISIONAL.md` saying why and is listed apart, never pooled or ranked.
A submission is re-run from its files alone, weekly on CI inside the evaluation image or by anyone with
`python tools/bench/verify_submission.py results/<suite>/<name> --write`; the outcome (`reproduced`, `partial`
when a served policy could not be re-run there, `failed`) is recorded next to it as `VERIFIED.json` and shown
on the page. See the [leaderboard](leaderboard.md).

## The engines a number stands on

The benchmark numbers RoboVerse publishes are produced on **MuJoCo** (CPU) in the evaluation container
(`ghcr.io/roboverseorg/roboverse-eval:<release>`, built from `requirements/bench-cpu.lock.txt` on a
digest-pinned base, labelled with the commit, the schema and the wire protocol). Isaac Sim 6 is the second
verified engine; a result from another engine is another row, never pooled with a MuJoCo one. The
installed versions are checked at launch against `python -m metasim doctor`'s table.
