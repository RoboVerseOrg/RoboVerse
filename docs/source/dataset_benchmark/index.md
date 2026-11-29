---
orphan: true
---

# Dataset and Benchmark

RoboVerse ships tasks, robots, scenes and assets that run on several simulators, and one evaluation
protocol that scores any policy on them under a declared information-access tier and writes a
self-describing result file. This section is the map.

---

## Start here

- [Evaluate a policy in ten minutes](../start/evaluate_a_policy.md): install, score the baselines, plug in
  your policy, submit a row.
- [Benchmark](benchmark/overview.md): what is scored, how, and what a result file guarantees.
- [Leaderboard](benchmark/leaderboard.md): generated from the committed result files; how a row enters.
- [Benchmark usage](benchmark/usage.md): every command and option of `python -m metasim bench`.
- [Policy server protocol](benchmark/remote_protocol.md): the observation and action contract a served
  policy implements.

## Content

- [Task overview](tasks/overview.md) and the generated [task inventory](tasks/inventory.md): every registered
  task, with its module and package.
- [Robots](dataset/robots.md): the robot configurations and what the robot kit measured on each engine.
- [Objects](dataset/objects.md) and [scenes](dataset/scenes.md): the asset library.
- Integrations: [LIBERO](integrations/libero.md), [ManiSkill](integrations/maniskill.md),
  [mjlab](integrations/mjlab.md), [RoboTwin](integrations/robotwin.md), [SimplerEnv](integrations/simpler_env.md).

---

## Benchmark suites

A suite is a fixed task list, in splits, under one protocol, scored task-macro. Only tasks whose demos
replay on the suite's backend belong in one (`python -m metasim bench health` is the gate). The
registered suites, as `python -m metasim bench suite list` prints them:

| suite | backend | split | tasks | protocol |
|---|---|---|---|---|
| `tabletop-mujoco` | MuJoCo | `core` | `pick_cube`, `stack_cube`, `push_cube`, `pull_cube`, `lift_peg_upright` | 50 episodes per task, seed 0, episode cap 3x the 75th-percentile demo length clipped to the task's time-out, instructions from each task's prompt bank |

Every result of a suite run records the tier it was scored under (`privileged`, `visual`, `visual-depth`,
`agent-skills`, `agent-planner`, `agent-privileged`), so the leaderboard compares methods within a tier
column and never across. More suites are added by registering a `BenchmarkSuite` in `roboverse_pack/suites/`
once their tasks pass the gate; the table above is the complete list today.
