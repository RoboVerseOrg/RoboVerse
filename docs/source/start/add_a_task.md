# Add a task

A task is registered only after it passes the gate. The gate is not a review step you negotiate with;
it is what the word "task" means here. This page is the whole path from a file to a green row.

## What a task is

One module under `roboverse_pack/tasks/<family>/`, one class, decorated once:

- a class-level `scenario` (`ScenarioCfg`: robots, objects with asset paths that exist, optional cameras);
- a checker (`metasim.task.checkers`: position shift, relative bounding box, joint position, site
  predicates) or, for a dense-reward RL task, `_reward`;
- a `prompt_bank` (canonical instruction plus train and held-out paraphrases);
- a demo file (`traj_filepath`, a `roboverse_data/trajs/...` path) or an explicit `no_demos = True`;
- `supported_simulators` when the assets exist for some backends only.

Start from `roboverse_pack/tasks/task_template.py`. Variants are parameters or instances, never
generated classes: a module may register at most 16 classes (`tests/test_task_contract_static.py`).

## Choose a success checker

Match the object and joint names to your scene. These examples use metres, radians and
quaternions in `(w, x, y, z)` order.

```python
from math import radians

from metasim.task.checkers import DetectedChecker, JointPosChecker, RelativeBboxDetector
```

**Pick and place.** For a stationary bin, use the placement region from
`roboverse_pack/tasks/maniskill/place_sphere.py`. The sphere's centre must be strictly
within 2 cm on each axis of a point 4 cm above the bin origin. The box stays aligned
with the world axes even if the bin starts rotated.

```python
place = DetectedChecker(
    obj_name="sphere",
    detector=RelativeBboxDetector(
        base_obj_name="bin",
        relative_pos=(0.0, 0.0, 0.04),
        relative_quat=(1.0, 0.0, 0.0, 0.0),
        checker_lower=(-0.02, -0.02, -0.02),
        checker_upper=(0.02, 0.02, 0.02),
        ignore_base_ori=True,
    ),
)
```

**Open a door.** For a hinge that starts closed at zero and opens in the positive
direction, count 60° or more as open. For the opposite direction use `mode="le"`
and `radians(-60)`. The threshold is an absolute joint position.

```python
opened = JointPosChecker(
    obj_name="door", joint_name="hinge", mode="ge", radian_threshold=radians(60)
)
```

**Insert a peg.** Suppose the peg origin is at its tip and the socket origin is at the
mouth, with local +Z pointing out. Aim 3 cm into the socket with 2 mm lateral tolerance
per axis and 5 mm depth tolerance. Use `fixed=False` so the region follows the socket
as it moves and turns. Adjust the tolerances to the actual clearance.

```python
inserted = DetectedChecker(
    obj_name="peg",
    detector=RelativeBboxDetector(
        base_obj_name="socket",
        relative_pos=(0.0, 0.0, -0.03),
        relative_quat=(1.0, 0.0, 0.0, 0.0),
        checker_lower=(-0.002, -0.002, -0.005),
        checker_upper=(0.002, 0.002, 0.005),
        fixed=False,
    ),
)
```

The boxes test the object origin alone. Check gripper release or peg orientation
separately if the task requires it. For a task that ends on success, assign the chosen
checker to `self.checker` in `__init__` and use these hooks in the task class:

```python
def _on_reset(self, env_ids):
    self.checker.reset(self.handler, env_ids=env_ids)

def _terminated(self, env_states):
    return self.checker.check(self.handler, env_states)
```

## 1. Assets that exist

Every `roboverse_data/...` path you write must exist on the Hub dataset. The pull-request check
`tools/assets/check_manifest.py --hub-only` fails otherwise; run it locally first:

```bash
python tools/assets/check_manifest.py --paths roboverse_pack/tasks/<family>/<task>.py
```

Declare only the formats you ship (an MJCF for MuJoCo, a USD for Isaac). A path to a file that does
not exist is not "support for that backend", it is a broken config.

## 2. Demos without a human

Write a scripted plan over the skill library (`metasim.bench.skills`: `pick`, `place_on`, `push_to`,
`stand_upright`, or `MoveTo` / `Gripper` primitives with your own targets), register it in
`TABLETOP_PLANS` or pass it as the policy, and record:

```bash
python -m metasim bench record --task <name> --sim mujoco --episodes 120 \
    --policy metasim.bench.skills:ScriptedPolicy --out demos/<name>/v2/franka_v2.pkl.gz
```

Only the episodes the task scored as successful are kept, so the recorder also tells you whether the
checker agrees with the plan. A trained policy or a served model records the same way.

## 3. The gate

```bash
python -m metasim bench health --sim mujoco --task <name> --demos demos/<name>/v2 --episodes 20 --floor --repeat 2
```

Green means: the demos replay at 0.80 or better on the backend they were recorded on, the hold policy
(no motion) scores exactly 0, two replays of the same instances agree, and every initial state keeps each
robot joint inside its limits. `low`, `unreliable`, `flaky`, `invalid` and `error` are each a different bug,
named in the row. Fix the task, not the threshold. (`invalid` caught the shipped `lift_peg_upright` demos
on 2026-11-28: the fingers start at 1.0 in a 0 to 0.04 range, and the gate and the IL collector resolved
that differently, so the same demos replayed at 1.0 in one and 0.45 in the other.)

## 4. Publish

Upload the demo file to the Hub under `trajs/<family>/<name>/v2/`, set `traj_filepath`, open the
pull request. CI runs the static contract and the manifest check; the nightly gate runs the replay on
MuJoCo and Isaac Sim 6 and publishes the table. A task that is red two nights in a row is unregistered
by the next pull request and listed in `roboverse_pack/tasks/RETIRED_TASKS.md` with the commit to
restore it from.

## Bringing a retired task back

`RETIRED_TASKS.md` names the file and the commit. Restore it, make it pass the gate, open the pull
request. The 3021 classes retired on 2026-11-27 are not lost; they are waiting for exactly this.
