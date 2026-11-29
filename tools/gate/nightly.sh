#!/bin/bash
# tools/gate/nightly.sh <sim> <out_dir>
# The task gate on one backend: `bench health --floor --repeat 2` over every registered task, isolated per task
# for backends that boot once per process (Isaac Sim). Environment: ROBOVERSE_GATE_PYTHON points at the venv
# for <sim> (defaults: $PWD/.venv/bin/python; for isaacsim $ISAACSIM_PYTHON; `python` inside the evaluation
# image, which is how the hosted MuJoCo lane runs it); ACCEPT_EULA etc. for Isaac. Exits 2 with the path it
# looked for when the interpreter is missing, 1 when a task or robot is red, 0 when the night is green.
set -euo pipefail
sim=${1:?sim}
out=${2:?out_dir}
py=${ROBOVERSE_GATE_PYTHON:-$PWD/.venv/bin/python}
if [ "$sim" = isaacsim ]; then
  py=${ISAACSIM_PYTHON:-$py}
  export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y OPENBLAS_NUM_THREADS=1
fi
if ! command -v "$py" >/dev/null 2>&1 && [ ! -x "$py" ]; then
  echo "nightly.sh: no interpreter at '$py'; set ROBOVERSE_GATE_PYTHON (or ISAACSIM_PYTHON for isaacsim) to the venv that runs $sim" >&2
  exit 2
fi
export PYTHONPATH="$PWD/packages/metasim:$PWD${PYTHONPATH:+:$PYTHONPATH}"
# MUJOCO_GL is chosen by metasim.sim.gl at the `python -m metasim` entry (EGL only where libEGL is loadable)
mkdir -p "$out"
# --video: the first replay episode of every task is kept as an mp4 next to the result files (the evidence
# behind a row of health.md; a task that turns red can be watched before it is unregistered)
"$py" -m metasim bench health --sim "$sim" --episodes 5 --threshold 0.8 --floor --repeat 2 --isolate auto \
  --device "${ROBOVERSE_GATE_DEVICE:-cpu}" --out-dir "$out" --video "$out/videos" --video-episodes 1 || status=$?
echo "gate exit: ${status:-0} (1 = at least one task is low / unreliable / flaky / invalid / error)"
# the robot sweep: every config the robot packages define, six checks each (robots.md is published with health.md);
# on Isaac Sim each robot's simulator check runs in its own process (--isolate auto)
"$py" -m metasim robot check --all --sim "$sim" --isolate auto --out-dir "$out/robots" || robots_status=$?
echo "robot sweep exit: ${robots_status:-0} (1 = at least one robot fails a check)"
if [ "${status:-0}" -ne 0 ] || [ "${robots_status:-0}" -ne 0 ]; then exit 1; fi
exit 0
