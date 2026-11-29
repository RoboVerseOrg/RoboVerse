#!/bin/bash
# tools/release/lock.sh [--check]
# Resolve requirements/bench-cpu.in into requirements/bench-cpu.lock.txt: the benchmark environment the evaluation
# container and the release numbers stand on (CPU torch index first, PyPI second). --check recompiles into a
# temporary copy of the committed lock and exits 1 when the result differs (the lock-drift gate in tests.yml).
set -euo pipefail
cd "$(dirname "$0")/../.."
out=requirements/bench-cpu.lock.txt
target=$out
# --check starts from the committed lock (uv keeps the versions already in its output file unless --upgrade), so the
# gate is red only when the inputs changed, not whenever a transitive dependency publishes a release
if [ "${1:-}" = "--check" ]; then target=$(mktemp); cp "$out" "$target"; fi
uv pip compile requirements/bench-cpu.in \
  --python-version 3.11 --python-platform x86_64-unknown-linux-gnu \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match --emit-index-url \
  --no-emit-package roboverse-metasim --no-emit-package roboverse-py \
  --no-annotate --no-header --quiet -o "$target"
if [ "${1:-}" = "--check" ]; then
  # compare the pins only: uv releases differ in the comment trailer they emit (the excluded-packages note)
  if ! diff -u <(grep -v '^#' "$out" | sed '/^$/d') <(grep -v '^#' "$target" | sed '/^$/d'); then
    echo "::error::$out is stale: run tools/release/lock.sh"; exit 1
  fi
  echo "$out is current"
fi
