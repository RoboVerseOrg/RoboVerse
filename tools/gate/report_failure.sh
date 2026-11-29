#!/bin/bash
# tools/gate/report_failure.sh <sim> <out_dir>
# Route a red nightly gate to people: open the tracking issue "nightly-gate: <sim> red" (label nightly-gate,
# created when missing) or comment on the open one, with the health table and a link to the run. Needs GH_TOKEN
# with issues:write; GITHUB_* come from Actions. Never fails the job itself: the gate's verdict already did.
set -uo pipefail
sim=${1:?sim}
out=${2:?out_dir}
title="nightly-gate: ${sim} red"
run_url="${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY:-RoboVerseOrg/RoboVerse}/actions/runs/${GITHUB_RUN_ID:-}"
report="(no health.md was written: the gate did not get as far as a report; see the run log)"
if [ -f "$out/health.md" ]; then report=$(head -c 60000 "$out/health.md"); fi
body=$(printf 'The nightly gate on **%s** is red (%s).\n\nRun: %s\n\n%s\n\nA task red two nights in a row is unregistered by the next PR (roboverse_pack/tasks/RETIRED_TASKS.md); a robot that fails its check is fixed or marked n/a.' "$sim" "$(date -u +%F)" "$run_url" "$report")
gh label create nightly-gate --color B60205 --description "the nightly task gate is red" --force >/dev/null 2>&1 || true
existing=$(gh issue list --search "\"$title\" in:title" --state open --json number --jq '.[0].number' 2>/dev/null)
if [ -n "$existing" ]; then
  gh issue comment "$existing" --body "$body" && echo "commented on #$existing"
else
  gh issue create --title "$title" --body "$body" --label nightly-gate && echo "opened the tracking issue"
fi
exit 0
