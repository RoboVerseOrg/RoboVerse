#!/usr/bin/env python
"""Re-run a leaderboard submission from its files and record the outcome next to it (``VERIFIED.json``).

A leaderboard row claims to be reproducible from its result files alone (``tools/bench/leaderboard.py`` refuses a
row that is not). This is the tool that checks the claim. For every group of result files that one ``bench suite
run`` produced (one policy, one tier, one seed) it rebuilds that command from the files, runs it on this machine,
pools the success rate per task on both sides and compares them::

    python tools/bench/verify_submission.py results/tabletop-mujoco/2026-12-01-my-policy          # report only
    python tools/bench/verify_submission.py results/tabletop-mujoco/2026-12-01-my-policy --write  # and write VERIFIED.json
    python tools/bench/verify_submission.py --all --write                                         # every non-provisional one

A task is **reproduced** when the re-run's success rate is within ``--tolerance`` (default 0.10) of the submitted one
with the same number of episodes. The submission's status is ``reproduced`` when every group reproduced, ``failed``
when any task did not or a re-run exited non-zero, and ``partial`` when some groups could not be run here (a served
policy with no ``--policy-url``, a checkpoint that is not on this machine) and the rest reproduced. The page shows the
status, who verified, the date, the verifying commit and the largest delta. The tool is standard library only and
drives ``python -m metasim`` as a subprocess, so it runs unchanged inside the evaluation image.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
RESULT_SCHEMA = "roboverse.bench.result"
PROVISIONAL_MARKER = "PROVISIONAL.md"
VERIFIED_MARKER = "VERIFIED.json"
MARKERS = {PROVISIONAL_MARKER, VERIFIED_MARKER}
NON_SUITE_ROOTS = {"robots"}  # results/robots/ holds robot-check reports, not submissions (as in leaderboard.py)


@dataclass
class Group:
    """The result files one ``bench suite run`` wrote: one policy, one tier, one seed, one episode count."""

    spec: str
    args: dict
    checkpoint: str | None
    access: dict
    cameras: list[str]
    split: str | None
    seed: int
    episodes: int
    simulator: str
    num_envs: int
    server: dict | None
    files: list[Path] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)

    @property
    def label(self) -> str:
        tier = self.access.get("name", "privileged")
        return f"{self.spec} under {tier} (seed {self.seed}, {self.episodes} episodes, {len(self.files)} tasks)"


def _load_results(folder: Path) -> list[tuple[Path, dict]]:
    out = []
    for f in sorted(folder.rglob("*.json")):
        if f.name in MARKERS:
            continue
        data = json.loads(f.read_text())
        if not isinstance(data, dict) or data.get("schema") != RESULT_SCHEMA:
            continue  # a suite report or a transcript next to the results
        out.append((f, data))
    return out


def groups(folder: Path) -> list[Group]:
    """The result files of a submission, grouped by the command that produced them."""
    found: dict[tuple, Group] = {}
    for f, data in _load_results(folder):
        policy, protocol, notes = data["policy"], data["protocol"], data.get("notes") or {}
        access = protocol.get("access") or {"name": "privileged"}
        suite_note = notes.get("suite") if isinstance(notes.get("suite"), dict) else {}
        cameras = [str(c) for c in (notes.get("cameras") or [])]
        key = (
            policy.get("spec", policy.get("name")),
            json.dumps(policy.get("args") or {}, sort_keys=True),
            policy.get("checkpoint"),
            json.dumps(access, sort_keys=True),
            tuple(cameras),
            suite_note.get("split"),
            int(protocol.get("seed", 0)),
            int(protocol["episodes"]),
            data["simulator"],
            int(data.get("num_envs", 1)),
        )
        group = found.get(key)
        if group is None:
            group = found[key] = Group(
                spec=key[0],
                args=policy.get("args") or {},
                checkpoint=policy.get("checkpoint"),
                access=access,
                cameras=cameras,
                split=suite_note.get("split"),
                seed=key[6],
                episodes=key[7],
                simulator=data["simulator"],
                num_envs=key[9],
                server=policy.get("server") if isinstance(policy.get("server"), dict) else None,
            )
        group.files.append(f)
        group.results.append(data)
    return list(found.values())


def rates(results: Iterable[dict]) -> dict[str, tuple[int, int]]:
    """``{task: (successes, episodes)}`` pooled over the result files (two files of one task are pooled)."""
    out: dict[str, tuple[int, int]] = {}
    for data in results:
        wins, n = out.get(data["task"], (0, 0))
        episodes = data.get("episodes") or []
        out[data["task"]] = (wins + sum(1 for e in episodes if e.get("success")), n + len(episodes))
    return out


def command(group: Group, suite: str, out_dir: Path, *, python: str, device: str, policy_url: str | None) -> list[str]:
    """The ``bench suite run`` that reproduces ``group``; raises ``ValueError`` when this machine cannot run it."""
    cmd = [python, "-m", "metasim", "bench", "suite", "run", "--suite", suite, "--sim", group.simulator]
    cmd += ["--seed", str(group.seed), "--episodes", str(group.episodes), "--num-envs", str(group.num_envs)]
    cmd += ["--device", device, "--out-dir", str(out_dir), "--isolate", "auto"]
    if group.split:
        cmd += ["--split", group.split]
    if group.spec == "remote":
        if not policy_url:
            server = group.server or {}
            what = server.get("spec") or server.get("name") or "the served policy"
            pinned = server.get("checkpoint_sha256") or server.get("model_revision") or server.get("model")
            raise ValueError(
                f"a served policy: start `bench serve --policy {what}`"
                + (f" with weights {pinned}" if pinned else "")
                + " and pass --policy-url"
            )
        cmd += ["--policy-url", policy_url]
    else:
        cmd += ["--policy", group.spec]
        for k, v in sorted(group.args.items()):
            cmd += ["--policy-arg", f"{k}={v if isinstance(v, str) else json.dumps(v)}"]
        if group.checkpoint:
            if not Path(group.checkpoint).exists():
                raise ValueError(f"checkpoint {group.checkpoint} is not on this machine")
            cmd += ["--checkpoint", group.checkpoint]
    access_file = out_dir / "access.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    access_file.write_text(json.dumps(group.access, indent=2) + "\n")
    cmd += ["--access", str(access_file)]
    for camera in group.cameras:
        cmd += ["--camera", camera]
    return cmd


def compare(submitted: dict[str, tuple[int, int]], reproduced: dict[str, tuple[int, int]], tolerance: float) -> dict:
    """Per-task verdicts and the largest delta."""
    tasks = {}
    for task, (wins, n) in sorted(submitted.items()):
        got = reproduced.get(task)
        entry: dict = {"submitted": round(wins / n, 4) if n else None, "episodes": n}
        if got is None or not got[1]:
            entry.update(reproduced=None, delta=None, ok=False, why="no result in the re-run")
        else:
            rate = got[0] / got[1]
            entry.update(reproduced=round(rate, 4), delta=round(abs(rate - (wins / n if n else 0.0)), 4))
            entry["ok"] = got[1] == n and entry["delta"] <= tolerance
            if got[1] != n:
                entry["why"] = f"{got[1]} episodes in the re-run, {n} submitted"
            elif not entry["ok"]:
                entry["why"] = f"delta {entry['delta']} above {tolerance}"
        tasks[task] = entry
    deltas = [t["delta"] for t in tasks.values() if t["delta"] is not None]
    return {"tasks": tasks, "delta": max(deltas) if deltas else None, "ok": all(t["ok"] for t in tasks.values())}


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _image() -> str | None:
    """The evaluation image this runs in, when it does (``ROBOVERSE_IMAGE`` is set by the workflow)."""
    return os.environ.get("ROBOVERSE_IMAGE") or None


def verify(
    folder: Path,
    *,
    out: Path,
    tolerance: float,
    python: str,
    device: str,
    policy_url: str | None,
    by: str,
    run: Callable[..., subprocess.CompletedProcess] | None = None,
) -> dict:
    """Re-run every group of ``folder`` and return the ``VERIFIED.json`` record."""
    run = run or subprocess.run  # resolved at call time so a test can stand in for the subprocess
    folder = folder.resolve()
    try:
        rel = folder.relative_to(RESULTS)
    except ValueError as err:
        raise SystemExit(f"{folder} is not under {RESULTS}") from err
    if len(rel.parts) != 2:
        raise SystemExit(f"{folder} is not a submission directory (results/<suite>/<date>-<name>)")
    suite = rel.parts[0]
    found = groups(folder)
    if not found:
        raise SystemExit(f"{folder} holds no result files")
    record: dict = {
        "status": "reproduced",
        "by": by,
        "commit": _git_commit(),
        "image": _image(),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "tolerance": tolerance,
        "delta": None,
        "groups": [],
        "skipped": [],
    }
    deltas = []
    for i, group in enumerate(found):
        files = [str(f.relative_to(folder)) for f in group.files]
        group_dir = out / rel.parts[1] / f"group{i}"
        if group_dir.exists():  # a stale re-run would be read back as this one
            shutil.rmtree(group_dir)
        try:
            cmd = command(group, suite, group_dir, python=python, device=device, policy_url=policy_url)
        except ValueError as err:
            record["skipped"].append({"group": group.label, "files": files, "why": str(err)})
            continue
        print(f"[{rel}] {group.label}\n  $ {' '.join(cmd)}", flush=True)
        log = group_dir / "run.log"
        with open(log, "w") as handle:
            proc = run(cmd, cwd=str(REPO), stdout=handle, stderr=subprocess.STDOUT, text=True)
        entry = {"group": group.label, "files": files, "command": cmd, "exit": proc.returncode, "log": str(log)}
        rerun = [data for _, data in _load_results(group_dir)]
        verdict = compare(rates(group.results), rates(rerun), tolerance)
        entry.update(verdict)
        if proc.returncode != 0:
            entry["ok"] = False
            entry["why"] = f"the re-run exited {proc.returncode}; see {log}"
        if verdict["delta"] is not None:
            deltas.append(verdict["delta"])
        record["groups"].append(entry)
        state = "reproduced" if entry["ok"] else "FAILED"
        print(
            f"  {state}" + (f" (largest delta {verdict['delta']})" if verdict["delta"] is not None else ""), flush=True
        )
    record["delta"] = max(deltas) if deltas else None
    if any(not g["ok"] for g in record["groups"]):
        record["status"] = "failed"
    elif not record["groups"]:
        record["status"] = "unverifiable"
    elif record["skipped"]:
        record["status"] = "partial"
    return record


def submissions(*, all_: bool, paths: list[str]) -> list[Path]:
    if all_:
        out = []
        for suite_dir in sorted(p for p in RESULTS.iterdir() if p.is_dir() and p.name not in NON_SUITE_ROOTS):
            for sub in sorted(p for p in suite_dir.iterdir() if p.is_dir()):
                if not (sub / PROVISIONAL_MARKER).exists() and _load_results(sub):
                    out.append(sub)
        return out
    return [Path(p).resolve() for p in paths]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("submissions", nargs="*", help="submission directories (results/<suite>/<date>-<name>)")
    ap.add_argument("--all", action="store_true", help="every submission without PROVISIONAL.md")
    ap.add_argument("--write", action="store_true", help="write VERIFIED.json into each submission directory")
    ap.add_argument("--out", default="bench_results/verify", help="where the re-runs and logs go")
    ap.add_argument("--tolerance", type=float, default=0.10, help="largest allowed success-rate difference per task")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--python", default=sys.executable, help="interpreter that runs `python -m metasim`")
    ap.add_argument("--policy-url", help="a running `bench serve` for submissions made with a served policy")
    ap.add_argument("--by", default=os.environ.get("ROBOVERSE_VERIFIER") or platform.node(), help="who verified")
    args = ap.parse_args(argv)
    targets = submissions(all_=args.all, paths=args.submissions)
    if not targets:
        print("no reproducible submission to verify" if args.all else "give a submission directory or --all")
        return 0
    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    status = 0
    for folder in targets:
        record = verify(
            folder,
            out=out,
            tolerance=args.tolerance,
            python=args.python,
            device=args.device,
            policy_url=args.policy_url,
            by=args.by,
        )
        text = json.dumps(record, indent=2) + "\n"
        (out / folder.name / VERIFIED_MARKER).parent.mkdir(parents=True, exist_ok=True)
        (out / folder.name / VERIFIED_MARKER).write_text(text)
        if args.write:
            (folder / VERIFIED_MARKER).write_text(text)
        print(
            f"{folder.relative_to(RESULTS)}: {record['status']}"
            + (f", delta {record['delta']}" if record["delta"] is not None else "")
        )
        for skipped in record["skipped"]:
            print(f"  skipped {skipped['group']}: {skipped['why']}")
        if record["status"] == "failed":
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
