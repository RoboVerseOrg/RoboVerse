#!/usr/bin/env python
"""Freeze the asset manifest of a benchmark suite: every file its tasks load, with sha256, size and the Hub revision.

A benchmark number is only reproducible when the bytes it was scored on are known. The manifest lists, for one
suite on its backend, the robot assets (the MJCF / USD the engine loads and every mesh, texture and include it
references), the demo files the instances come from, and the Hub revision they were fetched at.
``roboverse_pack/suites/__init__.py`` attaches it to the suite; ``bench suite run`` then pins downloads to the
revision and ``bench validate --suite`` / the leaderboard build refuse a result whose hashes differ::

    python tools/assets/freeze_suite_manifest.py --suite tabletop-mujoco            # write the manifest
    python tools/assets/freeze_suite_manifest.py --suite tabletop-mujoco --check    # the local files still match it

Run from the repository root with the suite's assets downloaded (one `bench health` or `bench run` per task does
it). The Hub revision is the dataset repository's current commit when the Hub is reachable, else the one already in
the manifest. Re-freeze deliberately when an asset or a demo set is re-published, in the same PR as the change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "packages" / "metasim"))
sys.path.insert(0, str(REPO))
MANIFESTS = REPO / "roboverse_pack" / "suites" / "manifests"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(path: Path, configured: str) -> str:
    """The manifest key: the configured ``roboverse_data/...`` path, or the path relative to the data root."""
    if configured.startswith(("roboverse_data/", "roboverse_pack/")):  # Hub assets, or instance sets in the repository
        return configured
    text = path.as_posix()
    marker = "roboverse_data/"
    return text[text.index(marker) :] if marker in text else text


def collect(suite_name: str, *, sim: str | None, device: str) -> dict:
    """Build every task of the suite on ``sim`` and hash what it loads."""
    import torch

    from metasim.bench import get_suite
    from metasim.task.registry import get_task_class
    from metasim.utils.parse_util import extract_paths_from_mjcf
    from metasim.utils.trajectory import _asset_files, resolve_demo_file, scenario_entities

    suite = get_suite(suite_name)
    sim = sim or suite.simulator
    if not sim:
        raise SystemExit(f"suite {suite_name!r} names no simulator; pass --sim")
    assets: dict[str, dict] = {}
    tasks: dict[str, dict] = {}

    def add(configured: str, path: Path) -> str:
        key = _relative(path, configured)
        assets.setdefault(key, {"sha256": _sha256(path), "bytes": path.stat().st_size})
        return key

    for split, entry in suite.entries():
        cls = get_task_class(entry.task)
        scenario = cls.scenario.replace(simulator=sim, num_envs=1, headless=True)
        if entry.robots:
            scenario = scenario.replace(robots=list(entry.robots))
        env = cls(scenario, device)
        if entry.demos:  # the suite scores on its own instance set, so that is the demo file to freeze
            env.traj_filepath = entry.demos
        try:
            loaded: list[str] = []
            # the launched handler's scenario, the one provenance hashes: a task may add objects or a scene on construction
            launched = getattr(getattr(env, "handler", None), "scenario", None) or scenario
            for cfg in scenario_entities(launched):
                files, unresolved = _asset_files(cfg, sim)
                if unresolved:
                    raise SystemExit(f"{entry.task}: asset(s) of {cfg.name!r} not on this machine: {unresolved}")
                for configured, path in files.values():
                    loaded.append(add(configured, path))
                    if path.suffix == ".xml":  # the meshes, textures and includes the MJCF pulls in are assets too
                        for ref in extract_paths_from_mjcf(str(path)):
                            ref_path = Path(ref)
                            if ref_path.is_file():
                                add(_relative(ref_path, ref), ref_path)
            demo = None
            traj = getattr(env, "traj_filepath", None)
            if isinstance(traj, str) and traj:
                found = resolve_demo_file(traj, [r.name for r in launched.robots])
                if found is not None:
                    demo = add(*found)
                if demo is None:
                    raise SystemExit(
                        f"{entry.task}: demo file {traj} is not on this machine; run the task once to fetch it"
                    )
            tasks[entry.task] = {"split": split, "assets": sorted(set(loaded)), "demo_file": demo}
        finally:
            env.close()
    del torch
    return {
        "suite": suite.name,
        "simulator": sim,
        "hub_revision": _hub_revision(),
        "assets": dict(sorted(assets.items())),
        "tasks": tasks,
    }


def _hub_revision() -> str | None:
    """The data repository's current commit sha, or None when the Hub is unreachable."""
    try:
        from huggingface_hub import HfApi

        from metasim.utils.hf_util import REPO_ID

        return HfApi().dataset_info(REPO_ID).sha
    except Exception as err:  # offline: the caller keeps the committed revision
        print(f"Hub unreachable ({type(err).__name__}); keeping the committed revision", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--sim", help="backend (default: the suite's)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--check",
        action="store_true",
        help="compare the local files with the committed manifest; exit 1 on a difference",
    )
    args = ap.parse_args(argv)
    target = MANIFESTS / f"{args.suite}.json"
    committed = json.loads(target.read_text()) if target.exists() else None
    fresh = collect(args.suite, sim=args.sim, device=args.device)
    if fresh["hub_revision"] is None and committed:
        fresh["hub_revision"] = committed.get("hub_revision")
    if args.check:
        if committed is None:
            print(f"::error::{target.relative_to(REPO)} does not exist; run without --check to create it")
            return 1
        differences = []
        for path, meta in fresh["assets"].items():
            want = committed.get("assets", {}).get(path)
            if want is None:
                differences.append(f"{path}: not in the manifest")
            elif want.get("sha256") != meta["sha256"]:
                differences.append(f"{path}: sha256 differs")
        for path in set(committed.get("assets", {})) - set(fresh["assets"]):
            differences.append(f"{path}: in the manifest but no longer loaded")
        if differences:
            print("::error::" + "; ".join(differences))
            return 1
        print(f"{target.relative_to(REPO)} matches the local files ({len(fresh['assets'])} assets)")
        return 0
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(fresh, indent=2, sort_keys=False) + "\n")
    print(
        f"wrote {target.relative_to(REPO)}: {len(fresh['assets'])} asset(s) for {len(fresh['tasks'])} task(s), Hub revision {fresh['hub_revision']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
