"""Evidence videos: the evaluator's ``on_observation`` hook and :class:`metasim.bench.video.EpisodeVideoRecorder`.

Simulator-free: a scripted env renders a synthetic camera whose pixel value is the step count, so the
frames a file holds can be checked against the episode it belongs to.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from metasim.bench import EpisodeVideoRecorder, EvalProtocol, HoldPolicy, evaluate
from metasim.bench.video import frame_from_observation

from .test_bench_general import _episode, _ScriptedEnv


class _CameraEnv(_ScriptedEnv):
    """``_ScriptedEnv`` whose observations carry a ``front`` camera: pixel value = steps into the episode."""

    def __init__(self, num_envs, schedule, pool_size=0, dtype=torch.uint8):
        super().__init__(num_envs, schedule, pool_size)
        self.dtype = dtype

    def _obs(self):
        n = self.num_envs
        rgb = torch.zeros(n, 4, 6, 3, dtype=torch.float32)
        for i in range(n):
            rgb[i] = float(self.steps[i])
        if self.dtype == torch.float32:
            rgb = rgb / 255.0  # floats are 0..1
        else:
            rgb = rgb.to(self.dtype)
        return SimpleNamespace(cameras={"front": SimpleNamespace(rgb=rgb, depth=None)})

    def reset(self, states=None, env_ids=None, seed=None):
        super().reset(states, env_ids, seed)
        return self._obs(), {}

    def _observation(self, states):
        return self._obs()

    def step(self, actions):
        _, reward, terminated, time_out, info = super().step(actions)
        return self._obs(), reward, terminated, time_out, info


def _frames(path: str) -> list[np.ndarray]:
    import imageio.v2 as iio

    with iio.get_reader(path, format="FFMPEG") as reader:
        return [np.asarray(f) for f in reader]


def test_frame_from_observation_converts_dtypes_and_names_what_is_missing():
    obs = SimpleNamespace(
        cameras={
            "a": SimpleNamespace(rgb=torch.full((1, 2, 2, 3), 0.5)),
            "b": SimpleNamespace(rgb=np.full((1, 2, 2, 4), 300, dtype=np.int32)),
            "c": SimpleNamespace(rgb=None),
        }
    )
    assert frame_from_observation(obs, "a", 0).dtype == np.uint8
    assert int(frame_from_observation(obs, "a", 0)[0, 0, 0]) == 128, "floats are read as 0..1"
    b = frame_from_observation(obs, "b", 0)
    assert b.shape == (2, 2, 3) and int(b.max()) == 255, "an alpha channel is dropped and integers are clipped"
    with pytest.raises(ValueError, match=r"renders no camera named 'zz'.*\['a', 'b', 'c'\]"):
        frame_from_observation(obs, "zz", 0)
    with pytest.raises(ValueError, match="renders no rgb"):
        frame_from_observation(obs, "c", 0)
    with pytest.raises(ValueError, match="renders no camera; add one"):
        frame_from_observation(SimpleNamespace(cameras={}), "a", 0)
    with pytest.raises(ValueError, match="renders no camera; add one"):
        frame_from_observation(("obs", 1), "a", 0)


def test_evaluate_hands_every_observation_to_the_hook_with_the_scoring_slots():
    """Reset and step observations reach ``on_observation``; a slot that just restarted is reported once."""
    env = _CameraEnv(num_envs=2, schedule=[(None, 3, False), (None, 5, False)], pool_size=2)
    seen: list[dict[int, int]] = []
    evaluate(
        env,
        HoldPolicy(),
        EvalProtocol(episodes=3, seed=0),
        on_observation=lambda obs, running: seen.append(dict(running)),
    )
    # start: both slots scoring episodes 0 and 1; three steps; slot 0 ends (3 steps), restarts as episode 2
    assert seen[0] == {0: 0, 1: 1}
    assert seen[1:4] == [{0: 0, 1: 1}] * 3, "every step's observation is reported for the running slots"
    assert seen[4] == {0: 2}, "after a restart only the restarted slot is reported, once, with its new episode"
    counts = {}
    for running in seen:
        for episode in running.values():
            counts[episode] = counts.get(episode, 0) + 1
    assert counts == {0: 4, 1: 6, 2: 4}, "an episode of n steps is observed n+1 times: the reset frame plus n steps"


def test_recorder_writes_one_file_per_episode_with_the_episode_frames(tmp_path):
    env = _CameraEnv(num_envs=1, schedule=[(2, 3, True), (None, 2, False)], pool_size=2)
    rec = EpisodeVideoRecorder(tmp_path / "vids", stem="t__bot__fake__hold", camera="front")
    result = evaluate(
        env,
        HoldPolicy(),
        EvalProtocol(episodes=2, seed=0),
        on_episode=rec.on_episode,
        on_observation=rec.on_observation,
        task_name="t",
    )
    assert sorted(p.name for p in (tmp_path / "vids").iterdir()) == [
        "t__bot__fake__hold__ep000.mp4",
        "t__bot__fake__hold__ep001.mp4",
    ]
    f0, f1 = _frames(rec.paths[0]), _frames(rec.paths[1])
    assert len(f0) == 4 and len(f1) == 3, "reset frame + one per step; the file ends with the episode's last step"
    # the pixel value is the step count (yuv420p rounds a flat grey by at most a couple of levels)
    assert [int(np.median(f[..., 0])) for f in f0] == pytest.approx([0, 1, 2, 3], abs=2)
    assert [int(np.median(f[..., 0])) for f in f1] == pytest.approx([0, 1, 2], abs=2)
    summary = rec.summary()
    assert summary["camera"] == "front" and summary["frame_shape"] == [4, 6] and summary["fps"] == 30
    assert summary["episodes"] == {"0": "t__bot__fake__hold__ep000.mp4", "1": "t__bot__fake__hold__ep001.mp4"}
    assert "not_recorded" not in summary
    result.notes["videos"] = summary
    json.dumps(result.notes)  # what bench run stores must be JSON


def test_recorder_takes_the_first_camera_and_honours_max_episodes(tmp_path):
    env = _CameraEnv(num_envs=2, schedule=[(None, 2, False)], pool_size=1, dtype=torch.float32)
    rec = EpisodeVideoRecorder(tmp_path, stem="x", max_episodes=1)
    evaluate(
        env,
        HoldPolicy(),
        EvalProtocol(episodes=4, seed=0),
        on_episode=rec.on_episode,
        on_observation=rec.on_observation,
    )
    assert rec.camera == "front", "no camera named: the first rendered camera is recorded"
    assert sorted(rec.paths) == [0]
    assert rec.summary()["not_recorded"] == [1, 2, 3]
    assert len(_frames(rec.paths[0])) == 3


def test_recorder_refuses_an_observation_without_cameras_and_bad_settings(tmp_path):
    rec = EpisodeVideoRecorder(tmp_path)
    rec.on_observation(("obs", 1), {})  # nothing scoring yet: nothing to look at
    with pytest.raises(ValueError, match="renders no camera; add one"):
        rec.on_observation(("obs", 1), {0: 0})
    with pytest.raises(ValueError, match="fps"):
        EpisodeVideoRecorder(tmp_path, fps=0)
    with pytest.raises(ValueError, match="max_episodes"):
        EpisodeVideoRecorder(tmp_path, max_episodes=-1)
    assert EpisodeVideoRecorder(tmp_path, stem="a b/c").stem == "a_b_c", "the stem is a file-name-safe slug"


def test_recorder_warns_and_skips_an_episode_that_has_no_frames(tmp_path):
    rec = EpisodeVideoRecorder(tmp_path)
    rec.on_episode(_episode(3, True))
    assert rec.paths == {} and not list(tmp_path.iterdir())


def test_video_cameras_adds_front_only_to_a_task_without_a_camera(monkeypatch, capsys):
    import metasim.__main__ as cli
    import metasim.task.registry as registry

    classes = {
        "blind": SimpleNamespace(scenario=SimpleNamespace(cameras=[])),
        "sighted": SimpleNamespace(scenario=SimpleNamespace(cameras=[SimpleNamespace(name="wrist")])),
    }
    monkeypatch.setattr(registry, "get_task_class", lambda name: classes[name])
    assert cli._video_cameras("blind", ["side"], video=None, camera=None) == ["side"], "no --video: untouched"
    assert cli._video_cameras("blind", None, video="v", camera=None) == ["front"]
    assert "adding the `front` preset" in capsys.readouterr().err
    assert cli._video_cameras("blind", ["side"], video="v", camera=None) == ["side"], "a --camera preset is enough"
    assert cli._video_cameras("sighted", None, video="v", camera=None) is None, "the task's own camera is recorded"
    assert cli._video_cameras("sighted", None, video="v", camera="wrist") is None
    assert cli._video_cameras("sighted", None, video="v", camera="top") == ["top"], "a preset name is added"
    with pytest.raises(SystemExit, match="renders \\['wrist'\\]"):
        cli._video_cameras("sighted", None, video="v", camera="nope")


def test_video_recorder_maps_the_il_preset_to_its_camera_name(tmp_path):
    import argparse

    import metasim.__main__ as cli

    assert cli._video_recorder(argparse.Namespace(video=None), stem="s") is None
    rec = cli._video_recorder(argparse.Namespace(video=str(tmp_path), video_camera="il", video_episodes=2), stem="s")
    assert rec.camera == "camera0" and rec.max_episodes == 2 and rec.stem == "s"
