"""Evidence videos: one mp4 per scored episode, recorded from a camera the task renders.

A result file says *that* a policy succeeded; the video shows *how*. A leaderboard row, a bug report
about a checker, or a demo set under review all need the frames behind the number, so the recorder
hangs off :func:`metasim.bench.evaluate`'s ``on_observation`` hook and writes the camera the policy
(or the reviewer) looks through, exactly as the backend rendered it: no extra lighting, no overlay,
nothing the policy did not see. ``python -m metasim bench run|health --video DIR`` is the command line.

The frames are the ``rgb`` of one :class:`~metasim.types.CameraState` of each observation, per env
slot, from the reset that starts an episode to the step that ends it. Files are named after the
episode index, so a row in the result's ``episodes`` list and its file match by number.
"""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
from loguru import logger as log

__all__ = ["EpisodeVideoRecorder", "frame_from_observation"]


def _to_uint8(rgb: Any) -> np.ndarray:
    """One camera image (H, W, 3) of any backend's dtype as uint8; floats are read as 0..1."""
    arr = rgb.detach().cpu().numpy() if hasattr(rgb, "detach") else np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"camera frame must be (H, W, 3) or (H, W, 4), got {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        return (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def frame_from_observation(obs: Any, camera: str, env_id: int) -> np.ndarray:
    """The uint8 ``rgb`` frame of ``camera`` for env slot ``env_id`` in ``obs``.

    Raises:
        ValueError: ``obs`` renders no cameras, does not render ``camera``, or the camera has no ``rgb``.
    """
    cameras = getattr(obs, "cameras", None)
    if not isinstance(cameras, dict) or not cameras:
        raise ValueError(
            "the observation renders no camera; add one to the scenario (`--camera front` on the command line) "
            "to record a video"
        )
    if camera not in cameras:
        raise ValueError(f"the observation renders no camera named {camera!r}; it renders {sorted(cameras)}")
    rgb = getattr(cameras[camera], "rgb", None)
    if rgb is None:
        raise ValueError(
            f"camera {camera!r} renders no rgb (data_types={getattr(cameras[camera], 'data_types', None)})"
        )
    return _to_uint8(rgb[env_id])


class EpisodeVideoRecorder:
    """Collect the frames of every scored episode and write one mp4 per episode.

    Pass :meth:`on_observation` and :meth:`on_episode` to :func:`metasim.bench.evaluate`. The camera is
    the first one the observation renders unless ``camera`` names it. ``max_episodes`` caps how many
    episodes are written (the first N by episode index); the rest are scored but not recorded.

    Args:
        out_dir: Directory the files go to; created on the first write.
        stem: File name prefix, e.g. ``pick_cube__franka__mujoco__replay``; the file is
            ``<stem>__ep<index:03d>.mp4``.
        camera: Name of the camera to record; ``None`` takes the first camera of the observation.
        fps: Frames per second written to the container (one frame per control step).
        max_episodes: Record at most this many episodes; ``None`` records every scored episode.
    """

    def __init__(
        self,
        out_dir: str | os.PathLike,
        *,
        stem: str = "episode",
        camera: str | None = None,
        fps: int = 30,
        max_episodes: int | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError(f"fps must be positive, got {fps}")
        if max_episodes is not None and max_episodes < 0:
            raise ValueError(f"max_episodes must be >= 0 or None, got {max_episodes}")
        self.out_dir = str(out_dir)
        self.stem = re.sub(r"[^A-Za-z0-9_.+-]+", "_", stem) or "episode"
        self.camera = camera
        self.fps = int(fps)
        self.max_episodes = max_episodes
        self._frames: dict[int, list[np.ndarray]] = {}  # episode index -> frames
        self.paths: dict[int, str] = {}
        self.skipped: list[int] = []
        self.frame_shape: tuple[int, int] | None = None

    # -- evaluator hooks -------------------------------------------------------------------------------

    def _wanted(self, episode: int) -> bool:
        return self.max_episodes is None or episode < self.max_episodes

    def on_observation(self, obs: Any, running: dict[int, int]) -> None:
        """Keep the frame of every running slot: ``running`` maps env slot -> episode index."""
        if not running:
            return
        if self.camera is None:
            cameras = getattr(obs, "cameras", None)
            if not isinstance(cameras, dict) or not cameras:
                raise ValueError(
                    "the observation renders no camera; add one to the scenario (`--camera front` on the command "
                    "line) to record a video"
                )
            self.camera = next(iter(cameras))
        for env_id, episode in running.items():
            if not self._wanted(episode):
                continue
            frame = frame_from_observation(obs, self.camera, env_id)
            if self.frame_shape is None:
                self.frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
            self._frames.setdefault(episode, []).append(frame)

    def on_episode(self, episode: Any) -> None:
        """Write the finished episode's frames (``episode`` is an :class:`~metasim.bench.EpisodeResult`)."""
        index = int(episode.index)
        frames = self._frames.pop(index, None)
        if not self._wanted(index):
            self.skipped.append(index)
            return
        if not frames:
            log.warning(f"bench video: episode {index} ended with no frames recorded; nothing written")
            return
        path = os.path.join(self.out_dir, f"{self.stem}__ep{index:03d}.mp4")
        self.write(path, frames)
        self.paths[index] = path

    # -- output ----------------------------------------------------------------------------------------

    def write(self, path: str, frames: list[np.ndarray]) -> None:
        """Encode ``frames`` (uint8 (H, W, 3), all the same size) into ``path`` as H.264 mp4."""
        import imageio.v2 as iio

        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # macro_block_size=1 keeps the frame size the backend rendered (the ffmpeg plugin would otherwise pad to
        # a multiple of 16 and warn); the pixel format stays yuv420p so every player opens the file
        with iio.get_writer(
            path, format="FFMPEG", mode="I", fps=self.fps, codec="libx264", quality=8, macro_block_size=1
        ) as writer:
            for frame in frames:
                writer.append_data(frame)

    def summary(self) -> dict[str, Any]:
        """What goes into the result's ``notes["videos"]``: where the files are and which episodes have one."""
        return {
            "dir": self.out_dir,
            "camera": self.camera,
            "fps": self.fps,
            "frame_shape": list(self.frame_shape) if self.frame_shape else None,
            "episodes": {str(i): os.path.basename(p) for i, p in sorted(self.paths.items())},
            **({"not_recorded": sorted(self.skipped)} if self.skipped else {}),
        }
