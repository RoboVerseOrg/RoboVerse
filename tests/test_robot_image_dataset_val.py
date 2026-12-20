"""Regression: the IL validation dataset must not share IO buffers with train.

``RobotImageDataset.get_validation_dataset`` does ``copy.copy(self)`` (shallow),
so ``buffers`` / ``buffers_torch`` — the in-place destination of the
ndarray-index ``__getitem__`` fast path — were shared between the train and val
datasets. A val pass would scribble over a train batch (and vice-versa). The fix
re-allocates independent buffers for the val set. Backend-free: the dataset is
built via ``__new__`` with only the fields ``get_validation_dataset`` touches,
and ``SequenceSampler`` is stubbed so no replay buffer / zarr is needed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

# SequenceSampler is stubbed below, but importing the dataset module still pulls in
# zarr/numcodecs at module scope, so the `learn` extra is required to get this far.
pytestmark = pytest.mark.requires_optional("zarr", "numcodecs", extra="learn")


@pytest.mark.general
def test_image_batches_share_numpy_storage_on_cpu(monkeypatch):
    import roboverse_learn.il.datasets.robot_image_dataset as mod

    replay = mod.ReplayBuffer.create_empty_numpy()
    for value in (1, 2):
        replay.add_episode({"state": np.full((2, 3), value, dtype=np.float32)})
    monkeypatch.setattr(mod.ReplayBuffer, "copy_from_path", lambda *args, **kwargs: replay)
    train = mod.RobotImageDataset("unused", val_ratio=0.5, batch_size=1)
    validation = train.get_validation_dataset()

    for dataset in (train, validation):
        batch = dataset[np.array([0])]["state"]
        assert np.shares_memory(batch.numpy(), dataset.buffers["state"])
        torch.testing.assert_close(batch[0], dataset[0]["state"])
    assert not np.shares_memory(train.buffers["state"], validation.buffers["state"])


@pytest.mark.general
def test_validation_dataset_has_independent_buffers(monkeypatch):
    import roboverse_learn.il.datasets.robot_image_dataset as mod

    # Stub the sampler so get_validation_dataset needs no real replay buffer.
    monkeypatch.setattr(mod, "SequenceSampler", lambda **kw: object())

    ds = mod.RobotImageDataset.__new__(mod.RobotImageDataset)
    ds.replay_buffer = object()
    ds.horizon = 3
    ds.pad_before = 0
    ds.pad_after = 0
    ds.train_mask = np.array([True, True, False])
    ds.buffers = {"state": np.zeros((2, 3, 4), dtype=np.float32)}
    ds.buffers_torch = {k: torch.from_numpy(v) for k, v in ds.buffers.items()}

    val = ds.get_validation_dataset()

    # Independent memory (not the same objects).
    assert val.buffers["state"] is not ds.buffers["state"]
    assert val.buffers_torch["state"] is not ds.buffers_torch["state"]

    # Writing into val's buffer must not corrupt the train buffer.
    val.buffers["state"][:] = 7.0
    assert (ds.buffers["state"] == 0.0).all(), "val buffer write leaked into the train buffer"
