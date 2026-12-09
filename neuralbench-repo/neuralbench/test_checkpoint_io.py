# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
from pathlib import Path
from unittest.mock import patch

import lightning.pytorch as pl
import pytest
import torch
from lightning.pytorch.plugins.io import TorchCheckpointIO
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy

from .utils import TrainerConfig, _LocalCheckpointIO


@pytest.mark.skipif(os.name != "posix", reason="POSIX publication permissions")
@pytest.mark.parametrize("mask", [0o022, 0o077])
def test_local_checkpoint_publication(tmp_path: Path, mask: int) -> None:
    plugin = _LocalCheckpointIO()
    target = tmp_path / "weights" / "best.ckpt"
    default = tmp_path / "default.ckpt"
    source = {"epoch": 3, "weight": torch.arange(4)}
    old = os.umask(mask)
    try:
        TorchCheckpointIO().save_checkpoint(source, default)
        plugin.save_checkpoint(source, target)
        assert target.read_bytes() == default.read_bytes()
        assert target.stat().st_mode & 0o777 == 0o666 & ~mask
        first = target.read_bytes()
        for failed in ("torch.save", "pathlib.Path.replace"):
            with (
                patch(failed, side_effect=OSError("save failed")),
                pytest.raises(OSError),
            ):
                plugin.save_checkpoint({"epoch": 4}, target)
            assert target.read_bytes() == first
            assert list(target.parent.iterdir()) == [target]
        plugin.save_checkpoint({"epoch": 5}, target)
        assert plugin.load_checkpoint(target)["epoch"] == 5
    finally:
        os.umask(old)


def test_other_checkpoint_stores_use_lightning(tmp_path: Path) -> None:
    plugin = _LocalCheckpointIO()
    remote = "memory://neuralbench-tests/best.ckpt"
    plugin.save_checkpoint({"epoch": 2}, remote)
    assert plugin.load_checkpoint(remote)["epoch"] == 2
    plugin.remove_checkpoint(remote)
    with pytest.raises(TypeError, match="storage_options"):
        plugin.save_checkpoint({}, tmp_path / "best.ckpt", storage_options={})
    for path in (
        "relative/best.ckpt",
        "//server/share/best.ckpt",
        "file:///absolute/best.ckpt",
        "simplecache::memory://file",
    ):
        with patch.object(TorchCheckpointIO, "save_checkpoint") as original:
            plugin.save_checkpoint({}, path)
            original.assert_called_once_with({}, path, None)


@pytest.mark.skipif(os.name != "posix", reason="POSIX checkpoint integration")
def test_trainer_installs_only_for_supported_strategies(monkeypatch) -> None:
    def build():
        return TrainerConfig(n_epochs=1, accelerator="cpu").build(
            logger=False, callbacks=[]
        )

    assert type(build().strategy.checkpoint_io) is _LocalCheckpointIO

    class CustomStrategy(SingleDeviceStrategy):
        pass

    class CustomIO(TorchCheckpointIO):
        pass

    for strategy, expected in [
        (DDPStrategy(), _LocalCheckpointIO),
        (CustomStrategy(device="cpu"), TorchCheckpointIO),
        (SingleDeviceStrategy(device="cpu", checkpoint_io=CustomIO()), CustomIO),
    ]:
        monkeypatch.setattr(
            pl, "Trainer", lambda **kw: type("T", (), {"strategy": strategy})()
        )
        assert type(build().strategy.checkpoint_io) is expected
