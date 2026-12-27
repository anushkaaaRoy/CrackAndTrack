from pathlib import Path

import pytest

from scripts.train_model import _require_resume_checkpoint, _validate_resumable_state


def test_resume_requires_an_existing_checkpoint(tmp_path):
    missing = tmp_path / "missing.pt"

    with pytest.raises(SystemExit, match="Resume checkpoint not found"):
        _require_resume_checkpoint(missing)


def test_resume_rejects_checkpoints_without_optimizer_state(tmp_path):
    checkpoint = tmp_path / "best.pt"

    with pytest.raises(SystemExit, match="will not silently start a new training run"):
        _validate_resumable_state({"epoch": 10, "optimizer": None}, checkpoint)


def test_resume_accepts_an_interrupted_checkpoint_with_optimizer_state(tmp_path):
    checkpoint = tmp_path / "last.pt"

    _validate_resumable_state({"epoch": 10, "optimizer": {}}, checkpoint)
