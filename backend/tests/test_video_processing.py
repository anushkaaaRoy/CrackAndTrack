import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.inference import detector
from app.services.video import process_video


def test_video_without_checkpoint_is_not_reported_as_analyzed(tmp_path, monkeypatch):
    video_path = tmp_path / "short.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (32, 32))
    if not writer.isOpened():
        writer.release()
        pytest.skip("MJPG video writer is unavailable in this OpenCV build.")
    writer.write(np.zeros((32, 32, 3), dtype="uint8"))
    writer.release()

    monkeypatch.setattr(detector, "status", "model_not_configured")
    monkeypatch.setattr(detector, "model", None)
    result = process_video(str(video_path))

    assert result["model_mode"] == "demo"
    assert result["processing_status"] == "model_not_configured"
    assert result["detection_count"] == result["track_count"] == 0
    assert result["annotated_path"] is None
