import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.core.config import settings
from app.services.inference import detector


def test_missing_configured_checkpoint_has_explicit_status(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "model_name", "YOLO26s")
    monkeypatch.setattr(settings, "model_path", str(tmp_path / "missing.pt"))
    monkeypatch.setattr(detector, "model", None)
    monkeypatch.setattr(detector, "status", "model_not_configured")
    monkeypatch.setattr(detector, "error", "")
    monkeypatch.setattr(detector, "model_version", "")

    status = detector.load()

    assert status["status"] == "inference_failed"
    assert "does not exist" in status["error"]
