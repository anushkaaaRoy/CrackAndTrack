import asyncio
import sys
from io import BytesIO
from pathlib import Path

import pytest
from fastapi import BackgroundTasks, HTTPException
from starlette.datastructures import UploadFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.api import observations


def test_malformed_gpx_upload_returns_unprocessable_entity(tmp_path, monkeypatch):
    monkeypatch.setattr(
        observations,
        "_safe_upload",
        lambda upload, kind: tmp_path / f"{kind}{Path(upload.filename).suffix}",
    )
    video = UploadFile(filename="clip.mp4", file=BytesIO(b"not a video"))
    gpx = UploadFile(filename="route.gpx", file=BytesIO(b"<gpx><trk>"))

    async def submit():
        return await observations.submit_video(
            background_tasks=BackgroundTasks(),
            file=video,
            gps_track_file=gpx,
            latitude=None,
            longitude=None,
            gps_accuracy_m=None,
            location_source=None,
            observed_at=None,
            db=None,
        )

    with pytest.raises(HTTPException) as error:
        asyncio.run(submit())

    assert error.value.status_code == 422
    assert error.value.detail.startswith("Could not read GPX track:")
