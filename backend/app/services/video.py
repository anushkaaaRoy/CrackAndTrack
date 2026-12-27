import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import cv2

from app.services.inference import detector, estimate_severity
from geolocation.gpx_reader import GPXPoint, coordinate_at


def process_video(
    path: str,
    confidence_threshold: float = 0.25,
    gps_track: list[GPXPoint] | None = None,
    observed_at: datetime | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict:
    source = Path(path)
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ValueError("Could not open the uploaded video.")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("The uploaded video has invalid frame dimensions.")
    if fps <= 0:
        fps = 25.0
    video_start = observed_at or (gps_track[0].timestamp if gps_track else datetime.now(timezone.utc))
    if video_start.tzinfo is None:
        video_start = video_start.replace(tzinfo=timezone.utc)
    else:
        video_start = video_start.astimezone(timezone.utc)

    if detector.status == "model_not_configured":
        capture.release()
        return {
            "detection_count": 0,
            "track_count": 0,
            "processing_status": "model_not_configured",
            "annotated_path": None,
            "model_mode": "demo",
            "frame_count": total_frames,
            "video_tracks": [],
        }
    if detector.status != "model_ready" or detector.model is None:
        capture.release()
        raise RuntimeError(detector.error or "The configured pothole model is unavailable.")

    output_path = Path("storage/processed") / f"{source.stem}-tracked.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError("Could not create the annotated video file.")

    frame_count = 0
    tracks: dict[int, dict] = {}
    try:
        with detector.model_lock:
            model = detector.model
            predictor = getattr(model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                predictor.trackers = []

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index = frame_count
                frame_count += 1
                if frame_index % 2:
                    writer.write(frame)
                    continue

                result = model.track(
                    frame,
                    conf=confidence_threshold,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )[0]
                writer.write(result.plot())
                boxes = result.boxes
                if boxes is not None and boxes.id is not None and boxes.xyxy is not None:
                    ids = boxes.id.cpu().int().tolist()
                    coordinates = boxes.xyxy.cpu().tolist()
                    confidences = boxes.conf.cpu().tolist()
                    classes = boxes.cls.cpu().int().tolist()
                    for track_id, bbox, confidence, class_id in zip(ids, coordinates, confidences, classes):
                        if class_id != 0:
                            continue
                        x1, y1, x2, y2 = (float(value) for value in bbox)
                        area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (width * height) * 100
                        timestamp = video_start + timedelta(seconds=frame_index / fps)
                        position = coordinate_at(gps_track or [], timestamp)
                        track = tracks.setdefault(track_id, {
                            "track_id": track_id,
                            "first_frame": frame_index,
                            "last_frame": frame_index,
                            "confidences": [],
                            "max_area_ratio": 0.0,
                            "history": [],
                        })
                        track["last_frame"] = frame_index
                        track["confidences"].append(float(confidence))
                        track["max_area_ratio"] = max(track["max_area_ratio"], area_ratio)
                        entry = {
                            "frame": frame_index,
                            "timestamp": timestamp.isoformat(),
                            "bbox": [x1, y1, x2, y2],
                            "confidence": float(confidence),
                            "severity": estimate_severity(area_ratio),
                            "area_ratio": area_ratio,
                        }
                        if position is not None:
                            entry["latitude"], entry["longitude"] = position
                        track["history"].append(entry)

                if progress_callback and (frame_count % 10 == 0 or (total_frames and frame_count >= total_frames)):
                    progress_callback(frame_count, total_frames)

        if frame_count == 0:
            raise ValueError("The uploaded video contains no readable frames.")
        summaries = []
        for track in tracks.values():
            summaries.append({
                "track_id": track["track_id"],
                "first_frame": track["first_frame"],
                "last_frame": track["last_frame"],
                "mean_confidence": sum(track["confidences"]) / len(track["confidences"]),
                "max_area_ratio": track["max_area_ratio"],
                "severity": estimate_severity(track["max_area_ratio"]),
                "history_json": json.dumps(track["history"], separators=(",", ":")),
            })
        if progress_callback:
            progress_callback(frame_count, total_frames or frame_count)
        return {
            "detection_count": len(summaries),
            "track_count": len(summaries),
            "processing_status": "completed",
            "annotated_path": str(output_path).replace("\\", "/"),
            "model_mode": "trained",
            "frame_count": frame_count,
            "video_tracks": summaries,
            "gpx_point_count": len(gps_track or []),
            "geolocated_track_samples": sum(
                1 for track in summaries for point in json.loads(track["history_json"]) if "latitude" in point
            ),
        }
    except Exception:
        capture.release()
        writer.release()
        output_path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()
        writer.release()
