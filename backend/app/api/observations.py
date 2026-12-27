import csv
import io
import json
import logging
import math
import time
from xml.etree.ElementTree import ParseError
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database import SessionLocal, get_db
from app.models import (
    DetectionResult,
    DuplicateCandidate,
    Observation,
    PotholeGroup,
    ProcessingJob,
    VideoTrack,
)
from app.schemas import ObservationOut, ObservationUpdate
from app.services.inference import detector, estimate_severity, process_image
from app.services.video import process_video
from geolocation.duplicate_matching import duplicate_measurements
from geolocation.gpx_reader import GPXPoint, read_gpx_track
from geolocation.metadata_reader import read_image_metadata

router = APIRouter()
logger = logging.getLogger(__name__)
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png"}
ALLOWED_VIDEO_TYPES = {"video/mp4", "video/mpeg", "video/x-msvideo", "video/quicktime"}


def _safe_upload(upload: UploadFile, kind: str) -> Path:
    extension = Path(upload.filename or "").suffix.lower()
    if kind == "gpx":
        if extension != ".gpx":
            raise HTTPException(status_code=415, detail="GPS track must be a .gpx file")
    else:
        allowed = ALLOWED_IMAGE_TYPES if kind == "image" else ALLOWED_VIDEO_TYPES
        if upload.content_type not in allowed:
            raise HTTPException(status_code=415, detail="Unsupported file type")
        valid_extensions = {".jpg", ".jpeg", ".png"} if kind == "image" else {".mp4", ".mpeg", ".avi", ".mov", ".mkv"}
        if extension not in valid_extensions:
            raise HTTPException(status_code=415, detail="Unsupported file extension")
    upload_dir = Path("storage/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir / f"{uuid.uuid4().hex}{extension}"


def _coordinates(latitude: float | None, longitude: float | None) -> tuple[float | None, float | None]:
    if (latitude is None) != (longitude is None):
        raise HTTPException(status_code=422, detail="Latitude and longitude must be supplied together.")
    if latitude is not None and not -90 <= latitude <= 90:
        raise HTTPException(status_code=422, detail="Latitude must be between -90 and 90.")
    if longitude is not None and not -180 <= longitude <= 180:
        raise HTTPException(status_code=422, detail="Longitude must be between -180 and 180.")
    return latitude, longitude


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="observed_at must be a valid ISO-8601 timestamp.") from exc
    if parsed.tzinfo is None:
        raise HTTPException(status_code=422, detail="observed_at must include a timezone.")
    return parsed.astimezone(timezone.utc)


def _save_duplicate_candidates(db: Session, observation: Observation) -> None:
    if observation.detection_count <= 0 or observation.latitude is None or observation.longitude is None:
        return
    previous = (
        db.query(Observation)
        .filter(
            Observation.id != observation.id,
            Observation.detection_count > 0,
            Observation.latitude.is_not(None),
            Observation.longitude.is_not(None),
        )
        .all()
    )
    for other in previous:
        measured = duplicate_measurements(
            {
                "latitude": observation.latitude,
                "longitude": observation.longitude,
                "gps_accuracy_m": observation.gps_accuracy_m,
                "observed_at": observation.observed_at,
            },
            {
                "latitude": other.latitude,
                "longitude": other.longitude,
                "gps_accuracy_m": other.gps_accuracy_m,
                "observed_at": other.observed_at,
            },
            settings.duplicate_distance_meters,
            settings.duplicate_time_hours,
        )
        if measured is None:
            continue
        first_id, second_id = sorted((observation.id, other.id))
        exists = db.query(DuplicateCandidate.id).filter_by(
            first_observation_id=first_id,
            second_observation_id=second_id,
        ).first()
        if not exists:
            db.add(DuplicateCandidate(
                first_observation_id=first_id,
                second_observation_id=second_id,
                distance_m=measured[0],
                time_delta_hours=measured[1],
            ))


def _set_video_progress(job_id: str, observation_id: str, current: int, total: int) -> None:
    with SessionLocal() as db:
        job = db.get(ProcessingJob, job_id)
        observation = db.get(Observation, observation_id)
        if job is None or observation is None:
            raise RuntimeError("Video processing job or observation no longer exists.")
        job.status = "processing"
        job.current_frame = current
        job.total_frames = total
        job.progress = min(99, int(current * 100 / total)) if total else 0
        observation.processing_status = "processing"
        observation.processing_progress = job.progress
        db.commit()


def _process_video_job(
    job_id: str,
    observation_id: str,
    video_path: str,
    gpx_points: list[GPXPoint],
    observed_at: datetime,
) -> None:
    started = time.perf_counter()
    try:
        with SessionLocal() as db:
            job = db.get(ProcessingJob, job_id)
            observation = db.get(Observation, observation_id)
            if job is None or observation is None:
                raise RuntimeError("Video processing job or observation no longer exists.")
            job.status = "processing"
            observation.processing_status = "processing"
            db.commit()

        result = process_video(
            video_path,
            confidence_threshold=settings.confidence_threshold,
            gps_track=gpx_points,
            observed_at=observed_at,
            progress_callback=lambda current, total: _set_video_progress(job_id, observation_id, current, total),
        )
        with SessionLocal() as db:
            job = db.get(ProcessingJob, job_id)
            observation = db.get(Observation, observation_id)
            if job is None or observation is None:
                raise RuntimeError("Video processing job or observation no longer exists.")
            observation.annotated_path = result["annotated_path"]
            observation.detection_count = result["detection_count"]
            observation.track_count = result["track_count"]
            observation.processing_status = result["processing_status"]
            observation.processing_progress = 100
            observation.processing_error = result.get("error", "")
            observation.model_mode = result["model_mode"]
            observation.model_name = detector.model_name
            observation.model_version = detector.model_version
            observation.inference_time_ms = (time.perf_counter() - started) * 1000
            tracks = result["video_tracks"]
            observation.confidence = max((track["mean_confidence"] for track in tracks), default=0.0)
            observation.area_ratio = max((track["max_area_ratio"] for track in tracks), default=0.0)
            observation.severity = estimate_severity(observation.area_ratio) if tracks else "Unknown"
            observation.priority = "High" if observation.severity == "High" else ("Medium" if tracks else "Low")
            observation.priority_reasons = (
                f"ByteTrack identified {len(tracks)} unique track(s). Severity is estimated from image-box area; "
                f"GPS track samples mapped to {result.get('geolocated_track_samples', 0)} detection(s)."
                if result["model_mode"] == "trained"
                else "No trained pothole model is configured; the uploaded video was not analyzed."
            )
            if observation.latitude is None and tracks:
                for track in tracks:
                    history = json.loads(track["history_json"])
                    position = next((point for point in history if "latitude" in point), None)
                    if position:
                        observation.latitude = position["latitude"]
                        observation.longitude = position["longitude"]
                        observation.location_source = "gpx"
                        break
            for track in tracks:
                db.add(VideoTrack(observation_id=observation.id, **track))
            job.status = result["processing_status"]
            job.progress = 100
            job.current_frame = result.get("frame_count", 0)
            job.total_frames = result.get("frame_count", 0)
            job.error = result.get("error", "")
            db.flush()
            _save_duplicate_candidates(db, observation)
            db.commit()
    except Exception as exc:
        logger.exception("Video processing failed for observation %s", observation_id)
        with SessionLocal() as db:
            job = db.get(ProcessingJob, job_id)
            observation = db.get(Observation, observation_id)
            if job is not None:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.progress = 100
            if observation is not None:
                observation.processing_status = "failed"
                observation.processing_progress = 100
                observation.processing_error = f"{type(exc).__name__}: {exc}"
                observation.model_mode = "failed"
            db.commit()


@router.post("/observations/image", response_model=ObservationOut)
async def submit_image(
    file: UploadFile = File(...),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    gps_accuracy_m: float | None = Form(default=None),
    location_source: str | None = Form(default=None),
    observed_at: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    latitude, longitude = _coordinates(latitude, longitude)
    if gps_accuracy_m is not None and (not math.isfinite(gps_accuracy_m) or gps_accuracy_m < 0):
        raise HTTPException(status_code=422, detail="GPS accuracy must be a finite non-negative number.")
    path = _safe_upload(file, "image")
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB")
    path.write_bytes(content)
    metadata = read_image_metadata(str(path))
    if latitude is None:
        latitude, longitude = metadata["latitude"], metadata["longitude"]
        if latitude is not None:
            location_source = "exif"
    if gps_accuracy_m is None:
        gps_accuracy_m = metadata["gps_accuracy_m"]
    timestamp = metadata["observed_at"]
    timestamp_source = "exif" if timestamp else "upload_time"
    if timestamp is None:
        timestamp = _parse_timestamp(observed_at) or datetime.now(timezone.utc)
        timestamp_source = "user" if observed_at else "upload_time"

    result = process_image(str(path), confidence_threshold=settings.confidence_threshold)
    observation = Observation(
        source_type="image",
        evidence_path=str(path).replace("\\", "/"),
        annotated_path=result["annotated_path"],
        latitude=latitude,
        longitude=longitude,
        gps_accuracy_m=gps_accuracy_m,
        location_source=location_source or ("manual" if latitude is not None else "unknown"),
        observed_at=timestamp,
        timestamp_source=timestamp_source,
        detection_count=result["detection_count"],
        confidence=result["confidence"],
        severity=result["severity"],
        area_ratio=result["area_ratio"],
        priority=result["priority"],
        priority_reasons=result["priority_reasons"],
        model_mode=result["model_mode"],
        processing_status=result["model_status"],
        processing_progress=100,
        processing_error=result["priority_reasons"] if result["model_mode"] == "failed" else "",
        inference_time_ms=result["inference_time_ms"],
        model_name=result["model_name"],
        model_version=result["model_version"],
        iou_threshold=result["iou_threshold"],
    )
    for item in result["detections"]:
        bbox = item["bbox"]
        observation.detections.append(DetectionResult(
            bbox_x1=bbox[0],
            bbox_y1=bbox[1],
            bbox_x2=bbox[2],
            bbox_y2=bbox[3],
            confidence=item["confidence"],
            severity=item["severity"],
            area_ratio=item["area_ratio"],
        ))
    db.add(observation)
    db.flush()
    _save_duplicate_candidates(db, observation)
    db.commit()
    db.refresh(observation)
    return observation


@router.post("/observations/video", response_model=ObservationOut, status_code=202)
async def submit_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    gps_track_file: UploadFile | None = File(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    gps_accuracy_m: float | None = Form(default=None),
    location_source: str | None = Form(default=None),
    observed_at: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    latitude, longitude = _coordinates(latitude, longitude)
    if gps_accuracy_m is not None and (not math.isfinite(gps_accuracy_m) or gps_accuracy_m < 0):
        raise HTTPException(status_code=422, detail="GPS accuracy must be a finite non-negative number.")
    path = _safe_upload(file, "video")
    content = await file.read()
    if len(content) > 500 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 500 MB")
    path.write_bytes(content)
    gpx_points = []
    if gps_track_file is not None:
        gpx_path = _safe_upload(gps_track_file, "gpx")
        gpx_content = await gps_track_file.read()
        if len(gpx_content) > 20 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="GPX track exceeds 20 MB")
        gpx_path.write_bytes(gpx_content)
        try:
            gpx_points = read_gpx_track(gpx_path)
        except (OSError, ValueError, ParseError) as exc:
            raise HTTPException(status_code=422, detail=f"Could not read GPX track: {exc}") from exc
        if not gpx_points:
            raise HTTPException(status_code=422, detail="The GPX file has no timestamped track points.")

    timestamp = _parse_timestamp(observed_at)
    timestamp_source = "user" if timestamp else "upload_time"
    if timestamp is None and gpx_points:
        timestamp = gpx_points[0].timestamp
        timestamp_source = "gpx"
    timestamp = timestamp or datetime.now(timezone.utc)
    observation = Observation(
        source_type="video",
        evidence_path=str(path).replace("\\", "/"),
        latitude=latitude,
        longitude=longitude,
        gps_accuracy_m=gps_accuracy_m,
        location_source=location_source or ("manual" if latitude is not None else "unknown"),
        observed_at=timestamp,
        timestamp_source=timestamp_source,
        processing_status="queued",
        processing_progress=0,
        model_mode="pending",
        priority="Low",
        priority_reasons="Video analysis is queued.",
    )
    job = ProcessingJob(observation=observation)
    db.add(observation)
    db.add(job)
    db.flush()
    background_tasks.add_task(
        _process_video_job, job.id, observation.id, str(path), gpx_points, timestamp
    )
    db.commit()
    db.refresh(observation)
    return observation


@router.get("/observations", response_model=list[ObservationOut])
def list_observations(db: Session = Depends(get_db)):
    return db.query(Observation).order_by(Observation.created_at.desc()).all()


@router.get("/observations/{observation_id}", response_model=ObservationOut)
def get_observation(observation_id: str, db: Session = Depends(get_db)):
    item = db.get(Observation, observation_id)
    if not item:
        raise HTTPException(status_code=404, detail="Observation not found")
    return item


@router.get("/model/status")
def model_status():
    return detector.status_details()


@router.get("/jobs/{job_id}")
def get_processing_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(ProcessingJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Processing job not found")
    return {
        "id": job.id,
        "observation_id": job.observation_id,
        "status": job.status,
        "progress": job.progress,
        "current_frame": job.current_frame,
        "total_frames": job.total_frames,
        "error": job.error,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


@router.get("/observations/{observation_id}/tracks")
def list_video_tracks(observation_id: str, db: Session = Depends(get_db)):
    if not db.get(Observation, observation_id):
        raise HTTPException(status_code=404, detail="Observation not found")
    tracks = db.query(VideoTrack).filter_by(observation_id=observation_id).order_by(VideoTrack.track_id).all()
    return [{
        "track_id": track.track_id,
        "first_frame": track.first_frame,
        "last_frame": track.last_frame,
        "mean_confidence": track.mean_confidence,
        "max_area_ratio": track.max_area_ratio,
        "severity": track.severity,
        "history": json.loads(track.history_json),
    } for track in tracks]


@router.get("/observations/{observation_id}/detections")
def list_detections(observation_id: str, db: Session = Depends(get_db)):
    item = db.get(Observation, observation_id)
    if not item:
        raise HTTPException(status_code=404, detail="Observation not found")
    return [
        {
            "id": detection.id,
            "bbox": [detection.bbox_x1, detection.bbox_y1, detection.bbox_x2, detection.bbox_y2],
            "confidence": detection.confidence,
            "severity": detection.severity,
            "area_ratio": detection.area_ratio,
        }
        for detection in item.detections
    ]


@router.patch("/observations/{observation_id}", response_model=ObservationOut)
def update_observation(observation_id: str, update: ObservationUpdate, db: Session = Depends(get_db)):
    item = db.get(Observation, observation_id)
    if not item:
        raise HTTPException(status_code=404, detail="Observation not found")
    changes = update.model_dump(exclude_unset=True)
    if "latitude" in changes or "longitude" in changes:
        latitude, longitude = _coordinates(changes.get("latitude", item.latitude), changes.get("longitude", item.longitude))
        item.latitude, item.longitude = latitude, longitude
    if "location_source" in changes and not changes["location_source"]:
        raise HTTPException(status_code=422, detail="Location source must not be empty.")
    for key, value in changes.items():
        if key not in {"latitude", "longitude"}:
            setattr(item, key, value)
    db.commit()
    db.refresh(item)
    return item


@router.post("/observations/{observation_id}/verify", response_model=ObservationOut)
def verify_observation(observation_id: str, db: Session = Depends(get_db)):
    item = db.get(Observation, observation_id)
    if not item:
        raise HTTPException(status_code=404, detail="Observation not found")
    item.verification_status = "verified"
    db.commit()
    db.refresh(item)
    return item


@router.post("/observations/{observation_id}/reject", response_model=ObservationOut)
def reject_observation(observation_id: str, db: Session = Depends(get_db)):
    item = db.get(Observation, observation_id)
    if not item:
        raise HTTPException(status_code=404, detail="Observation not found")
    item.verification_status = "rejected"
    db.commit()
    db.refresh(item)
    return item


@router.get("/duplicates/candidates")
def list_duplicate_candidates(db: Session = Depends(get_db)):
    candidates = db.query(DuplicateCandidate).filter_by(review_status="pending").order_by(DuplicateCandidate.created_at.desc()).all()
    result = []
    for candidate in candidates:
        first = db.get(Observation, candidate.first_observation_id)
        second = db.get(Observation, candidate.second_observation_id)
        if first is None or second is None:
            continue
        result.append({
            "id": candidate.id,
            "distance_m": candidate.distance_m,
            "time_delta_hours": candidate.time_delta_hours,
            "first": {
                "id": first.id,
                "observed_at": first.observed_at,
                "severity": first.severity,
                "source_type": first.source_type,
            },
            "second": {
                "id": second.id,
                "observed_at": second.observed_at,
                "severity": second.severity,
                "source_type": second.source_type,
            },
        })
    return result


@router.post("/duplicates/{candidate_id}/{action}")
def review_duplicate(candidate_id: str, action: str, db: Session = Depends(get_db)):
    if action not in {"confirm", "reject"}:
        raise HTTPException(status_code=422, detail="Action must be 'confirm' or 'reject'.")
    candidate = db.get(DuplicateCandidate, candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Duplicate candidate not found")
    if candidate.review_status != "pending":
        raise HTTPException(status_code=409, detail="Duplicate candidate has already been reviewed.")
    candidate.review_status = "confirmed" if action == "confirm" else "rejected"
    candidate.reviewed_at = datetime.now(timezone.utc)
    if action == "confirm":
        first = db.get(Observation, candidate.first_observation_id)
        second = db.get(Observation, candidate.second_observation_id)
        group = first.pothole_group or second.pothole_group or PotholeGroup()
        db.add(group)
        db.flush()
        for observation in (first, second):
            if observation.pothole_group and observation.pothole_group.id != group.id:
                db.query(Observation).filter_by(pothole_group_id=observation.pothole_group.id).update(
                    {Observation.pothole_group_id: group.id}, synchronize_session=False
                )
            observation.pothole_group = group
    db.commit()
    return {"id": candidate.id, "review_status": candidate.review_status}


@router.get("/dashboard/stats")
def dashboard_stats(db: Session = Depends(get_db)):
    total = db.query(func.count(Observation.id)).scalar() or 0
    high = db.query(func.count(Observation.id)).filter(func.lower(Observation.severity) == "high").scalar() or 0
    pending = db.query(func.count(Observation.id)).filter(Observation.verification_status == "pending").scalar() or 0
    verified = db.query(func.count(Observation.id)).filter(Observation.verification_status == "verified").scalar() or 0
    groups = db.query(func.count(func.distinct(Observation.pothole_group_id))).filter(
        Observation.pothole_group_id.is_not(None), Observation.detection_count > 0
    ).scalar() or 0
    ungrouped = db.query(func.count(Observation.id)).filter(
        Observation.pothole_group_id.is_(None), Observation.detection_count > 0
    ).scalar() or 0
    possible_duplicates = db.query(func.count(DuplicateCandidate.id)).filter_by(review_status="pending").scalar() or 0
    return {
        "total_observations": total,
        "total_unique_potholes": groups + ungrouped,
        "high_severity": high,
        "awaiting_verification": pending,
        "verified_reports": verified,
        "possible_duplicates": possible_duplicates,
    }


@router.get("/map/observations")
def map_observations(db: Session = Depends(get_db)):
    items = db.query(Observation).filter(or_(
        Observation.latitude.is_not(None) & Observation.longitude.is_not(None),
        Observation.source_type == "video",
    )).all()
    markers = []
    for item in items:
        tracks = db.query(VideoTrack).filter_by(observation_id=item.id).all() if item.source_type == "video" else []
        tracked = False
        for track in tracks:
            samples = [
                point for point in json.loads(track.history_json)
                if "latitude" in point and "longitude" in point
            ]
            if not samples:
                continue
            tracked = True
            marker = samples[len(samples) // 2]
            markers.append({
                "id": f"{item.id}:{track.track_id}",
                "observation_id": item.id,
                "track_id": track.track_id,
                "latitude": median(point["latitude"] for point in samples),
                "longitude": median(point["longitude"] for point in samples),
                "severity": track.severity,
                "verification_status": item.verification_status,
                "observed_at": marker["timestamp"],
                "detection_count": 1,
                "gps_accuracy_m": item.gps_accuracy_m,
                "priority": item.priority,
                "model_mode": item.model_mode,
            })
        if not tracked and item.latitude is not None and item.longitude is not None:
            markers.append({
                "id": item.id,
                "observation_id": item.id,
                "latitude": item.latitude,
                "longitude": item.longitude,
                "severity": item.severity,
                "verification_status": item.verification_status,
                "observed_at": item.observed_at,
                "detection_count": item.detection_count,
                "gps_accuracy_m": item.gps_accuracy_m,
                "priority": item.priority,
                "model_mode": item.model_mode,
            })
    return markers


@router.get("/analytics")
def analytics(db: Session = Depends(get_db)):
    severity = dict(db.query(Observation.severity, func.count(Observation.id)).group_by(Observation.severity).all())
    status = dict(db.query(Observation.verification_status, func.count(Observation.id)).group_by(Observation.verification_status).all())
    return {"severity": severity, "verification": status, "trend": [], "measured": False}


@router.get("/reports/export")
def export_csv(db: Session = Depends(get_db)):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Observation ID", "Date", "Timestamp source", "Source", "Latitude", "Longitude",
        "GPS accuracy (m)", "Location source", "Severity", "Confidence", "Verification", "Priority",
    ])
    for item in db.query(Observation).all():
        writer.writerow([
            item.id, item.observed_at.isoformat(), item.timestamp_source, item.source_type,
            item.latitude, item.longitude, item.gps_accuracy_m, item.location_source,
            item.severity, item.confidence, item.verification_status, item.priority,
        ])
    output.seek(0)
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=crackandtrack-observations.csv"},
    )
