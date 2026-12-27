import uuid
from datetime import datetime, timezone
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow():
    return datetime.now(timezone.utc)


def new_id():
    return str(uuid.uuid4())


class Observation(Base):
    __tablename__ = "observations"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    source_type: Mapped[str] = mapped_column(String, default="image")
    evidence_path: Mapped[str] = mapped_column(String)
    annotated_path: Mapped[str | None] = mapped_column(String, nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    gps_accuracy_m: Mapped[float | None] = mapped_column(Float, nullable=True)
    location_source: Mapped[str] = mapped_column(String, default="unknown")
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    timestamp_source: Mapped[str] = mapped_column(String, default="upload_time")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    detection_count: Mapped[int] = mapped_column(Integer, default=0)
    confidence: Mapped[float] = mapped_column(Float, default=0)
    severity: Mapped[str] = mapped_column(String, default="Unknown")
    area_ratio: Mapped[float] = mapped_column(Float, default=0)
    verification_status: Mapped[str] = mapped_column(String, default="pending")
    priority: Mapped[str] = mapped_column(String, default="Medium")
    priority_reasons: Mapped[str] = mapped_column(Text, default="")
    review_notes: Mapped[str] = mapped_column(Text, default="")
    processing_status: Mapped[str] = mapped_column(String, default="completed")
    processing_progress: Mapped[int] = mapped_column(Integer, default=0)
    processing_error: Mapped[str] = mapped_column(Text, default="")
    model_mode: Mapped[str] = mapped_column(String, default="demo")
    track_count: Mapped[int] = mapped_column(Integer, default=0)
    inference_time_ms: Mapped[float] = mapped_column(Float, default=0)
    model_name: Mapped[str] = mapped_column(String, default="")
    model_version: Mapped[str] = mapped_column(String, default="")
    iou_threshold: Mapped[float] = mapped_column(Float, default=0.7)
    pothole_group_id: Mapped[str | None] = mapped_column(String, ForeignKey("pothole_groups.id"), nullable=True, index=True)
    detections: Mapped[list["DetectionResult"]] = relationship(
        "DetectionResult", back_populates="observation", cascade="all, delete-orphan"
    )
    tracks: Mapped[list["VideoTrack"]] = relationship(
        "VideoTrack", back_populates="observation", cascade="all, delete-orphan"
    )
    processing_job: Mapped["ProcessingJob | None"] = relationship(
        "ProcessingJob", back_populates="observation", uselist=False, cascade="all, delete-orphan"
    )
    pothole_group: Mapped["PotholeGroup | None"] = relationship("PotholeGroup", back_populates="observations")


class DetectionResult(Base):
    __tablename__ = "detection_results"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    observation_id: Mapped[str] = mapped_column(String, ForeignKey("observations.id"), index=True)
    bbox_x1: Mapped[float] = mapped_column(Float)
    bbox_y1: Mapped[float] = mapped_column(Float)
    bbox_x2: Mapped[float] = mapped_column(Float)
    bbox_y2: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    severity: Mapped[str] = mapped_column(String)
    area_ratio: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    observation: Mapped[Observation] = relationship("Observation", back_populates="detections")


class PotholeGroup(Base):
    __tablename__ = "pothole_groups"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    observations: Mapped[list[Observation]] = relationship("Observation", back_populates="pothole_group")


class DuplicateCandidate(Base):
    __tablename__ = "duplicate_candidates"
    __table_args__ = (UniqueConstraint("first_observation_id", "second_observation_id", name="uq_duplicate_observations"),)

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    first_observation_id: Mapped[str] = mapped_column(String, ForeignKey("observations.id"), index=True)
    second_observation_id: Mapped[str] = mapped_column(String, ForeignKey("observations.id"), index=True)
    distance_m: Mapped[float] = mapped_column(Float)
    time_delta_hours: Mapped[float] = mapped_column(Float)
    review_status: Mapped[str] = mapped_column(String, default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    observation_id: Mapped[str] = mapped_column(String, ForeignKey("observations.id"), unique=True, index=True)
    status: Mapped[str] = mapped_column(String, default="queued")
    progress: Mapped[int] = mapped_column(Integer, default=0)
    current_frame: Mapped[int] = mapped_column(Integer, default=0)
    total_frames: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)
    observation: Mapped[Observation] = relationship("Observation", back_populates="processing_job")


class VideoTrack(Base):
    __tablename__ = "video_tracks"
    __table_args__ = (UniqueConstraint("observation_id", "track_id", name="uq_video_track_per_observation"),)

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    observation_id: Mapped[str] = mapped_column(String, ForeignKey("observations.id"), index=True)
    track_id: Mapped[int] = mapped_column(Integer)
    first_frame: Mapped[int] = mapped_column(Integer)
    last_frame: Mapped[int] = mapped_column(Integer)
    mean_confidence: Mapped[float] = mapped_column(Float, default=0)
    max_area_ratio: Mapped[float] = mapped_column(Float, default=0)
    severity: Mapped[str] = mapped_column(String, default="Unknown")
    history_json: Mapped[str] = mapped_column(Text, default="[]")
    observation: Mapped[Observation] = relationship("Observation", back_populates="tracks")
