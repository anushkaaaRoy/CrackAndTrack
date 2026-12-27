from datetime import datetime
from pydantic import BaseModel, Field


class ObservationOut(BaseModel):
    id: str
    source_type: str
    evidence_path: str
    annotated_path: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    gps_accuracy_m: float | None = None
    location_source: str = "unknown"
    observed_at: datetime
    timestamp_source: str = "upload_time"
    created_at: datetime
    detection_count: int
    confidence: float
    severity: str
    area_ratio: float
    verification_status: str
    priority: str
    priority_reasons: str
    review_notes: str
    processing_status: str
    processing_progress: int = 0
    processing_error: str = ""
    model_mode: str
    track_count: int
    inference_time_ms: float = 0
    model_name: str = ""
    model_version: str = ""
    iou_threshold: float = 0.7

    model_config = {"from_attributes": True}


class ObservationUpdate(BaseModel):
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    gps_accuracy_m: float | None = Field(default=None, ge=0)
    location_source: str | None = None
    severity: str | None = None
    review_notes: str | None = None
