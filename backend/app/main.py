from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.database import engine, Base, SessionLocal
from app.models import ProcessingJob
from app.api import observations
from app.services.inference import detector
from sqlalchemy import text
from app.database import engine

Base.metadata.create_all(bind=engine)


def migrate_observation_ai_columns():
    if not settings.database_url.startswith("sqlite"):
        return
    with engine.begin() as connection:
        existing = {row[1] for row in connection.execute(text("PRAGMA table_info(observations)"))}
        migrations = {
            "inference_time_ms": "FLOAT NOT NULL DEFAULT 0",
            "model_name": "VARCHAR NOT NULL DEFAULT ''",
            "model_version": "VARCHAR NOT NULL DEFAULT ''",
            "iou_threshold": "FLOAT NOT NULL DEFAULT 0.7",
            "gps_accuracy_m": "FLOAT",
            "location_source": "VARCHAR NOT NULL DEFAULT 'unknown'",
            "timestamp_source": "VARCHAR NOT NULL DEFAULT 'upload_time'",
            "processing_progress": "INTEGER NOT NULL DEFAULT 0",
            "processing_error": "TEXT NOT NULL DEFAULT ''",
            "pothole_group_id": "VARCHAR REFERENCES pothole_groups(id)",
        }
        for name, definition in migrations.items():
            if name not in existing:
                connection.execute(text(f"ALTER TABLE observations ADD COLUMN {name} {definition}"))


migrate_observation_ai_columns()

def recover_interrupted_video_jobs():
    with SessionLocal() as db:
        jobs = db.query(ProcessingJob).filter(ProcessingJob.status.in_(("queued", "processing"))).all()
        for job in jobs:
            job.status = "failed"
            job.error = "Backend restarted before this in-process video job completed."
            job.progress = 100
            job.observation.processing_status = "failed"
            job.observation.processing_progress = 100
            job.observation.processing_error = job.error
        db.commit()


recover_interrupted_video_jobs()

storage = Path("storage")
(storage / "uploads").mkdir(parents=True, exist_ok=True)
(storage / "processed").mkdir(parents=True, exist_ok=True)

app = FastAPI(title=settings.app_name, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in settings.cors_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/storage", StaticFiles(directory=str(storage)), name="storage")
app.include_router(observations.router, prefix="/api")
detector.load()


@app.get("/api/health")
def health():
    return {"status": "ok", "app": settings.app_name, "database": "connected"}
