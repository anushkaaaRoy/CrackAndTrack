# CrackAndTrack

CrackAndTrack is a local-first road-condition monitoring application for uploaded images and videos. It uses optional Ultralytics YOLO inference, GPS metadata or manual coordinates, explainable visual severity, and database-backed review workflows.

## Windows setup

```powershell
cd CrackAndTrack
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

cd backend
Copy-Item ..\.env.example ..\.env
uvicorn app.main:app --reload --port 8000
```

In a second PowerShell window:

```powershell
cd CrackAndTrack\frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## YOLO26s primary model and YOLOv8n baseline

The project uses YOLO26s as its primary detector and retains YOLOv8n as the comparison baseline. The API only reports trained inference when `MODEL_PATH` points to an existing single-class pothole checkpoint (class 0 named `pothole` or `D40`). With no configured checkpoint, submissions are explicitly marked `model_not_configured` and produce no AI detections. Invalid checkpoints or inference errors are surfaced as `inference_failed`; the app never substitutes demo predictions.

```powershell
$env:MODEL_NAME="YOLO26s"
$env:MODEL_PATH="C:\path\to\yolo26s-best.pt"
$env:CONFIDENCE_THRESHOLD="0.25"
$env:IOU_THRESHOLD="0.70"
```

To run the YOLOv8n baseline instead, set `MODEL_NAME=yolov8n` and either set `MODEL_PATH` to its trained checkpoint or configure `YOLOV8N_MODEL_PATH`. Restart the backend after changing model settings. The model loads once at startup and is reused for image inference and serialized video tracking.

## Processing and review flow

```mermaid
flowchart LR
    Web[React dashboard] -->|image / video + optional GPS| API[FastAPI]
    API --> DB[(SQLite observations and job state)]
    API -->|image| YOLO[Configured YOLO26s or YOLOv8n checkpoint]
    API -->|queued video job| Worker[FastAPI background task]
    Worker --> Tracker[YOLO + ByteTrack]
    Worker --> GPS[Optional timestamped GPX interpolation]
    YOLO --> DB
    Tracker --> DB
    GPS --> DB
    DB --> Review[Map, records, duplicate review]
    Review -->|human verification / merge| DB
    Colab[Google Colab GPU training] -->|best.pt + evaluation JSON| Drive[Shared / personal Google Drive]
    Drive -->|MODEL_PATH| API
```

Video jobs, frame progress, per-track history, timestamps, and errors are persisted to SQLite. Processing uses FastAPI's in-process background task mechanism, not a separate durable distributed queue; a backend restart marks interrupted jobs failed rather than silently leaving them queued. For production multi-worker deployments, move that worker to a durable queue before relying on automatic retries.

Images can use timezone-aware EXIF capture time and EXIF GPS when present; browser GPS accuracy is saved when supplied. Video can include an optional `.gpx` track with timestamps. Enter the recording start time to interpolate track coordinates to video frames. Duplicate candidates require both spatial proximity and timestamps within the configured time window; reported GPS accuracy expands the candidate radius. They remain pending until a human confirms or rejects them. Map filters include severity and review state; video tracks with GPS produce individual markers.

Visual severity is an explainable estimate based on the detected box's fraction of the image, not a physical measurement of pothole depth or dimensions. The API reports the model/version, confidence, IoU threshold, and inference time with each observation.

## RDD2022 dataset and collaboration

Keep downloaded data, generated YOLO labels, prepared splits, training runs, and model weights outside this Git repository. Configure each teammate's local dataset location using environment variables; do not rely on another contributor's drive letter or add data to Git. See [datasets/README.md](./datasets/README.md) for shared Google Drive access, attribution/licensing, exact preparation commands, and the Colab GPU training workflow.

The verified RDD2022 India prepared split remains unchanged: 7,706 annotated images, 3,187 D40 instances, 5,394 train images, 1,541 validation images, and 771 held-out test images. The 1,959 official unannotated test images are separate and must not be used to report metrics. The preparation script refuses to overwrite an existing output directory. Use the prepared split directly; do not regenerate it to run a model experiment.

For matched YOLO26s and YOLOv8n training, evaluation, and result comparison, see [datasets/README.md](./datasets/README.md) and the [Colab training notebook](./notebooks/CrackAndTrack_RDD2022_Colab_Training.ipynb). Evaluation writes held-out-test metrics, small-box diagnostics, model size, latency, FPS, and available GPU memory to JSON. No benchmark numbers are claimed until the two checkpoints have actually been trained and evaluated under recorded hardware/software conditions.

### Runtime and dependency licensing

The local Ultralytics installation used to verify YOLO26 support reports the package under AGPL-3.0. Review Ultralytics, model-weight, and dataset terms for the intended deployment before distributing or commercializing the application. This project documentation does not declare a repository-wide software licence.

## API

- `GET /api/health`
- `POST /api/observations/image`
- `POST /api/observations/video`
- `GET /api/observations`
- `GET /api/observations/{id}`
- `GET /api/observations/{id}/tracks`
- `GET /api/jobs/{job_id}`
- `GET /api/duplicates/candidates`
- `POST /api/duplicates/{candidate_id}/confirm` or `/reject`
- `PATCH /api/observations/{id}`
- `POST /api/observations/{id}/verify`
- `POST /api/observations/{id}/reject`
- `GET /api/dashboard/stats`
- `GET /api/map/observations`
- `GET /api/analytics`
- `GET /api/reports/export`

## Testing

```powershell
pytest backend\tests
cd frontend
npm test
npm run build
```

## Safety and privacy

Upload evidence only after a journey or when stationary. The application does not publish raw videos. EXIF GPS is read when present; if unavailable, location remains unavailable. Visual severity is an estimate and must not be interpreted as measured pothole depth or dimensions.
