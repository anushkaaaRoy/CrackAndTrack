import time
from pathlib import Path
from threading import Lock

from PIL import Image

from app.core.config import settings


def estimate_severity(area_ratio: float, low_max: float = 0.5, medium_max: float = 1.5) -> str:
    if area_ratio >= medium_max:
        return "High"
    if area_ratio >= low_max:
        return "Medium"
    return "Low"


class PotholeDetector:
    _instance = None
    _instance_lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance.model = None
                    cls._instance.status = "model_not_configured"
                    cls._instance.error = ""
                    cls._instance.model_name = settings.model_name
                    cls._instance.model_version = ""
                    cls._instance.model_lock = Lock()
        return cls._instance

    def configured_path(self) -> str:
        if settings.model_path.strip():
            return settings.model_path.strip()
        if settings.model_name.casefold() in {"yolov8n", "yolov8"}:
            return settings.yolov8n_model_path.strip()
        return ""

    def load(self) -> dict:
        model_path = self.configured_path()
        self.model_name = settings.model_name
        if not model_path:
            self.model = None
            self.status = "model_not_configured"
            self.error = "Configure MODEL_PATH with a trained single-class pothole checkpoint."
            return self.status_details()
        if not Path(model_path).is_file():
            self.model = None
            self.status = "inference_failed"
            self.error = "The configured checkpoint file does not exist."
            return self.status_details()
        try:
            import ultralytics
            from ultralytics import YOLO

            model = YOLO(model_path)
            names = model.names
            class_zero = names.get(0, names.get("0")) if isinstance(names, dict) else names[0]
            if len(names) != 1 or str(class_zero).strip().casefold() not in {"pothole", "d40"}:
                raise ValueError("Expected a single class checkpoint with class 0 named pothole or D40.")
            self.model = model
            self.model_version = getattr(ultralytics, "__version__", "unknown")
            self.status = "model_ready"
            self.error = ""
        except Exception as exc:
            self.model = None
            self.status = "inference_failed"
            self.error = f"{type(exc).__name__}: {exc}"
        return self.status_details()

    def status_details(self) -> dict:
        return {
            "status": self.status,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "error": self.error,
            "model_path_configured": bool(self.configured_path()),
        }


detector = PotholeDetector()


def process_image(path: str, confidence_threshold: float | None = None,
                  iou_threshold: float | None = None) -> dict:
    source = Path(path)
    confidence_threshold = settings.confidence_threshold if confidence_threshold is None else confidence_threshold
    iou_threshold = settings.iou_threshold if iou_threshold is None else iou_threshold
    if detector.status == "model_not_configured":
        detector.load()
    model_status = detector.status_details()

    if detector.status != "model_ready" or detector.model is None:
        return {
            "detection_count": 0,
            "confidence": 0.0,
            "severity": "Unknown",
            "area_ratio": 0.0,
            "annotated_path": None,
            "detections": [],
            "priority": "Low",
            "priority_reasons": model_status["error"],
            "model_mode": "demo" if detector.status == "model_not_configured" else "failed",
            "model_status": detector.status,
            "model_name": detector.model_name,
            "model_version": detector.model_version,
            "inference_time_ms": 0.0,
            "iou_threshold": iou_threshold,
        }

    started = time.perf_counter()
    try:
        image = Image.open(source).convert("RGB")
        width, height = image.size
        with detector.model_lock:
            result = detector.model.predict(
                source=str(source),
                conf=confidence_threshold,
                iou=iou_threshold,
                verbose=False,
            )[0]
        boxes = result.boxes
        detections = []
        confidences = []
        if boxes is not None and boxes.xyxy is not None:
            xyxy = boxes.xyxy.cpu().tolist()
            box_confidences = boxes.conf.cpu().tolist() if boxes.conf is not None else [0.0] * len(xyxy)
            for index, (bbox, confidence) in enumerate(zip(xyxy, box_confidences)):
                x1, y1, x2, y2 = (float(value) for value in bbox)
                area_ratio = max(0.0, x2 - x1) * max(0.0, y2 - y1) / (width * height) * 100
                confidence = float(confidence)
                confidences.append(confidence)
                detections.append({
                    "detection_id": index + 1,
                    "bbox": [x1, y1, x2, y2],
                    "confidence": confidence,
                    "severity": estimate_severity(area_ratio),
                    "area_ratio": area_ratio,
                })

        processed = Path("storage/processed") / f"{source.stem}-annotated.jpg"
        processed.parent.mkdir(parents=True, exist_ok=True)
        result.save(filename=str(processed))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        maximum_confidence = max(confidences, default=0.0)
        maximum_area = max((item["area_ratio"] for item in detections), default=0.0)
        severity = estimate_severity(maximum_area) if detections else "Unknown"
        priority = "High" if severity == "High" and maximum_confidence >= 0.5 else ("Medium" if detections else "Low")
        priority_reasons = (
            f"Estimated visual severity: {severity}; max detection confidence: {maximum_confidence:.2f}; "
            f"largest bounding-box area ratio: {maximum_area:.2f}%."
            if detections else "No potholes detected in this image."
        )
        return {
            "detection_count": len(detections),
            "confidence": maximum_confidence,
            "severity": severity,
            "area_ratio": maximum_area,
            "annotated_path": str(processed).replace("\\", "/"),
            "detections": detections,
            "priority": priority,
            "priority_reasons": priority_reasons,
            "model_mode": "trained",
            "model_status": "model_ready",
            "model_name": detector.model_name,
            "model_version": detector.model_version,
            "inference_time_ms": elapsed_ms,
            "iou_threshold": iou_threshold,
        }
    except Exception as exc:
        detector.status = "inference_failed"
        detector.error = f"{type(exc).__name__}: {exc}"
        return {
            "detection_count": 0,
            "confidence": 0.0,
            "severity": "Unknown",
            "area_ratio": 0.0,
            "annotated_path": None,
            "detections": [],
            "priority": "Low",
            "priority_reasons": detector.error,
            "model_mode": "failed",
            "model_status": "inference_failed",
            "model_name": detector.model_name,
            "model_version": detector.model_version,
            "inference_time_ms": (time.perf_counter() - started) * 1000.0,
            "iou_threshold": iou_threshold,
        }

