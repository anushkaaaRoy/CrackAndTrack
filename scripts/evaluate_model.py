import argparse
import hashlib
import json
import platform
import random
import time
from pathlib import Path

import numpy as np


def _uses_cuda(torch, device) -> bool:
    return torch.cuda.is_available() and (str(device).isdigit() or str(device).startswith("cuda"))

def _cuda_index(device) -> int:
    value = str(device)
    if value.isdigit():
        return int(value)
    if value.startswith("cuda:"):
        return int(value.split(":", 1)[1])
    return 0

def _sync_cuda(torch, device):
    if _uses_cuda(torch, device):
        torch.cuda.synchronize(_cuda_index(device))


def _box_iou(first: list[float], second: list[float]) -> float:
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _small_object_counts(
    predictions: list[list[float]],
    targets: list[tuple[list[float], bool]],
    iou_threshold: float = 0.5,
) -> tuple[int, int, int, int, int]:
    small_gt = sum(1 for _, is_small in targets if is_small)
    unmatched_targets = set(range(len(targets)))
    true_positives = false_positives = ignored_large_matches = 0

    for prediction in predictions:
        best_index = max(
            unmatched_targets,
            key=lambda index: _box_iou(prediction, targets[index][0]),
            default=None,
        )
        if best_index is None:
            false_positives += 1
            continue

        if _box_iou(prediction, targets[best_index][0]) < iou_threshold:
            false_positives += 1
            continue

        unmatched_targets.remove(best_index)
        if targets[best_index][1]:
            true_positives += 1
        else:
            ignored_large_matches += 1

    false_negatives = small_gt - true_positives
    return small_gt, true_positives, false_positives, false_negatives, ignored_large_matches


def _default_model_name(weights: Path) -> str:
    run_name = weights.parent.parent.name if weights.parent.name.casefold() == "weights" else weights.stem
    normalized = run_name.casefold()
    if "yolo26s" in normalized:
        return "YOLO26s"
    if "yolov8n" in normalized:
        return "YOLOv8n"
    return run_name


def _fingerprint_split(image_paths: list[Path], labels_dir: Path) -> str:
    digest = hashlib.sha256()
    for image_path in image_paths:
        digest.update(image_path.name.encode("utf-8"))
        digest.update(hashlib.sha256(image_path.read_bytes()).digest())
        label_path = labels_dir / f"{image_path.stem}.txt"
        label_bytes = label_path.read_bytes() if label_path.is_file() else b""
        digest.update(hashlib.sha256(label_bytes).digest())
    return digest.hexdigest()


def _small_object_metrics(model, dataset, split: str, device, conf: float, iou: float,
                          small_area_ratio: float) -> dict:
    split_path = dataset[split]
    if isinstance(split_path, list):
        images = [Path(p) for folder in split_path for p in Path(folder).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    else:
        images = [p for p in Path(split_path).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    labels_dir = Path(dataset["path"]) / "labels" / split
    small_gt = true_positives = false_positives = false_negatives = ignored_large_matches = 0

    for image_path in images:
        label_path = labels_dir / f"{image_path.stem}.txt"
        targets = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) != 5 or int(fields[0]) != 0:
                    continue
                cx, cy, width, height = map(float, fields[1:])
                targets.append((
                    [
                        (cx - width / 2), (cy - height / 2),
                        (cx + width / 2), (cy + height / 2),
                    ],
                    width * height <= small_area_ratio,
                ))
        result = model.predict(str(image_path), conf=conf, iou=iou, device=device, verbose=False)[0]
        height, width = result.orig_shape
        predictions = []
        if result.boxes is not None and result.boxes.xyxy is not None:
            for box in result.boxes.xyxy.cpu().tolist():
                predictions.append([box[0] / width, box[1] / height, box[2] / width, box[3] / height])

        counts = _small_object_counts(predictions, targets)
        small_gt += counts[0]
        true_positives += counts[1]
        false_positives += counts[2]
        false_negatives += counts[3]
        ignored_large_matches += counts[4]

    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0.0
    return {
        "definition": f"Ground-truth D40 box area <= {small_area_ratio * 100:.2f}% of image; IoU>=0.50 matching at conf={conf}.",
        "ground_truth_small_boxes": small_gt,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "predictions_matched_to_large_potholes_ignored": ignored_large_matches,
        "precision": precision,
        "recall": recall,
        "f1_score": (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate on the annotated held-out test split (never official unlabelled test)")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--latency-images", type=int, default=100)
    parser.add_argument("--small-area-ratio", type=float, default=0.01)
    parser.add_argument("--device", default="")
    parser.add_argument("--model-name", help="Explicit report label, e.g. YOLO26s or YOLOv8n")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    if args.latency_images < 1:
        raise SystemExit("--latency-images must be at least 1.")
    if not 0 <= args.conf <= 1 or not 0 < args.iou <= 1 or not 0 < args.small_area_ratio <= 1:
        raise SystemExit("Confidence, IoU, and small-area thresholds must be in their valid ranges.")

    weights = Path(args.weights)
    data_path = Path(args.data)
    model_name = args.model_name.strip() if args.model_name else _default_model_name(weights)
    if not model_name:
        raise SystemExit("Model name must not be empty.")
    if not weights.is_file():
        raise SystemExit(f"Checkpoint not found: {weights}")
    if not data_path.is_file():
        raise SystemExit(f"Dataset configuration not found: {data_path}")

    try:
        import torch
        import ultralytics
        from ultralytics import YOLO
        from ultralytics.data.utils import check_det_dataset
    except ImportError as exc:
        raise SystemExit(f"Evaluation requires compatible torch and ultralytics: {exc}")

    dataset = check_det_dataset(str(data_path), autodownload=False, split=args.split)
    if len(dataset["names"]) != 1 or str(dataset["names"].get(0, dataset["names"].get("0"))).casefold() != "pothole":
        raise SystemExit("Expected the single-class D40 pothole dataset configuration.")
    model = YOLO(str(weights))
    names = model.names
    class_zero = names.get(0, names.get("0")) if isinstance(names, dict) else names[0]
    if len(names) != 1 or str(class_zero).strip().casefold() not in {"pothole", "d40"}:
        raise SystemExit("Expected a single-class pothole checkpoint (class 0 named pothole or D40).")
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    if (str(device).isdigit() or str(device).startswith("cuda")) and not torch.cuda.is_available():
        raise SystemExit("CUDA device 0 was requested but is unavailable.")

    using_cuda = _uses_cuda(torch, device)
    if using_cuda:
        torch.cuda.reset_peak_memory_stats(_cuda_index(device))
    metrics = model.val(data=str(data_path), split=args.split, conf=0.001, iou=args.iou, plots=True, device=device)

    split_path = dataset[args.split]
    if isinstance(split_path, list):
        image_paths = sorted(p for folder in split_path for p in Path(folder).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    else:
        image_paths = sorted(p for p in Path(split_path).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not image_paths:
        raise SystemExit(f"No images found in the resolved '{args.split}' split.")
    labels_dir = Path(dataset["path"]) / "labels" / args.split
    split_fingerprint = _fingerprint_split(image_paths, labels_dir)
    selected = random.Random(42).sample(image_paths, min(args.latency_images, len(image_paths)))
    for path in selected[:min(5, len(selected))]:
        model.predict(str(path), conf=args.conf, iou=args.iou, device=device, verbose=False)
    _sync_cuda(torch, device)
    started = time.perf_counter()
    for path in selected:
        model.predict(str(path), conf=args.conf, iou=args.iou, device=device, verbose=False)
    _sync_cuda(torch, device)
    latency_ms = (time.perf_counter() - started) * 1000 / len(selected)

    report = {
        "weights": str(weights.resolve()),
        "model_name": model_name,
        "ultralytics_version": ultralytics.__version__,
        "torch_version": torch.__version__,
        "device_used": device,
        "device_name": torch.cuda.get_device_name(_cuda_index(device)) if using_cuda else platform.processor() or platform.machine(),
        "dataset_yaml": str(data_path.resolve()),
        "data_config_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "evaluated_split_sha256": split_fingerprint,
        "evaluated_split": args.split,
        "split_image_count": len(image_paths),
        "confidence_threshold": args.conf,
        "map_validation_confidence_threshold": 0.001,
        "iou_threshold": args.iou,
        "overall_operating_point": "Ultralytics validation P/R/F1 at its best-F1 confidence; mAP uses validation confidence 0.001.",
        "precision": float(np.asarray(metrics.box.p).mean()),
        "recall": float(np.asarray(metrics.box.r).mean()),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "f1_score": float(np.asarray(metrics.box.f1).mean()),
        "predict_call_latency_ms_per_image": latency_ms,
        "ultralytics_stage_speed_ms_per_image": {
            name: float(value) for name, value in metrics.speed.items()
        },
        "fps": 1000 / latency_ms if latency_ms else 0.0,
        "model_size_bytes": weights.stat().st_size,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_reserved() if using_cuda else None,
        "small_pothole_results": _small_object_metrics(
            model, dataset, args.split, device, args.conf, args.iou, args.small_area_ratio
        ),
        "official_unannotated_test_used": False,
    }
    run_name = weights.parent.parent.name if weights.parent.name == "weights" else weights.stem
    output = Path(args.output) if args.output else Path("experiments/results") / f"{run_name}_{args.split}_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report_path": str(output), **report}, indent=2))


if __name__ == "__main__":
    main()
