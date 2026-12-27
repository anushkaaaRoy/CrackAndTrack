import argparse
import csv
import json
from pathlib import Path


COMPARISON_FIELDS = (
    "model_name",
    "map50",
    "map50_95",
    "overall_operating_point",
    "precision",
    "recall",
    "f1_score",
    "small_pothole_results",
    "predict_call_latency_ms_per_image",
    "ultralytics_stage_speed_ms_per_image",
    "fps",
    "model_size_bytes",
    "peak_gpu_memory_bytes",
    "device_name",
)


def validate_reports(reports: list[dict]) -> dict:
    required_fields = (
        "model_name",
        "evaluated_split",
        "data_config_sha256",
        "evaluated_split_sha256",
        "split_image_count",
        "confidence_threshold",
        "iou_threshold",
    )
    for index, report in enumerate(reports, start=1):
        missing = [field for field in required_fields if field not in report]
        if missing:
            raise ValueError(f"Report {index} lacks comparability metadata: {', '.join(missing)}")
        if not isinstance(report["model_name"], str) or not report["model_name"].strip():
            raise ValueError(f"Report {index} has an empty model_name.")
    model_names = [report["model_name"].strip().casefold() for report in reports]
    if len(set(model_names)) != len(model_names):
        raise ValueError("Model names must be distinct to make comparison rows identifiable.")
    reference = reports[0]
    if reference["evaluated_split"] != "test":
        raise ValueError("Model comparisons require the annotated held-out test split.")
    for report in reports[1:]:
        for field in (
            "evaluated_split",
            "data_config_sha256",
            "evaluated_split_sha256",
            "confidence_threshold",
            "iou_threshold",
            "split_image_count",
        ):
            if report[field] != reference[field]:
                raise ValueError(f"Reports are not matched: {field} differs.")
    return reference


def main():
    parser = argparse.ArgumentParser(description="Compare held-out evaluation JSON reports from matched experiments")
    parser.add_argument("reports", nargs="+", help="Evaluation report JSON files")
    parser.add_argument(
        "--model-names",
        nargs="+",
        help="Optional explicit labels in report order, e.g. --model-names YOLO26s YOLOv8n",
    )
    parser.add_argument("--output", default="experiments/results/model_comparison.csv")
    args = parser.parse_args()
    if len(args.reports) < 2:
        raise SystemExit("Provide at least two evaluation reports.")
    if args.model_names and len(args.model_names) != len(args.reports):
        raise SystemExit("--model-names must provide exactly one name for each report.")
    if args.model_names:
        if any(not name.strip() for name in args.model_names):
            raise SystemExit("Model names must not be empty.")

    reports = []
    for report_path in args.reports:
        path = Path(report_path)
        if not path.is_file():
            raise SystemExit(f"Evaluation report not found: {path}")
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    if args.model_names:
        for report, name in zip(reports, args.model_names):
            report["model_name"] = name.strip()

    try:
        reference = validate_reports(reports)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    rows = [{field: report.get(field) for field in COMPARISON_FIELDS} for report in reports]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "output": str(output),
        "models": [report.get("model_name") for report in reports],
        "matched_split": reference["evaluated_split"],
        "dataset_config_sha256": reference["data_config_sha256"],
        "same_device_name": len({report.get("device_name") for report in reports}) == 1,
    }, indent=2))


if __name__ == "__main__":
    main()
