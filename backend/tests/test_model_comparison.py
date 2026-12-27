import pytest

from scripts.compare_models import validate_reports


def test_comparison_requires_same_annotated_test_fingerprint_and_thresholds():
    base = {
        "model_name": "yolo26s",
        "evaluated_split": "test",
        "data_config_sha256": "config",
        "evaluated_split_sha256": "images-and-labels",
        "split_image_count": 771,
        "confidence_threshold": 0.25,
        "iou_threshold": 0.7,
    }
    assert validate_reports([base, {**base, "model_name": "yolov8n"}]) is base
    with pytest.raises(ValueError, match="evaluated_split_sha256"):
        validate_reports([
            base,
            {**base, "model_name": "yolov8n", "evaluated_split_sha256": "different"},
        ])


def test_comparison_rejects_validation_split():
    with pytest.raises(ValueError, match="held-out test"):
        validate_reports([{
            "model_name": "yolo26s",
            "evaluated_split": "val",
            "data_config_sha256": "config",
            "evaluated_split_sha256": "images-and-labels",
            "split_image_count": 1541,
            "confidence_threshold": 0.25,
            "iou_threshold": 0.7,
        }])


def test_comparison_rejects_ambiguous_model_names():
    base = {
        "model_name": "best",
        "evaluated_split": "test",
        "data_config_sha256": "config",
        "evaluated_split_sha256": "images-and-labels",
        "split_image_count": 771,
        "confidence_threshold": 0.25,
        "iou_threshold": 0.7,
    }
    with pytest.raises(ValueError, match="Model names must be distinct"):
        validate_reports([base, dict(base)])
