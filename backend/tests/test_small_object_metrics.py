from pathlib import Path

from scripts.evaluate_model import _default_model_name, _small_object_counts


def test_evaluation_model_name_comes_from_experiment_run_directory():
    weights = Path("experiments/results/rdd2022_yolo26s/weights/best.pt")

    assert _default_model_name(weights) == "YOLO26s"


def test_large_pothole_matches_are_ignored_not_counted_as_small_object_false_positives():
    large_box = [0.0, 0.0, 0.8, 0.8]
    small_box = [0.8, 0.8, 0.9, 0.9]
    unmatched_prediction = [0.9, 0.0, 1.0, 0.1]

    counts = _small_object_counts(
        [large_box, small_box, unmatched_prediction],
        [(large_box, False), (small_box, True)],
    )

    assert counts == (1, 1, 1, 0, 1)
