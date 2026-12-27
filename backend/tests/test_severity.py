from severity.severity_estimator import estimate_visual_severity


def test_severity_boundaries():
    assert estimate_visual_severity(0.49) == "Low"
    assert estimate_visual_severity(0.5) == "Medium"
    assert estimate_visual_severity(1.5) == "High"
