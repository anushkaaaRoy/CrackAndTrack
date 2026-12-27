def estimate_visual_severity(area_ratio: float, low_max: float = 0.5, medium_max: float = 1.5) -> str:
    if area_ratio >= medium_max:
        return "High"
    if area_ratio >= low_max:
        return "Medium"
    return "Low"


def severity_explanation(area_ratio: float, confidence: float, severity: str) -> str:
    return (
        f"Estimated visual severity is {severity}. "
        f"The bounding-box area ratio is {area_ratio:.2f}% of the image area "
        f"and detection confidence is {confidence:.2f}. This is a visual estimate, not a physical depth or size measurement."
    )
