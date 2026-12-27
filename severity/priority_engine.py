def recommend_priority(severity: str, confidence: float, supporting_observations: int, verification_status: str) -> tuple[str, str]:
    reasons = []
    if severity == "High":
        reasons.append("High estimated visual severity")
    if confidence >= 0.7:
        reasons.append("high detection confidence")
    if supporting_observations >= 3:
        reasons.append("multiple supporting observations")
    if verification_status == "verified":
        reasons.append("human verified")

    if severity == "High" and (confidence >= 0.7 or supporting_observations >= 2):
        priority = "High"
    elif severity == "Medium" or confidence >= 0.5 or supporting_observations >= 2:
        priority = "Medium"
    else:
        priority = "Low"
    return priority, "; ".join(reasons) if reasons else "Insufficient evidence for a higher priority"
