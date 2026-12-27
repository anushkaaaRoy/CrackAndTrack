from datetime import datetime, timedelta, timezone
from math import asin, cos, radians, sin, sqrt


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371000
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * radius * asin(sqrt(a))


def _as_utc(value) -> datetime | None:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def duplicate_measurements(first: dict, second: dict, distance_meters: float = 75,
                           time_window_hours: int = 168) -> tuple[float, float] | None:
    coordinates = (first.get("latitude"), first.get("longitude"), second.get("latitude"), second.get("longitude"))
    if any(value is None for value in coordinates):
        return None
    first_time = _as_utc(first.get("observed_at"))
    second_time = _as_utc(second.get("observed_at"))
    if first_time is None or second_time is None:
        return None
    distance = haversine_meters(*coordinates)
    time_delta_hours = abs((first_time - second_time).total_seconds()) / 3600
    first_accuracy = max(0.0, float(first.get("gps_accuracy_m") or 0.0))
    second_accuracy = max(0.0, float(second.get("gps_accuracy_m") or 0.0))
    effective_radius = distance_meters + first_accuracy + second_accuracy
    if distance > effective_radius or time_delta_hours > time_window_hours:
        return None
    return distance, time_delta_hours


def possible_duplicate(first: dict, second: dict, distance_meters: float = 75,
                       time_window_hours: int = 168) -> bool:
    return duplicate_measurements(first, second, distance_meters, time_window_hours) is not None
