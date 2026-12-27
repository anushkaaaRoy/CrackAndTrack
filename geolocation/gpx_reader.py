from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree


@dataclass(frozen=True)
class GPXPoint:
    timestamp: datetime
    latitude: float
    longitude: float


def _utc(timestamp: datetime) -> datetime:
    if timestamp.tzinfo is None:
        return timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def read_gpx_track(path: str | Path) -> list[GPXPoint]:
    points = []
    for element in ElementTree.parse(path).getroot().iter():
        if element.tag.rsplit("}", 1)[-1] != "trkpt":
            continue
        latitude, longitude = element.get("lat"), element.get("lon")
        timestamp_text = next(
            (child.text for child in element if child.tag.rsplit("}", 1)[-1] == "time" and child.text),
            None,
        )
        if latitude is None or longitude is None or timestamp_text is None:
            continue
        timestamp = _utc(datetime.fromisoformat(timestamp_text.strip().replace("Z", "+00:00")))
        latitude_value, longitude_value = float(latitude), float(longitude)
        if not -90 <= latitude_value <= 90 or not -180 <= longitude_value <= 180:
            raise ValueError("GPX track contains out-of-range coordinates.")
        points.append(GPXPoint(timestamp, latitude_value, longitude_value))
    return sorted(points, key=lambda point: point.timestamp)


def coordinate_at(points: list[GPXPoint], timestamp: datetime) -> tuple[float, float] | None:
    if not points:
        return None
    timestamp = _utc(timestamp)
    right = bisect_left(points, timestamp, key=lambda point: point.timestamp)
    if right < len(points) and points[right].timestamp == timestamp:
        return points[right].latitude, points[right].longitude
    if right == 0 or right == len(points):
        return None
    before, after = points[right - 1], points[right]
    duration = (after.timestamp - before.timestamp).total_seconds()
    if duration <= 0:
        return before.latitude, before.longitude
    fraction = (timestamp - before.timestamp).total_seconds() / duration
    return (
        before.latitude + (after.latitude - before.latitude) * fraction,
        before.longitude + (after.longitude - before.longitude) * fraction,
    )
