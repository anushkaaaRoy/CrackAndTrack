from datetime import datetime, timedelta, timezone

from geolocation.duplicate_matching import haversine_meters, possible_duplicate


def test_haversine_same_location():
    assert haversine_meters(28.6139, 77.2090, 28.6139, 77.2090) == 0


def test_duplicate_requires_coordinates():
    first = {"latitude": None, "longitude": None}
    second = {"latitude": 28.6, "longitude": 77.2}
    assert possible_duplicate(first, second) is False


def test_duplicate_requires_close_location_and_time():
    now = datetime.now(timezone.utc)
    first = {"latitude": 12.9716, "longitude": 77.5946, "observed_at": now}
    nearby = {
        "latitude": 12.9717,
        "longitude": 77.5947,
        "observed_at": now - timedelta(hours=24),
    }
    stale = {**nearby, "observed_at": now - timedelta(days=8)}
    assert possible_duplicate(first, nearby) is True
    assert possible_duplicate(first, stale) is False


def test_gps_accuracy_expands_candidate_radius_and_missing_time_is_rejected():
    now = datetime.now(timezone.utc)
    first = {
        "latitude": 12.9716,
        "longitude": 77.5946,
        "gps_accuracy_m": 30,
        "observed_at": now,
    }
    nearby = {
        "latitude": 12.9725,
        "longitude": 77.5946,
        "gps_accuracy_m": 30,
        "observed_at": now,
    }
    no_time = {**nearby, "observed_at": None}
    assert possible_duplicate(first, nearby) is True
    assert possible_duplicate(first, no_time) is False
