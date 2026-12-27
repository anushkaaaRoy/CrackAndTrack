from datetime import datetime, timezone

import pytest

from geolocation.gpx_reader import coordinate_at, read_gpx_track


def test_gpx_points_are_parsed_and_interpolated_in_time(tmp_path):
    track = tmp_path / "route.gpx"
    track.write_text(
        '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        '<trkpt lat="12.0" lon="77.0"><time>2026-01-01T00:00:00Z</time></trkpt>'
        '<trkpt lat="14.0" lon="79.0"><time>2026-01-01T00:00:10Z</time></trkpt>'
        '</trkseg></trk></gpx>',
        encoding="utf-8",
    )
    points = read_gpx_track(track)
    middle = coordinate_at(points, datetime(2026, 1, 1, 0, 0, 5, tzinfo=timezone.utc))
    assert middle == (13.0, 78.0)
    assert coordinate_at(points, datetime(2025, 12, 31, 23, 59, 59, tzinfo=timezone.utc)) is None


def test_gpx_out_of_range_coordinates_are_rejected(tmp_path):
    track = tmp_path / "bad.gpx"
    track.write_text(
        '<gpx><trk><trkseg><trkpt lat="91" lon="77">'
        '<time>2026-01-01T00:00:00Z</time></trkpt></trkseg></trk></gpx>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out-of-range"):
        read_gpx_track(track)
