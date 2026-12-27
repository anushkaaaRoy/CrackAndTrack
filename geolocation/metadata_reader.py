from datetime import datetime, timezone
from typing import Optional

from PIL import ExifTags, Image


def _rational_to_float(value):
    try:
        return float(value)
    except TypeError:
        return float(value.numerator) / float(value.denominator)


def read_image_metadata(path: str) -> dict:
    metadata = {"latitude": None, "longitude": None, "gps_accuracy_m": None, "observed_at": None}
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            gps_info = exif.get_ifd(ExifTags.IFD.GPSInfo)
            latitude = gps_info.get(2)
            longitude = gps_info.get(4)
            if latitude and longitude:
                lat = sum(_rational_to_float(value) / (60 ** index) for index, value in enumerate(latitude))
                lon = sum(_rational_to_float(value) / (60 ** index) for index, value in enumerate(longitude))
                if gps_info.get(1) == "S":
                    lat = -lat
                if gps_info.get(3) == "W":
                    lon = -lon
                metadata["latitude"] = lat
                metadata["longitude"] = lon

            exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
            exif_by_name = {ExifTags.TAGS.get(key, key): value for key, value in exif_ifd.items()}
            captured = exif_by_name.get("DateTimeOriginal")
            offset = exif_by_name.get("OffsetTimeOriginal")
            if captured and offset:
                parsed = datetime.strptime(f"{captured}{offset}", "%Y:%m:%d %H:%M:%S%z")
                metadata["observed_at"] = parsed.astimezone(timezone.utc)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ZeroDivisionError):
        return metadata
    return metadata


def read_image_gps(path: str) -> tuple[Optional[float], Optional[float]]:
    metadata = read_image_metadata(path)
    return metadata["latitude"], metadata["longitude"]
