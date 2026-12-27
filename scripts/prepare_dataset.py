import argparse
import hashlib
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
D40_NAMES = {"d40"}
SPLIT_RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}


def _tag(element, name: str):
    return next((child for child in element if child.tag.rsplit("}", 1)[-1] == name), None)


def _text(element, name: str, default: str = "") -> str:
    child = _tag(element, name)
    return (child.text or default).strip() if child is not None else default


def parse_voc_detailed(xml_path: Path) -> dict:
    result = {
        "categories": Counter(),
        "boxes": [],
        "object_count": 0,
        "invalid_boxes": [],
        "error": None,
        "image_filename": None,
        "size": None,
    }
    try:
        root = ET.parse(xml_path).getroot()
    except (ET.ParseError, OSError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    result["image_filename"] = _text(root, "filename") or None
    size = _tag(root, "size")
    width = float(_text(size, "width", "0")) if size is not None else 0.0
    height = float(_text(size, "height", "0")) if size is not None else 0.0
    result["size"] = (width, height)

    objects = [node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "object"]
    result["object_count"] = len(objects)
    for index, obj in enumerate(objects, start=1):
        name = _text(obj, "name")
        result["categories"][name] += 1
        box = _tag(obj, "bndbox")
        if box is None:
            result["invalid_boxes"].append({"object": index, "class": name, "reason": "missing bndbox"})
            continue
        try:
            xmin = float(_text(box, "xmin"))
            ymin = float(_text(box, "ymin"))
            xmax = float(_text(box, "xmax"))
            ymax = float(_text(box, "ymax"))
        except ValueError as exc:
            result["invalid_boxes"].append({"object": index, "class": name, "reason": f"invalid coordinate: {exc}"})
            continue
        if width <= 0 or height <= 0:
            result["invalid_boxes"].append({"object": index, "class": name, "reason": "missing or invalid image size"})
            continue
        if xmin < 0 or ymin < 0 or xmax > width or ymax > height or xmax <= xmin or ymax <= ymin:
            result["invalid_boxes"].append({
                "object": index, "class": name, "reason": "coordinates outside image or non-positive box",
                "bbox": [xmin, ymin, xmax, ymax], "image_size": [width, height],
            })
            continue
        if name.strip().lower() in D40_NAMES:
            result["boxes"].append((
                (xmin + xmax) / (2 * width),
                (ymin + ymax) / (2 * height),
                (xmax - xmin) / width,
                (ymax - ymin) / height,
                xmin, ymin, xmax, ymax,
            ))
    return result


def parse_voc(xml_path: Path) -> tuple[int | None, list[tuple[float, float, float, float]], dict]:
    """Compatibility wrapper returning the existing normalized YOLO parser shape."""
    parsed = parse_voc_detailed(xml_path)
    if parsed["error"]:
        return None, [], {"error": parsed["error"]}
    boxes = [box[:4] for box in parsed["boxes"]]
    return parsed["object_count"], boxes, {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assign_splits(records: list[dict], seed: int) -> dict[str, str]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["sha256"]].append(record)
    keys = list(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: len(groups[key]), reverse=True)
    targets = {name: len(records) * ratio for name, ratio in SPLIT_RATIOS.items()}
    counts = Counter()
    result = {}
    for key in keys:
        split = min(SPLIT_RATIOS, key=lambda name: (counts[name] / targets[name], name))
        result[key] = split
        counts[split] += len(groups[key])
    return result


def _write_preview(image_path: Path, boxes: list[tuple], destination: Path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for box in boxes:
        _, _, _, _, x1, y1, x2, y2 = box
        draw.rectangle((x1, y1, x2, y2), outline=(255, 50, 50), width=3)
        draw.text((x1, max(0, y1 - 16)), "D40 pothole", fill=(255, 50, 50))
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination, quality=92)


def _yolo_label_line(box: tuple) -> str:
    x_center, y_center, width, height = box[:4]
    x_center = round(x_center, 8)
    y_center = round(y_center, 8)
    width = min(round(width, 8), max(0.0, 2 * min(x_center, 1 - x_center) - 1e-7))
    height = min(round(height, 8), max(0.0, 2 * min(y_center, 1 - y_center) - 1e-7))
    return "0 " + " ".join(f"{value:.8f}" for value in (x_center, y_center, width, height))


def prepare(
    images_dir: Path,
    annotations_dir: Path,
    output: Path,
    seed: int = 42,
    official_test_dir: Path | None = None,
) -> dict:
    if output.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {output}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Training images directory does not exist: {images_dir}")
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Annotation directory does not exist: {annotations_dir}")
    if official_test_dir is not None and not official_test_dir.is_dir():
        raise FileNotFoundError(f"Official test images directory does not exist: {official_test_dir}")

    images = sorted(path for path in images_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    xml_files = sorted(path for path in annotations_dir.rglob("*.xml") if path.is_file())
    if not images:
        raise ValueError(f"No supported images found under {images_dir}")
    if not xml_files:
        raise ValueError(f"No Pascal VOC XML files found under {annotations_dir}")

    images_by_stem = {path.stem.casefold(): path for path in images}
    xml_by_stem = {path.stem.casefold(): path for path in xml_files}
    missing_xml = sorted(str(path) for key, path in images_by_stem.items() if key not in xml_by_stem)
    unmatched_xml = sorted(str(path) for key, path in xml_by_stem.items() if key not in images_by_stem)

    records = []
    invalid_xml = []
    invalid_boxes = []
    filename_mismatches = []
    category_counts = Counter()
    all_valid_d40_count = 0
    empty_annotated_images = 0
    corrupt_images = []
    for key, image_path in images_by_stem.items():
        xml_path = xml_by_stem.get(key)
        if xml_path is None:
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
        except Exception as exc:
            corrupt_images.append({"image": str(image_path), "reason": f"{type(exc).__name__}: {exc}"})
            continue
        parsed = parse_voc_detailed(xml_path)
        if parsed["error"]:
            invalid_xml.append({"xml": str(xml_path), "reason": parsed["error"]})
            continue
        category_counts.update(parsed["categories"])
        if parsed["image_filename"] and Path(parsed["image_filename"]).stem.casefold() != image_path.stem.casefold():
            filename_mismatches.append({
                "xml": str(xml_path), "declared_filename": parsed["image_filename"], "matched_image": image_path.name,
            })
        if parsed["invalid_boxes"]:
            invalid_boxes.extend({"xml": str(xml_path), "image": str(image_path), **issue} for issue in parsed["invalid_boxes"])
        boxes = parsed["boxes"]
        all_valid_d40_count += len(boxes)
        if parsed["object_count"] == 0:
            empty_annotated_images += 1
        records.append({
            "image": image_path,
            "xml": xml_path,
            "boxes": boxes,
            "sha256": _sha256(image_path),
        })

    split_by_hash = _assign_splits(records, seed)
    image_counts = Counter()
    instance_counts = Counter()
    for split in SPLIT_RATIOS:
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    preview_candidates: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        split = split_by_hash[record["sha256"]]
        image_counts[split] += 1
        instance_counts[split] += len(record["boxes"])
        image_name = record["image"].name
        shutil.copy2(record["image"], output / "images" / split / image_name)
        label_path = output / "labels" / split / f"{record['image'].stem}.txt"
        label_path.write_text(
            "\n".join(_yolo_label_line(box) for box in record["boxes"]),
            encoding="utf-8",
        )
        if record["boxes"]:
            preview_candidates[split].append(record)

    rng = random.Random(seed)
    preview_manifest = []
    for split, candidates in preview_candidates.items():
        for index, record in enumerate(rng.sample(candidates, min(3, len(candidates))), start=1):
            preview = output / "verification_samples" / split / f"sample_{index}_{record['image'].stem}.jpg"
            _write_preview(record["image"], record["boxes"], preview)
            preview_manifest.append({
                "split": split,
                "image": str(record["image"]),
                "preview": str(preview),
                "d40_instances": len(record["boxes"]),
            })

    official_images = []
    if official_test_dir is not None:
        official_images = sorted(
            path for path in official_test_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        official_dir = output / "official_test" / "images"
        official_dir.mkdir(parents=True, exist_ok=True)
        for image_path in official_images:
            shutil.copy2(image_path, official_dir / image_path.name)

    output.mkdir(parents=True, exist_ok=True)
    data_yaml = output / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
            "  0: pothole",
            "",
        ]),
        encoding="utf-8",
    )
    summary = {
        "source_training_images_dir": str(images_dir),
        "source_annotations_dir": str(annotations_dir),
        "source_official_test_images_dir": str(official_test_dir) if official_test_dir else None,
        "seed": seed,
        "split_ratios": SPLIT_RATIOS,
        "training_images_found": len(images),
        "xml_annotations_found": len(xml_files),
        "matched_annotated_images_pre_validation": len(set(images_by_stem) & set(xml_by_stem)),
        "prepared_annotated_images": len(records),
        "missing_xml_for_images": len(missing_xml),
        "xml_without_matching_image": len(unmatched_xml),
        "invalid_xml_files": len(invalid_xml),
        "invalid_bounding_boxes": len(invalid_boxes),
        "corrupt_images": len(corrupt_images),
        "xml_filename_mismatches": len(filename_mismatches),
        "category_object_counts": dict(category_counts),
        "d40_pothole_instances": all_valid_d40_count,
        "images_with_no_objects_in_complete_xml": empty_annotated_images,
        "split_image_counts": dict(image_counts),
        "split_d40_instance_counts": dict(instance_counts),
        "exact_duplicate_groups_kept_together": len(records) - len({record["sha256"] for record in records}),
        "official_unannotated_test_images_copied_separately": len(official_images),
        "official_test_used_for_metrics": False,
        "verification_samples": preview_manifest,
        "warnings": [
            "Images without XML annotations were excluded, not labelled as negative examples.",
            "Empty valid XML annotations are treated as negative images.",
            "Official unannotated test images are stored separately and are not referenced by data.yaml.",
            "Only exact SHA-256 duplicates are guaranteed to remain grouped; source metadata was not present to establish other frame relationships.",
        ],
    }
    (output / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "missing_xml_for_images.json").write_text(json.dumps(missing_xml, indent=2), encoding="utf-8")
    (output / "unmatched_xml_files.json").write_text(json.dumps(unmatched_xml, indent=2), encoding="utf-8")
    (output / "invalid_xml_files.json").write_text(json.dumps(invalid_xml, indent=2), encoding="utf-8")
    (output / "invalid_bounding_boxes.json").write_text(json.dumps(invalid_boxes, indent=2), encoding="utf-8")
    (output / "corrupt_images.json").write_text(json.dumps(corrupt_images, indent=2), encoding="utf-8")
    (output / "xml_filename_mismatches.json").write_text(json.dumps(filename_mismatches, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare RDD2022 D40 pothole data for YOLOv8 training")
    parser.add_argument("--images", type=Path, required=True, help="Annotated training images directory")
    parser.add_argument("--annotations", type=Path, required=True, help="Pascal VOC XML directory")
    parser.add_argument("--official-test-images", type=Path, help="Unannotated official test image directory (kept separate)")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing paths are never overwritten")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        summary = prepare(
            args.images,
            args.annotations,
            args.output,
            seed=args.seed,
            official_test_dir=args.official_test_images,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
