import pytest
from PIL import Image
from scripts.prepare_dataset import _assign_splits, _yolo_label_line, parse_voc, prepare


def test_parse_voc_extracts_only_valid_d40(tmp_path):
    xml = tmp_path / "road.xml"
    xml.write_text(
        "<annotation><size><width>100</width><height>50</height></size>"
        "<object><name>D40</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
        "<object><name>D00</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>"
        "<object><name>D40</name><bndbox><xmin>40</xmin><ymin>40</ymin><xmax>40</xmax><ymax>45</ymax></bndbox></object>"
        "</annotation>",
        encoding="utf-8",
    )
    _, boxes, details = parse_voc(xml)
    assert details == {}
    assert boxes == [(0.2, 0.4, 0.2, 0.4)]


def test_exact_duplicates_stay_in_the_same_split():
    records = [
        {"sha256": "same"},
        {"sha256": "same"},
        {"sha256": "other"},
    ]
    splits = _assign_splits(records, seed=42)
    assert splits["same"] == splits["same"]
    assert set(splits) == {"same", "other"}


def test_yolo_label_rounding_keeps_box_inside_image():
    fields = _yolo_label_line((0.8354166667, 0.6506944444, 0.3291666667, 0.0958333333)).split()
    _, x, y, width, height = fields
    x, y, width, height = map(float, (x, y, width, height))
    assert x - width / 2 >= 0
    assert x + width / 2 <= 1
    assert y - height / 2 >= 0
    assert y + height / 2 <= 1


def test_prepare_keeps_official_test_images_separate_and_refuses_overwrite(tmp_path):
    images = tmp_path / "train" / "images"
    annotations = tmp_path / "train" / "xmls"
    official_test = tmp_path / "official" / "images"
    output = tmp_path / "prepared"
    images.mkdir(parents=True)
    annotations.mkdir(parents=True)
    official_test.mkdir(parents=True)
    Image.new("RGB", (20, 20), "white").save(images / "India_000001.jpg")
    Image.new("RGB", (20, 20), "black").save(official_test / "India_000002.jpg")
    (annotations / "India_000001.xml").write_text(
        "<annotation><filename>India_000001.jpg</filename><size><width>20</width><height>20</height></size></annotation>",
        encoding="utf-8",
    )

    summary = prepare(images, annotations, output, official_test_dir=official_test)
    assert summary["prepared_annotated_images"] == 1
    assert summary["official_unannotated_test_images_copied_separately"] == 1
    assert (output / "official_test" / "images" / "India_000002.jpg").is_file()
    assert not (output / "images" / "test" / "India_000002.jpg").exists()
    assert "path:" not in (output / "data.yaml").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare(images, annotations, output, official_test_dir=official_test)
