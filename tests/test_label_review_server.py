import csv

import pytest

from scripts.label_review_server import save_row

FIELDS = [
    "review_id", "image_file", "subject_id", "subject_id_source", "outline_visibility",
    "pose", "label", "confidence_1_to_3", "review_notes",
]


@pytest.fixture
def sheet(tmp_path):
    path = tmp_path / "annotator_a.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for rid in ("R0001", "R0002"):
            writer.writerow({"review_id": rid, "image_file": f"images/{rid}.jpg"})
    return path


def _rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def test_save_row_updates_only_that_row(sheet):
    save_row(sheet, "R0002", {
        "label": "Oval", "outline_visibility": "clear", "pose": "frontal",
        "confidence_1_to_3": "2", "subject_id": "unknown", "review_notes": "line\nbreak",
        "image_file": "../../coordinator_only/answer_key.csv",  # not editable, must be ignored
    })
    first, second = _rows(sheet)
    assert first["label"] == ""
    assert second["label"] == "oval"
    assert second["confidence_1_to_3"] == "2"
    assert second["review_notes"] == "line break"
    assert second["image_file"] == "images/R0002.jpg"
    assert list(_rows(sheet)[0]) == FIELDS


def test_save_row_allows_partial_rows(sheet):
    save_row(sheet, "R0001", {"label": "unclear"})
    assert _rows(sheet)[0]["label"] == "unclear"


@pytest.mark.parametrize("update", [{"label": "triangle"}, {"confidence_1_to_3": "4"}, {"pose": "side"}])
def test_save_row_rejects_unknown_values(sheet, update):
    before = sheet.read_bytes()
    with pytest.raises(ValueError):
        save_row(sheet, "R0001", update)
    assert sheet.read_bytes() == before


def test_save_row_rejects_unknown_review_id(sheet):
    with pytest.raises(KeyError):
        save_row(sheet, "R9999", {"label": "oval"})
