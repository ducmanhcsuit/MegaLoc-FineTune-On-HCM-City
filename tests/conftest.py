"""Shared fixtures: import paths, synthetic images and CSV helpers."""

import csv
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

PILOT = ROOT / "data" / "mapillary_hcm_vpr_v1"
PILOT_DESCRIPTORS = ROOT / "outputs" / "pilot_run" / "val_megaloc_pretrained.npz"


def pytest_addoption(parser):
    parser.addoption("--run-model", action="store_true", default=False,
                     help="chạy các test có marker 'model' (MegaLoc thật, chậm)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-model"):
        return
    skip = pytest.mark.skip(reason="cần --run-model để chạy MegaLoc thật")
    for item in items:
        if "model" in item.keywords:
            item.add_marker(skip)


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_image(path, size=(32, 24), color=(120, 60, 30), mode="RGB", fmt="JPEG", exif=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new(mode, size, color)
    kwargs = {"exif": exif} if exif is not None else {}
    image.save(path, format=fmt, **kwargs)
    return path


@pytest.fixture
def csv_writer():
    return write_csv


@pytest.fixture
def image_maker():
    return make_image
