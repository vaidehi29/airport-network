"""
COMPONENT : Tests — raw data integrity
PURPOSE   : Check that the downloaded raw files match the committed manifest.
INPUTS    : data/raw/MANIFEST.json, data/raw/*.dat
OUTPUTS   : pytest results
DEPENDS ON: src.config, src.download_data
WHY       : Raw data is not in Git, so this confirms everyone runs the analysis
            on byte-identical input files.
"""

import json

import pytest

from src.config import MANIFEST_PATH, RAW_DIR, RAW_FILES
from src.download_data import count_lines, sha256_of

pytestmark = pytest.mark.skipif(
    not MANIFEST_PATH.exists(),
    reason="No manifest yet; run `python -m src.download_data` first.",
)


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_lists_every_raw_file():
    assert set(_manifest()["files"]) == set(RAW_FILES)


@pytest.mark.parametrize("name", RAW_FILES)
def test_raw_file_matches_manifest(name):
    path = RAW_DIR / name
    assert path.exists(), f"{name} missing; run `python -m src.download_data`"
    entry = _manifest()["files"][name]
    assert sha256_of(path) == entry["sha256"]
    assert count_lines(path) == entry["line_count"]
