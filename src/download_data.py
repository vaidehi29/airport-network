"""
COMPONENT : Data download
PURPOSE   : Download the raw OpenFlights files and record where and when they
            came from.
INPUTS    : OPENFLIGHTS_BASE_URL and RAW_FILES from src/config.py
OUTPUTS   : data/raw/airports.dat, data/raw/routes.dat,
            data/raw/MANIFEST.json (URL, UTC download time, size, SHA-256,
            line count for each file)
DEPENDS ON: Standard library only
WHY       : Raw data is not committed to Git. The manifest is committed, so
            anyone can re-download and verify (via the checksums) that they
            have exactly the same input data.

Usage:
    python -m src.download_data          # skip files that already exist
    python -m src.download_data --force  # re-download everything
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from src.config import MANIFEST_PATH, OPENFLIGHTS_BASE_URL, RAW_DIR, RAW_FILES

# Generic client name: no personal details are sent to the server.
USER_AGENT = "airport-network-analysis/0.1 (python-urllib)"


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_lines(path: Path) -> int:
    """Count raw lines in a file (OpenFlights .dat files have no header row)."""
    with path.open("rb") as f:
        return sum(1 for _ in f)


def download_file(url: str, dest: Path) -> None:
    """Download `url` to `dest`, writing to a temp file first so a failed
    download never leaves a half-written file in data/raw/."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as out:
        out.write(response.read())
    tmp.replace(dest)


def main(force: bool = False) -> dict:
    """Download each raw file (unless present) and write the manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Keep existing manifest entries so a skipped file keeps its original
    # download timestamp instead of being stamped with "now".
    old_manifest = {}
    if MANIFEST_PATH.exists():
        old_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    old_files = old_manifest.get("files", {})

    files_info = {}
    for name in RAW_FILES:
        url = f"{OPENFLIGHTS_BASE_URL}/{name}"
        dest = RAW_DIR / name

        if dest.exists() and not force:
            print(f"[skip] {name} already exists (use --force to re-download)")
            downloaded_at = old_files.get(name, {}).get("downloaded_at_utc")
        else:
            print(f"[download] {url}")
            download_file(url, dest)
            downloaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        info = {
            "url": url,
            "downloaded_at_utc": downloaded_at,
            "size_bytes": dest.stat().st_size,
            "sha256": sha256_of(dest),
            "line_count": count_lines(dest),
        }
        files_info[name] = info
        print(f"         {info['line_count']:>6} lines, {info['size_bytes']:>8} bytes")

    manifest = {
        "source": "OpenFlights (https://openflights.org/data.html)",
        "note": "Historical snapshot; not the current airline network.",
        "files": files_info,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] wrote {MANIFEST_PATH.relative_to(RAW_DIR.parent.parent)}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    main(force=parser.parse_args().force)
