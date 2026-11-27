"""Download Stack Overflow Developer Survey 2025 and 2026 datasets into data/.

Uses the official StackExchange/Survey Git LFS archive via media.githubusercontent.com
(never raw.githubusercontent.com, which only serves Git LFS pointer files).

Run once:
    uv run python get_data.py
"""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

BASE_ARCHIVE_URL = (
    "https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive"
)

DATA_DIR = Path(__file__).resolve().parent / "data"

DATASETS: dict[str, dict[str, str]] = {
    "2026/survey_results_public.csv": {
        "url": f"{BASE_ARCHIVE_URL}/2026/survey_results_public.csv",
        "label": "Stack Overflow Developer Survey 2026 (results)",
    },
    "2026/survey_results_schema.csv": {
        "url": f"{BASE_ARCHIVE_URL}/2026/survey_results_schema.csv",
        "label": "Stack Overflow Developer Survey 2026 (schema)",
    },
    "2025/results.csv": {
        "url": f"{BASE_ARCHIVE_URL}/2025/results.csv",
        "label": "Stack Overflow Developer Survey 2025 (results)",
    },
    "2025/schema.csv": {
        "url": f"{BASE_ARCHIVE_URL}/2025/schema.csv",
        "label": "Stack Overflow Developer Survey 2025 (schema)",
    },
}

LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _is_valid_csv(path: Path) -> bool:
    """Verify the file exists, is non-empty, and is not a Git LFS pointer stub."""
    if not path.exists() or path.stat().st_size < 100:
        return False
    with path.open("rb") as fh:
        header = fh.read(len(LFS_POINTER_PREFIX))
    return not header.startswith(LFS_POINTER_PREFIX)


def download_file(url: str, target: Path, label: str = "") -> Path:
    """Stream-download a single CSV file to target, atomically replacing any partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if _is_valid_csv(target):
        print(f"[OK] Already present: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return target

    desc = label or target.name
    print(f"[DL] Downloading {desc} from {url} ...")
    tmp_path = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "so-2026-analytics-app/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=300) as response, tmp_path.open("wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
        if not _is_valid_csv(tmp_path):
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Downloaded file {target.name} appears to be a Git LFS pointer or empty. "
                f"Check URL: {url}"
            )
        tmp_path.replace(target)
        print(f"[OK] Saved {target} ({target.stat().st_size / 1e6:.1f} MB)")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def ensure_data(years: tuple[int, ...] = (2026, 2025), data_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Ensure all required Stack Overflow CSV files exist locally, downloading any missing ones."""
    year_prefixes = {f"{y}/" for y in years}
    paths: dict[str, Path] = {}
    for rel_path, meta in DATASETS.items():
        if any(rel_path.startswith(prefix) for prefix in year_prefixes):
            target = data_dir / rel_path
            paths[rel_path] = download_file(meta["url"], target, meta["label"])
    return paths


if __name__ == "__main__":
    ensure_data()
