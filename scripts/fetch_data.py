"""Download the large data and model files that are not tracked in git.

They are published as assets of the ``data-2026-11`` GitHub Release. Each file
is saved to its original path in the repository; files already present are
skipped. Standard library only.

Usage (from anywhere):

    python scripts/fetch_data.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/kalebcoleman/nau-capstone/releases/download/data-2026-11"

# Repository path -> sha256 of the release asset (asset name = file name).
FILES = {
    "analysis/nba/data/nba_shots_2014_2024.csv.gz": "5ce50d6378c9ea85032391b33798522c4563be416e2652af042d82337c3dd2bb",
    "analysis/nba/data/nba_shots_training.csv.gz": "f349201d1bc016349d03daafc3c4df844a9470411adef4e752ffce9bec366202",
    "analysis/nba/data/player_box_advanced_2025-26.csv": "63d3256d89b2513201dc87deb84943b664546a6e91b4d824aad4004c01d139af",
    "analysis/nba/data/player_box_usage_2025-26.csv": "b033cb0dadbfca28dc40d61e6936457fe6387d1d24dae2b70e8922098e178960",
    "analysis/nba/data/shots_with_xp_2025-26.parquet": "5fef583fe7c484ab577113edfda64ef3634c668c6b1976ffb2c0582a19cde5c4",
    "analysis/nba/models/gam_model_2025-26.pkl": "3c284c18349d4f3d8aa10c32fa28122c0a7f25f4e99607ec59edd20cac9c8e5e",
    "analysis/nhl/data/app_data/nhl_shots_2014_2024.csv.gz": "9dea8844e4a9bc9ba75a0f7d79422cde18adaa9fc8471a3363d6d695be9fb9c3",
    "analysis/nhl/data/app_data/nhl_shots_2024.csv.gz": "da7642ea6094de9759271cd8eb24d449865be050f17a2b8e78b770140de0902a",
    "analysis/nhl/models/nhl_expected_goal_gam_2014_2024.pkl": "086f224f1e0b94ab60c07f9b47a38636851f0af26783367129702cfad3e97ebe",
}


def fetch(relative: str, expected_sha256: str) -> None:
    target = REPO_ROOT / relative
    if target.exists():
        print(f"skip  {relative} (already present)")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    url = f"{RELEASE_URL}/{target.name}"
    print(f"fetch {relative}")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != expected_sha256:
        partial.unlink()
        raise RuntimeError(f"checksum mismatch for {url}")
    partial.replace(target)


def main() -> int:
    failed = []
    for relative, sha256 in FILES.items():
        try:
            fetch(relative, sha256)
        except Exception as error:  # report every failure, then exit non-zero
            print(f"error {relative}: {error}", file=sys.stderr)
            failed.append(relative)
    if failed:
        print(f"{len(failed)} file(s) failed to download.", file=sys.stderr)
        return 1
    print("All data files are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
