#!/usr/bin/env python
"""
Download the Fairy-Stockfish UCI engine for the current platform.

Replaces the need to bundle a pre-compiled engine binary in the repository.
Run once before starting the training pipeline:

    python tools/download_engine.py
"""

from __future__ import annotations

import platform
import sys
import urllib.request
from pathlib import Path

# Replace these URLs with your actual build/release URLs.
# These point to the official Fairy-Stockfish releases on GitHub.
ENGINE_URLS: dict[str, str] = {
    "Windows": "https://github.com/ianfab/Fairy-Stockfish/releases/latest/download/fairy-stockfish_x86-64-bmi2.exe",
    "Linux": "https://github.com/ianfab/Fairy-Stockfish/releases/latest/download/fairy-stockfish_x86-64-bmi2",
    # macOS builds are not officially published; build from source if needed.
}

SOURCE_INSTRUCTIONS = (
    "No pre-built engine available for {system}. Build from source: https://github.com/ianfab/Fairy-Stockfish"
)


def download_engine(target_dir: Path | None = None) -> Path:
    """Download Fairy-Stockfish for the current OS. Returns the path to the binary."""
    system = platform.system()
    url = ENGINE_URLS.get(system)

    if url is None:
        print(SOURCE_INSTRUCTIONS.format(system=system))
        sys.exit(1)

    if target_dir is None:
        target_dir = Path(__file__).resolve().parent.parent / "engines"

    target_dir.mkdir(parents=True, exist_ok=True)

    filename = Path(url).name
    target = target_dir / filename

    if target.exists():
        print(f"Engine already exists at {target} (delete to re-download)")
        return target

    print(f"Downloading Fairy-Stockfish for {system}...")
    print(f"  URL: {url}")
    print(f"  Target: {target}")

    urllib.request.urlretrieve(url, target)
    print(f"Downloaded engine to {target}")

    # Make executable on Unix
    if system != "Windows":
        target.chmod(target.stat().st_mode | 0o111)

    return target


if __name__ == "__main__":
    download_engine()
