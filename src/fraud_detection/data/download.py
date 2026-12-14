"""Download the raw credit card transactions dataset and verify its checksum."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import requests

from fraud_detection.config import load_config

logger = logging.getLogger(__name__)
CHUNK_SIZE = 1 << 20


def sha256sum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: str, force: bool = False) -> Path:
    """Download ``url`` to ``dest`` atomically; skip if a verified copy exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        if sha256sum(dest) == expected_sha256:
            logger.info("Verified copy already at %s, skipping download", dest)
            return dest
        logger.warning("Checksum mismatch for existing %s, downloading again", dest)

    tmp = dest.with_suffix(dest.suffix + ".part")
    logger.info("Downloading %s", url)
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(CHUNK_SIZE):
                f.write(chunk)

    actual = sha256sum(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch: expected {expected_sha256}, got {actual}")
    tmp.replace(dest)
    logger.info("Saved %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config().data
    download(cfg.url, cfg.raw_path, cfg.sha256, force=args.force)


if __name__ == "__main__":
    main()
