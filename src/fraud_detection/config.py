"""Load the project configuration from ``configs/config.yaml``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class DataConfig:
    url: str
    sha256: str
    raw_path: Path
    processed_path: Path
    target: str


@dataclass(frozen=True)
class Config:
    data: DataConfig


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    d = raw["data"]
    return Config(
        data=DataConfig(
            url=d["url"],
            sha256=d["sha256"],
            raw_path=PROJECT_ROOT / d["raw_path"],
            processed_path=PROJECT_ROOT / d["processed_path"],
            target=d["target"],
        )
    )
