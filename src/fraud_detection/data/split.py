"""Deduplicate the validated transactions and split them chronologically.

A random split would let the model "see the future": transactions from the
test period would leak into training. Real fraud systems are trained on past
data and judged on what happens next, so we split by time instead.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

from fraud_detection.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from fraud_detection.data.validate import TARGET

logger = logging.getLogger(__name__)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows, keeping the first occurrence."""
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    logger.info("Dropped %d exact duplicate rows", before - len(df))
    return df


def time_split(
    df: pd.DataFrame, train_frac: float, val_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train / validation / test by the order of ``Time``."""
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("fractions must be in (0, 1) and sum to less than 1")
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        split_cfg = yaml.safe_load(f)["split"]
    out_dir = PROJECT_ROOT / split_cfg["output_dir"]

    df = deduplicate(pd.read_parquet(cfg.data.processed_path))
    parts = time_split(df, split_cfg["train_frac"], split_cfg["val_frac"])
    for name, part in zip(["train", "val", "test"], parts, strict=True):
        path: Path = out_dir / f"{name}.parquet"
        part.to_parquet(path, index=False)
        logger.info(
            "%-5s %6d rows, %3d fraud (%.3f%%), Time %.0f to %.0f",
            name,
            len(part),
            int(part[TARGET].sum()),
            100 * part[TARGET].mean(),
            part["Time"].min(),
            part["Time"].max(),
        )


if __name__ == "__main__":
    main()
