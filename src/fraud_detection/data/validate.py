"""Schema validation for the raw transactions and conversion to Parquet."""

from __future__ import annotations

import logging

import pandas as pd
import pandera.pandas as pa

from fraud_detection.config import load_config

logger = logging.getLogger(__name__)

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time", *PCA_FEATURES, "Amount"]
TARGET = "Class"

TRANSACTION_SCHEMA = pa.DataFrameSchema(
    {
        # Seconds elapsed since the first transaction in the dataset (two days).
        "Time": pa.Column(float, [pa.Check.ge(0), pa.Check.le(2 * 24 * 3600)]),
        **{c: pa.Column(float, nullable=False) for c in PCA_FEATURES},
        "Amount": pa.Column(float, pa.Check.ge(0)),
        TARGET: pa.Column(int, pa.Check.isin([0, 1])),
    },
    checks=[
        # Fraud is rare; a rate far outside this range means the data changed.
        pa.Check(lambda df: 0.0005 <= df[TARGET].mean() <= 0.01, error="fraud rate out of range"),
        pa.Check(lambda df: df["Time"].is_monotonic_increasing, error="Time not sorted"),
    ],
    strict=True,
    coerce=True,
)


def load_raw(path) -> pd.DataFrame:
    return pd.read_csv(path)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    return TRANSACTION_SCHEMA.validate(df, lazy=True)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config().data
    df = validate(load_raw(cfg.raw_path))
    n_dupes = int(df.duplicated().sum())
    logger.info(
        "Valid: %d rows, %d fraud (%.3f%%), %d exact duplicate rows",
        len(df),
        int(df[TARGET].sum()),
        100 * df[TARGET].mean(),
        n_dupes,
    )
    cfg.processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg.processed_path, index=False)
    logger.info("Wrote %s", cfg.processed_path)


if __name__ == "__main__":
    main()
