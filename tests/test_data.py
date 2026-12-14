import hashlib

import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest

from fraud_detection.data.download import sha256sum
from fraud_detection.data.validate import FEATURES, TARGET, validate


def make_frame(n: int = 1000, fraud_every: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df["Time"] = np.linspace(0, 1000, n)
    df["Amount"] = rng.exponential(80, size=n)
    df[TARGET] = (np.arange(n) % fraud_every == 0).astype(int)
    return df


def test_valid_frame_passes():
    out = validate(make_frame())
    assert len(out) == 1000


def test_negative_amount_fails():
    df = make_frame()
    df.loc[3, "Amount"] = -1
    with pytest.raises(pe.SchemaErrors):
        validate(df)


def test_unexpected_column_fails():
    df = make_frame().assign(extra=1.0)
    with pytest.raises(pe.SchemaErrors):
        validate(df)


def test_implausible_fraud_rate_fails():
    with pytest.raises(pe.SchemaErrors):
        validate(make_frame(fraud_every=2))


def test_sha256sum(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"fraud")
    assert sha256sum(p) == hashlib.sha256(b"fraud").hexdigest()
