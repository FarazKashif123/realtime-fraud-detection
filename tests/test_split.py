import pandas as pd
import pytest

from fraud_detection.data.split import deduplicate, time_split


def frame(n: int = 100) -> pd.DataFrame:
    # Deliberately shuffled so the split has to sort by Time itself.
    return pd.DataFrame({"Time": range(n), "Amount": 1.0, "Class": 0}).sample(
        frac=1, random_state=0
    )


def test_split_sizes():
    train, val, test = time_split(frame(), 0.7, 0.15)
    assert (len(train), len(val), len(test)) == (70, 15, 15)


def test_split_is_chronological():
    train, val, test = time_split(frame(), 0.7, 0.15)
    assert train["Time"].max() < val["Time"].min()
    assert val["Time"].max() < test["Time"].min()


def test_bad_fractions_rejected():
    with pytest.raises(ValueError):
        time_split(frame(), 0.9, 0.2)


def test_deduplicate_removes_exact_copies():
    df = pd.DataFrame({"Time": [0, 0, 1], "Amount": [5.0, 5.0, 5.0], "Class": [0, 0, 0]})
    assert len(deduplicate(df)) == 2
