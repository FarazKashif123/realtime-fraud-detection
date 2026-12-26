import pytest
import yaml

from fraud_detection.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from fraud_detection.data.validate import TARGET


def test_default_config_paths_are_inside_the_project():
    data = load_config().data
    assert data.raw_path == PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
    assert data.processed_path.is_relative_to(PROJECT_ROOT)


def test_default_config_matches_the_code():
    data = load_config().data
    assert data.target == TARGET
    assert len(data.sha256) == 64
    int(data.sha256, 16)  # raises if it is not a hex digest


def test_default_split_leaves_room_for_a_test_set():
    split = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))["split"]
    assert 0 < split["train_frac"] + split["val_frac"] < 1


def test_missing_key_raises(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  url: https://example.com/data.csv\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(path)
