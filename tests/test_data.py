import shutil

import numpy as np
import pytest
from PIL import Image

from cvad import common


@pytest.fixture
def prepared_dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(common.PROTOCOL, "categories", ["fixture"])
    rng = np.random.default_rng(7)
    base = tmp_path / "fixture"
    for folder in ["train/good", "test/good", "test/bad", "ground_truth/bad"]:
        (base / folder).mkdir(parents=True)
    for index in range(64):
        Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(base / f"train/good/{index:03d}.png")
    for kind in ["good", "bad"]:
        Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(base / f"test/{kind}/image.png")
    Image.fromarray(np.full((8, 8), 255, dtype=np.uint8)).save(base / "ground_truth/bad/image.png")
    return tmp_path


def test_calibration_exclusion_and_official_block_selection(prepared_dataset):
    info = common.build_manifest(prepared_dataset)["categories"]["fixture"]
    assert info["calibration"][-1].endswith("019.png")
    assert info["references"]["1:0"] == ["fixture/train/good/020.png"]
    assert info["references"]["8:2"] == [f"fixture/train/good/{i:03d}.png" for i in range(36, 44)]
    assert info["tuning"] == [f"fixture/train/good/{i:03d}.png" for i in range(44, 48)]
    assert [item["label"] for item in info["test"]] == [0, 1]


def test_exact_content_train_test_leakage_rejected(prepared_dataset):
    base = prepared_dataset / "fixture"
    shutil.copyfile(base / "train/good/050.png", base / "test/good/image.png")
    with pytest.raises(ValueError, match="train/test leakage"):
        common.build_manifest(prepared_dataset)


def test_content_identical_calibration_reference_leakage_rejected(prepared_dataset):
    base = prepared_dataset / "fixture"
    shutil.copyfile(base / "train/good/000.png", base / "train/good/020.png")
    with pytest.raises(ValueError, match="reference/calibration/tuning leakage"):
        common.build_manifest(prepared_dataset)


def test_missing_mask_rejected(prepared_dataset):
    (prepared_dataset / "fixture/ground_truth/bad/image.png").unlink()
    with pytest.raises(FileNotFoundError):
        common.build_manifest(prepared_dataset)
