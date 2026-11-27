import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cvad.metrics import exact_pixel_auc, image_auc, seed_summary
from cvad.template import image_score


@pytest.mark.parametrize("seed", range(8))
def test_pixel_auc_matches_sklearn_with_ties_and_normal_images(seed):
    rng = np.random.default_rng(seed)
    masks = [np.zeros((17, 19), dtype=np.uint8), (rng.random((17, 19)) > 0.9).astype(np.uint8)]
    maps = [rng.integers(0, 6, size=(17, 19)).astype(np.float32) for _ in masks]
    expected = roc_auc_score(np.concatenate([m.ravel() for m in masks]), np.concatenate([a.ravel() for a in maps]))
    assert exact_pixel_auc(lambda: iter(zip(masks, maps))) == pytest.approx(expected, abs=1e-12)


def test_known_rankings():
    assert image_auc([0, 0, 1, 1], [0, 1, 2, 3]) == 1
    assert image_auc([0, 0, 1, 1], [3, 2, 1, 0]) == 0
    assert image_auc([0, 0, 1, 1], [1, 1, 1, 1]) == 0.5


def test_reject_degenerate_and_nonfinite():
    with pytest.raises(ValueError):
        image_auc([0, 0], [1, 2])
    with pytest.raises(ValueError):
        image_auc([0, 1], [0, np.nan])
    with pytest.raises(ValueError):
        exact_pixel_auc(lambda: iter([(np.zeros((2, 2)), np.ones((2, 2)))]))


def test_macro_then_seed_std():
    matrix = np.array([[0, 0.5, 1]] * 6)
    result = seed_summary(matrix)
    assert result["mean"] == 0.5
    assert result["std"] == 0.5


def test_top_fraction_handles_small_maps():
    assert image_score(np.array([[0, 1], [2, 3]])) == 3
    assert image_score(np.array([[0, 1], [2, 3]]), 0.5) == 2.5
