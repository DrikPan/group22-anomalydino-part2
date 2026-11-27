import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from cvad.common import ROOT, prepare_rgb
from cvad.metrics import exact_pixel_auc
from cvad.template import image_score

sys.path.insert(0, str(ROOT / "external/AnomalyDINO"))
from src.backbones import DINOv2Wrapper
from src.post_eval import mean_top1p


@pytest.mark.parametrize("shape", [(501, 763), (780, 500), (448, 448)])
def test_preprocessing_exactly_matches_upstream_spatial_transform(shape):
    rng = np.random.default_rng(10)
    image = rng.integers(0, 256, size=(*shape, 3), dtype=np.uint8)
    # Construct wrapper without downloading/initializing the model.
    wrapper = object.__new__(DINOv2Wrapper)
    wrapper.smaller_edge_size, wrapper.patch_size = 448, 14
    wrapper.transform = wrapper._dino_transform()
    tensor, grid = wrapper.prepare_image(image)
    normalized = (prepare_rgb(image)-np.array([.485, .456, .406], dtype=np.float32))/np.array([.229, .224, .225], dtype=np.float32)
    np.testing.assert_allclose(tensor.numpy(), normalized.transpose(2, 0, 1), atol=1e-6)
    assert grid == (normalized.shape[0]//14, normalized.shape[1]//14)


@pytest.mark.parametrize("size", [1, 99, 100, 1024, 1536])
def test_top_one_percent_agrees_with_official(size):
    values = np.random.default_rng(0).random(size)
    assert image_score(values) == pytest.approx(mean_top1p(values), abs=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gpu_pixel_auc_equals_cpu_and_sklearn(dtype):
    rng = np.random.default_rng(73)
    masks = [np.zeros((25, 32), dtype=bool), rng.random((25, 32)) > .85]
    maps = [rng.integers(0, 9, size=m.shape).astype(dtype) for m in masks]
    factory = lambda: iter(zip(masks, maps))
    assert exact_pixel_auc(factory, device="cuda") == pytest.approx(exact_pixel_auc(factory), abs=1e-12)
