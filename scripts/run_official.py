"""Unmodified official inference, with local weights and leakage-free data view.

No custom scoring, feature fusion, masking changes, or upstream source edits.
The local wrapper changes only model loading (same checkpoint state dict).
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "external/AnomalyDINO"))
from cvad.common import DATA, PROTOCOL, load_manifest, write_json, sha256
from cvad.metrics import exact_pixel_auc, image_auc
from src.backbones import DINOv2Wrapper
from src.detection import run_anomaly_detection
from src.utils import dists2map, limit_cpu_threads

_opencv_imread = cv2.imread


def _imread_unicode(path, flags=cv2.IMREAD_COLOR):
    if not str(path).isascii() and Path(path).is_file():
        # OpenCV's Windows filename handling fails for the Chinese workspace
        # path; imdecode reads exactly the same image bytes.
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    return _opencv_imread(path, flags)


cv2.imread = _imread_unicode


class LocalDINO(DINOv2Wrapper):
    def load_model(self):
        model = torch.hub.load(str(ROOT / "external/dinov2"), self.model_name, source="local", pretrained=False)
        model.load_state_dict(torch.load(ROOT / "data/weights/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True), strict=True)
        model.eval()
        self.patch_size = model.patch_size
        self.transform = self._dino_transform()
        return model.to(self.device)


def data_view(manifest):
    # Same filesystem, hardlinks require no extra disk copy or admin privileges.
    view = ROOT / "data/VisA_reference_view"
    for category, info in manifest["categories"].items():
        excluded = {Path(p).name for p in info["calibration"]}
        source = DATA / category
        for path in source.rglob("*"):
            if not path.is_file() or (path.parent == source / "train/good" and path.name in excluded):
                continue
            target = view / path.relative_to(DATA)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    os.link(path, target)
                except PermissionError:
                    # Some Windows filesystems deny hardlinks; preserve the
                    # same bytes and reference selection with an ordinary copy.
                    shutil.copy2(path, target)
        actual = sorted(p.name for p in (view / category / "train/good").iterdir())
        expected = sorted(p.name for p in (source / "train/good").iterdir() if p.name not in excluded)
        if actual != expected:
            raise ValueError("Reference view contains unexpected/missing files")
        for shot in PROTOCOL["shots"]:
            for seed in PROTOCOL["seeds"]:
                assert actual[seed*shot:(seed+1)*shot] == [Path(p).name for p in info["references"][f"{shot}:{seed}"]]
    return view


def pairs(info, directory, seed, category):
    for item in info["test"]:
        image_path = Path(item["image"])
        path = directory / f"anomaly_maps/seed={seed}" / image_path.with_suffix(".npy")
        distances = np.load(path)
        amap = dists2map(distances, item["shape"])
        mask = np.array(Image.open(DATA / item["mask"])) != 0 if item["mask"] else np.zeros(item["shape"], dtype=bool)
        yield mask, amap


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--categories", nargs="+", default=PROTOCOL["categories"])
    parser.add_argument("--shots", nargs="+", type=int, default=PROTOCOL["shots"])
    parser.add_argument("--seeds", nargs="+", type=int, default=PROTOCOL["seeds"])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu for a slower CPU reproduction")
    if args.device == "cpu":
        # The unchanged upstream routine synchronizes CUDA only for timing.
        # There are no CUDA kernels to synchronize during CPU inference.
        torch.cuda.synchronize = lambda: None
    manifest = load_manifest()
    view = data_view(manifest)
    limit_cpu_threads(args.cpu_threads)
    model = LocalDINO("dinov2_vits14", args.device, 448)
    for category in args.categories:
        info = manifest["categories"][category]
        tensor, _ = model.prepare_image(str(DATA / info["references"]["1:0"][0]))
        for _ in range(25):
            model.extract_features(tensor)
        for shot in args.shots:
            for seed in args.seeds:
                directory = ROOT / f"artifacts/anomalydino/{shot}shot/seed{seed}/{category}"
                result_path = directory / "metrics.json"
                if result_path.exists():
                    continue
                directory.mkdir(exist_ok=True, parents=True)
                np.random.seed(seed)
                torch.manual_seed(seed)
                if args.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                scores, setup_time, times = run_anomaly_detection(model, category, str(view), shot,
                    {category: ["bad"]}, str(directory), save_examples=False, masking=True, mask_ref_images=False,
                    rotation=True, knn_metric="L2_normalized", knn_neighbors=1, faiss_on_cpu=True,
                    seed=seed, save_patch_dists=True, save_tiffs=False)
                peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else 0
                records = [{"item": item, "score": float(scores["/".join(Path(item["image"]).parts[-2:])]),
                            "seconds": times["/".join(Path(item["image"]).parts[-2:])]}
                           for item in info["test"]]
                write_json(directory / "predictions.json", records)
                print(f"INFERRED official {category} shots={shot} seed={seed}; exact pixel evaluation", flush=True)
                result = {"method": "anomalydino", "category": category, "shot": shot, "seed": seed,
                          "image_auroc": image_auc([r["item"]["label"] for r in records], [r["score"] for r in records]),
                          "pixel_auroc": exact_pixel_auc(lambda: pairs(info, directory, seed, category), device=args.device if args.device == "cuda" else None),
                          "mean_seconds": float(np.mean(list(times.values()))), "setup_seconds": setup_time,
                          "peak_gpu_allocated_bytes": peak, "device": f"{args.device} feature extraction + FAISS CPU",
                          "feature_extraction_included": True, "disk_io_included": True,
                          "timing_scope": "upstream: load+features+PCA+NN; excludes map upsampling and score aggregation",
                          "references": info["references"][f"{shot}:{seed}"], "manifest_sha256": sha256(ROOT / "artifacts/manifest.json"),
                          "config": {"backbone": "dinov2_vits14", "resolution": 448, "preprocess": "agnostic", "k": 1},
                          "pixel_resolution": "original image/mask via upstream dists2map"}
                write_json(result_path, result)
                print(json.dumps({key: result[key] for key in ["category", "shot", "seed", "image_auroc", "pixel_auroc", "mean_seconds"]}), flush=True)
