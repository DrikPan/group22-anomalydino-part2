"""Common-scope timing on calibration-only inputs; independent of test labels."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from cvad.common import DATA, load_manifest, load_rgb, write_json, rotate
from cvad.template import TemplateBaseline
from cvad.experiments import result_context, new_check_directory


class DinoPredictor:
    def __init__(self, wrapper, paths):
        import faiss
        self.faiss = faiss
        self.wrapper = wrapper
        features = []
        for path in paths:
            for angle in range(0, 360, 45):
                tensor, _ = wrapper.prepare_image(rotate(load_rgb(path), angle))
                features.append(wrapper.extract_features(tensor))
        features = np.concatenate(features).astype(np.float32)
        faiss.normalize_L2(features)
        self.index = faiss.IndexFlatL2(features.shape[1])
        self.index.add(features)

    def predict(self, raw):
        from src.utils import dists2map
        from src.post_eval import mean_top1p
        tensor, grid = self.wrapper.prepare_image(raw)
        features = self.wrapper.extract_features(tensor)
        mask = self.wrapper.compute_background_mask(features, grid, threshold=10, masking_type=True)
        query = np.ascontiguousarray(features[mask])
        self.faiss.normalize_L2(query)
        distances, _ = self.index.search(query, 1)
        output = np.zeros_like(mask, dtype=float)
        output[mask] = distances.squeeze()/2
        amap = dists2map(output.reshape(grid), raw.shape)
        return float(mean_top1p(output.flatten())), amap, output.reshape(grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=["template", "anomalydino"], default=["template"])
    parser.add_argument("--experiment-id")
    parser.add_argument("--categories", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Explicitly run inference/timing")
    mode.add_argument("--dry-run", action="store_true", help="Plan only (default)")
    args = parser.parse_args()
    manifest = load_manifest()
    _, config, config_hash, manifest_hash, fingerprint = result_context(args.experiment_id)
    categories = args.categories or list(manifest["categories"])
    if not set(categories) <= set(manifest["categories"]):
        parser.error("Unknown category")
    if not args.execute:
        print(json.dumps({"mode": "PLAN_ONLY", "methods": args.methods, "categories": categories,
                          "inference": False, "output_written": False}))
        return
    # Official-model dependencies and CUDA are only used after explicit selection.
    wrapper = None
    if "anomalydino" in args.methods:
        import torch
        from run_official import LocalDINO
        from src.utils import limit_cpu_threads
        limit_cpu_threads(4)
        wrapper = LocalDINO("dinov2_vits14", "cuda", 448)
    cv2.setNumThreads(4)
    from threadpoolctl import threadpool_limits
    thread_limits = threadpool_limits(limits=4)
    report = {"scope": "disk RGB load + geometry + model/features + NN/matching + scoring + native-resolution heatmap; excludes bank setup and output saving",
              "batch_size": 1, "threads": 4, "inputs": "20 calibration-only normal images/category", "shot": 8, "seed": 0,
              "gpu": torch.cuda.get_device_name() if wrapper else None, "models": {},
              "config_sha256": config_hash, "manifest_sha256": manifest_hash,
              "experiment_sha256": fingerprint, "part2_executed": wrapper is not None}
    for category in categories:
        info = manifest["categories"][category]
        refs = [DATA / path for path in info["references"]["8:0"]]
        models = {}
        if "template" in args.methods:
            models["template"] = TemplateBaseline(refs, **config)
        if wrapper:
            models["anomalydino"] = DinoPredictor(wrapper, refs)
        for name, model in models.items():
            for _ in range(5):
                model.predict(load_rgb(refs[0]))
            times = []
            if name == "anomalydino":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            for path in info["calibration"]:
                np.random.seed(0)
                if name == "anomalydino":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                raw = load_rgb(DATA / path)
                score, amap, _ = model.predict(raw)
                if name == "template":
                    amap = cv2.resize(amap, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)
                if name == "anomalydino":
                    torch.cuda.synchronize()
                times.append(time.perf_counter()-start)
            report["models"][f"{name}:{category}"] = {"mean_seconds": float(np.mean(times)), "median_seconds": float(np.median(times)),
                "all_seconds": times, "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated() if name != "template" else 0,
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved() if name != "template" else 0}
            print(f"BENCH {name} {category}: {np.mean(times):.4f}s", flush=True)
    thread_limits.restore_original_limits()
    output = new_check_directory("benchmark") / "benchmark.json"
    write_json(output, report)
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
