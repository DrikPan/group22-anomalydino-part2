"""Timed local CUDA comparison of the exact Part 2 and Part 3 scorers."""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / folder) for folder in ("src", "external/AnomalyDINO")]
    from run_top_tail import CATEGORIES, FRACTION, top_mean

    parser.add_argument("--categories", nargs="+", choices=CATEGORIES, default=CATEGORIES)
    parser.add_argument("--output", type=Path, default=root / "artifacts/part3_reproduction/cuda_benchmark.json")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Choose a new output file: {out}")

    from benchmark import DinoPredictor
    from cvad.common import DATA, load_manifest, load_rgb, sha256, write_json
    from run_official import LocalDINO
    from src import post_eval
    from src.utils import limit_cpu_threads

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was not detected")
    source_path = root / "artifacts/part2_cuda_benchmark.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    threads, shot, seed = source["threads"], source["shot"], source["seed"]
    assert (shot, seed, source["batch_size"], FRACTION) == (8, 0, 1, 0.0025)
    limit_cpu_threads(threads)
    torch.manual_seed(0)
    manifest = load_manifest()
    expected = json.loads((root / "artifacts/part2_demo_calibration.json").read_text(encoding="utf-8"))
    if sha256(root / "artifacts/manifest.json") != expected["manifest_sha256"]:
        raise ValueError("Unexpected manifest hash")
    wrapper = LocalDINO("dinov2_vits14", "cuda", 448)
    original = post_eval.mean_top1p

    def narrower(distances):
        return top_mean(distances, FRACTION)

    methods = {"part2_top_1_percent": original, "part3_top_0_25_percent": narrower}
    method_order = tuple(methods)
    report = {
        "status": "COMPLETE",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "threads": threads, "batch_size": 1, "shot": shot, "seed": seed, "short_edge": 448,
        "samples_per_category": 20,
        "warmup_calls_per_method_category": 5,
        "scope": source["scope"],
        "memory": "PyTorch allocated and reserved bytes, reset before each timed prediction after warming the common model and bank",
        "inputs": "Same 20 normal calibration files per category as the local Part 1/2 benchmark",
        "design": "Two end-to-end calls per image. Their order alternates. The exact same CUDA feature/CPU FAISS path executes with only the CPU image aggregation function replaced.",
        "source_part2_benchmark_sha256": sha256(source_path),
        "manifest_sha256": expected["manifest_sha256"],
        "weights_sha256": sha256(root / "data/weights/dinov2_vits14_pretrain.pth"),
        "score_source_sha256": sha256(Path(__file__).with_name("run_top_tail.py")),
        "categories": {},
    }

    for category in dict.fromkeys(args.categories):
        info = manifest["categories"][category]
        paths = info["calibration"]
        refs = info["references"][f"{shot}:{seed}"]
        archived_scores = expected["categories"][category]
        if len(paths) != 20 or refs != archived_scores["references"] or paths != archived_scores["calibration_files"]:
            raise ValueError(f"Inputs do not match the released benchmark for {category}")
        predictor = DinoPredictor(wrapper, [DATA / file for file in refs])
        warmup = load_rgb(DATA / refs[0])
        for scorer in methods.values():
            with patch.object(post_eval, "mean_top1p", scorer):
                for _ in range(5):
                    np.random.seed(0)
                    predictor.predict(warmup)
        torch.cuda.synchronize()

        rows = []
        max_reference_score_diff = 0
        for index, path in enumerate(paths):
            order = method_order if index % 2 == 0 else method_order[::-1]
            measured = {}
            outputs = {}
            for method in order:
                with patch.object(post_eval, "mean_top1p", methods[method]):
                    np.random.seed(0)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    score, heatmap, distances = predictor.predict(load_rgb(DATA / path))
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    measured[method] = {
                        "seconds": elapsed, "score": score,
                        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
                    }
                outputs[method] = distances, heatmap
                if not math.isfinite(score) or elapsed <= 0:
                    raise ValueError(f"Invalid prediction for {path}")

            original_map, original_heatmap = outputs[method_order[0]]
            revised_map, revised_heatmap = outputs[method_order[1]]
            if not np.array_equal(original_map, revised_map) or not np.array_equal(original_heatmap, revised_heatmap):
                raise ValueError(f"Changing the scorer altered the feature distances or heatmap for {path}")
            reference_score = archived_scores["calibration_scores"][index]
            max_reference_score_diff = max(
                max_reference_score_diff, abs(measured[method_order[0]]["score"] - reference_score)
            )
            computed_original = original(original_map.ravel())
            computed_revised = top_mean(original_map, FRACTION)
            if not math.isclose(measured[method_order[0]]["score"], computed_original, abs_tol=1e-12):
                raise ValueError(f"Part 2 score mismatch for {path}")
            if not math.isclose(measured[method_order[1]]["score"], computed_revised, abs_tol=1e-12):
                raise ValueError(f"Part 3 score mismatch for {path}")
            rows.append({"image": path, "order": list(order), **measured})

        measures = {}
        for method in method_order:
            measures[method] = {
                "mean_seconds": statistics.mean(row[method]["seconds"] for row in rows),
                "peak_gpu_allocated_bytes": max(row[method]["peak_gpu_allocated_bytes"] for row in rows),
                "peak_gpu_reserved_bytes": max(row[method]["peak_gpu_reserved_bytes"] for row in rows),
            }
        report["categories"][category] = {
            "references": refs, "measurements": rows, "methods": measures,
            "max_abs_score_difference_vs_archived_cpu": max_reference_score_diff,
        }
        print(f"{category}: {measures[method_order[0]]['mean_seconds']:.4f} vs "
              f"{measures[method_order[1]]['mean_seconds']:.4f} s/image", flush=True)

    report["num_pairs"] = sum(len(group["measurements"]) for group in report["categories"].values())
    report["aggregate"] = {
        method: {
            "mean_seconds": statistics.mean(group["methods"][method]["mean_seconds"] for group in report["categories"].values()),
            "peak_gpu_allocated_bytes": max(group["methods"][method]["peak_gpu_allocated_bytes"] for group in report["categories"].values()),
            "peak_gpu_reserved_bytes": max(group["methods"][method]["peak_gpu_reserved_bytes"] for group in report["categories"].values()),
        }
        for method in method_order
    }
    write_json(out, report)
    print(f"COMPLETE: {out}", flush=True)
    print(json.dumps(report["aggregate"]), flush=True)


if __name__ == "__main__":
    main()
