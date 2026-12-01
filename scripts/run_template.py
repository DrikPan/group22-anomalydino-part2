"""Run the fixed Part 1 RGB baseline on the shared VisA reference protocol."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cvad.common import DATA, ROOT, PROTOCOL, load_manifest, load_rgb, write_json
from cvad.metrics import image_auc, exact_pixel_auc
from cvad.template import TemplateBaseline
from cvad.experiments import (build_identity, bind_experiment, experiment_path,
                              validate_completed, verify_test_bytes)


def pixel_pairs(records, directory):
    for record in records:
        item = record["item"]
        amap = np.load(directory / record["map"])
        height, width = item["shape"]
        amap = cv2.resize(amap, (width, height), interpolation=cv2.INTER_LINEAR)
        if item["mask"]:
            mask = np.array(Image.open(DATA / item["mask"])) != 0
        else:
            mask = np.zeros((height, width), dtype=bool)
        yield mask, amap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--categories", nargs="+", default=PROTOCOL["categories"])
    parser.add_argument("--shots", nargs="+", type=int, default=PROTOCOL["shots"])
    parser.add_argument("--seeds", nargs="+", type=int, default=PROTOCOL["seeds"])
    parser.add_argument("--config", default="configs/template_smoke.json")
    parser.add_argument("--experiment-id", default="rgb-reproduction-v1")
    parser.add_argument("--pixel-device", choices=["cpu", "cuda"], default="cpu",
                        help="Device for exact pixel AUROC; the template itself runs on CPU")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Explicitly enable new inference in a versioned directory")
    mode.add_argument("--dry-run", action="store_true", help="Check/plan only (the default)")
    args = parser.parse_args()
    config_path = ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    manifest = load_manifest()
    if any(c not in manifest["categories"] for c in args.categories):
        parser.error("Unknown category")
    if any(s not in PROTOCOL["shots"] for s in args.shots) or any(s not in PROTOCOL["seeds"] for s in args.seeds):
        parser.error("Use prescribed shot counts and reference blocks")
    output = experiment_path(args.experiment_id)
    identity = build_identity(config_path, ROOT / "artifacts/manifest.json")
    fingerprint = bind_experiment(output, identity, execute=False)
    pixel_device = None
    if args.execute:
        if args.pixel_device == "cuda":
            import torch
            if not torch.cuda.is_available():
                parser.error("CUDA is unavailable; use --pixel-device cpu")
            pixel_device = "cuda"
        for category in args.categories:
            verify_test_bytes(manifest["categories"][category], DATA)
        bind_experiment(output, identity, execute=True)
    runs = output / "runs"
    config_hash = identity["config_sha256"]
    manifest_hash = identity["manifest_sha256"]
    cv2.setNumThreads(4)
    for category in args.categories:
        info = manifest["categories"][category]
        for shot in args.shots:
            for seed in args.seeds:
                directory = runs / f"{shot}shot/seed{seed}/{category}"
                result_path = directory / "metrics.json"
                if result_path.exists():
                    validate_completed(directory, info, category, shot, seed, config_hash, manifest_hash, fingerprint)
                    print(f"VERIFIED existing {category} {shot}-shot block={seed}", flush=True)
                    continue
                if directory.exists():
                    raise ValueError(f"Incomplete run directory; preserve it and use a new experiment ID: {directory}")
                if not args.execute:
                    print(f"PLAN only: {directory}", flush=True)
                    continue
                directory.mkdir(parents=True)
                refs = info["references"][f"{shot}:{seed}"]
                start = time.perf_counter()
                model = TemplateBaseline([DATA / path for path in refs], **config)
                setup_time = time.perf_counter()-start
                calibration_scores = [model.predict(load_rgb(DATA / p))[0] for p in info["calibration"]]
                threshold = float(np.quantile(calibration_scores, 0.95, method="linear"))
                # Train-only warmup; excludes disk loading from measured inference.
                warmup = load_rgb(DATA / refs[0])
                for _ in range(3):
                    model.predict(warmup)
                records = []
                for index, item in enumerate(info["test"]):
                    raw = load_rgb(DATA / item["image"])
                    start = time.perf_counter()
                    score, amap, match = model.predict(raw)
                    elapsed = time.perf_counter()-start
                    filename = f"{index:04d}.npy"
                    np.save(directory / filename, amap)
                    records.append({"item": item, "score": score, "ng": score > threshold, "seconds": elapsed,
                                    "map": filename, "match": match})
                write_json(directory / "predictions.json", records)
                print(f"INFERRED template {category} shots={shot} seed={seed}; exact pixel evaluation", flush=True)
                result = {"method": "template", "category": category, "shot": shot, "seed": seed,
                          "image_auroc": image_auc([r["item"]["label"] for r in records], [r["score"] for r in records]),
                          "pixel_auroc": exact_pixel_auc(lambda: pixel_pairs(records, directory), device=pixel_device),
                          "mean_seconds": float(np.mean([r["seconds"] for r in records])), "peak_gpu_allocated_bytes": 0,
                          "device": "CPU", "pixel_metric_device": args.pixel_device,
                          "feature_extraction_included": True, "disk_io_included": False,
                          "pixel_resolution": "original image/mask", "input_resolution": "shorter edge 448, crop multiple of 14",
                          "calibration_scores": calibration_scores, "threshold": threshold, "setup_seconds": setup_time,
                          "references": refs, "config": config, "config_sha256": config_hash,
                          "manifest_sha256": manifest_hash,
                          "experiment_sha256": fingerprint}
                write_json(result_path, result)
                print(json.dumps({key: result[key] for key in ["category", "shot", "seed", "image_auroc", "pixel_auroc", "mean_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
