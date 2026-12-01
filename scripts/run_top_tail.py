"""One predeclared Part 3 change: image score top 0.25% instead of top 1%.

Reuses Part 2's saved raw patch-distance maps. Backbone, references, geometry,
PCA masking, 1-NN retrieval, and native-resolution pixel maps are unchanged.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cvad.common import PROTOCOL, load_manifest, write_json
from cvad.experiments import read_json
from cvad.metrics import image_auc, seed_summary

CATEGORIES = PROTOCOL["categories"]
SHOTS = PROTOCOL["shots"]
SEEDS = PROTOCOL["seeds"]
FRACTION = 0.0025  # fixed before reading the Part 3 test outcomes


def top_mean(values: np.ndarray, fraction: float) -> float:
    flat = np.asarray(values).ravel()
    n = max(1, int(flat.size * fraction))
    # The upstream score uses floor(n * fraction), with max for n < 1/fraction.
    return float(np.mean(np.partition(flat, flat.size - n)[-n:]))


def run_one(directory: Path, info: dict, category: str, shot: int, seed: int) -> tuple[dict, list[dict]]:
    records = read_json(directory / "predictions.json")
    official = read_json(directory / "metrics.json")
    if (official["category"], official["shot"], official["seed"]) != (category, shot, seed):
        raise ValueError(f"Part 2 metadata mismatch: {directory}")
    if [record["item"] for record in records] != info["test"]:
        raise ValueError(f"Part 2 test list does not match the manifest: {directory}")
    if official["references"] != info["references"][f"{shot}:{seed}"]:
        raise ValueError(f"Part 2 references do not match the manifest: {directory}")
    labels, baseline, improved, rows = [], [], [], []
    for record in records:
        item = record["item"]
        path = directory / "anomaly_maps" / f"seed={seed}" / Path(item["image"]).with_suffix(".npy")
        distances = np.load(path, allow_pickle=False)
        if distances.ndim != 2 or not distances.size or not np.isfinite(distances).all():
            raise ValueError(f"Invalid saved patch distances: {path}")
        original = top_mean(distances, 0.01)
        if abs(original - record["score"]) > 1e-12:
            raise ValueError(f"Part 2 score not reproduced: {path}: {original} vs {record['score']}")
        changed = top_mean(distances, FRACTION)
        labels.append(int(item["label"]))
        baseline.append(original)
        improved.append(changed)
        rows.append({"category": category, "shot": shot, "seed": seed,
                     "image": item["image"], "label": item["label"],
                     "part2_score": original, "part3_score": changed})
    base_auc = image_auc(labels, baseline)
    if abs(base_auc - official["image_auroc"]) > 1e-12:
        raise ValueError(f"Part 2 AUROC not reproduced: {directory}")
    changed_auc = image_auc(labels, improved)
    result = {"category": category, "shot": shot, "seed": seed,
              "n_test": len(rows),
              "part2_image_auroc": base_auc,
              "part3_image_auroc": changed_auc,
              "image_auroc_delta": changed_auc - base_auc,
              "part2_pixel_auroc": official["pixel_auroc"],
              "part3_pixel_auroc": official["pixel_auroc"],
              "pixel_auroc_note": "exactly unchanged: same raw patch distances and native-resolution map"}
    return result, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part2-runs", type=Path, default=ROOT / "artifacts/anomalydino")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/part3_reproduction/scoring")
    args = parser.parse_args()
    output = args.output
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    manifest = load_manifest()
    results, images = [], []
    for shot in SHOTS:
        for seed in SEEDS:
            for category in CATEGORIES:
                directory = args.part2_runs / f"{shot}shot/seed{seed}/{category}"
                result, rows = run_one(directory, manifest["categories"][category], category, shot, seed)
                results.append(result)
                images.extend(rows)
                print(f"{len(results):02d}/72 {category} {shot}-shot seed{seed}: "
                      f"{result['part2_image_auroc']:.4f} -> {result['part3_image_auroc']:.4f}", flush=True)
    if len(results) != 72 or len(images) != 12 * 960:
        raise ValueError("Incomplete matrix")
    output.mkdir(parents=True)
    with (output / "paired_runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (output / "image_scores.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(images[0]))
        writer.writeheader()
        writer.writerows(images)
    summary = {"status": "COMPLETE", "method": "AnomalyDINO top-0.25%-patch image score",
               "change": "replace only top-1% mean image aggregation with top-0.25% mean",
               "motivation": "tiny cashew defect missed at the Part 2 8-shot/seed-0 demo threshold",
               "shots": list(SHOTS), "seeds": list(SEEDS), "categories": list(CATEGORIES),
               "runs": len(results), "test_image_evaluations": len(images),
               "pixel_auroc": "identical by construction; native-resolution maps are unchanged",
               "macro": {}}
    for shot in SHOTS:
        subset = [r for r in results if r["shot"] == shot]
        block = {}
        for key in ("part2_image_auroc", "part3_image_auroc", "part2_pixel_auroc"):
            block[key] = seed_summary([[next(r[key] for r in subset if r["category"] == category and r["seed"] == seed)
                                        for seed in SEEDS] for category in CATEGORIES])
        block["image_auroc_delta"] = block["part3_image_auroc"]["mean"] - block["part2_image_auroc"]["mean"]
        summary["macro"][str(shot)] = block
    write_json(output / "summary.json", summary)
    print(f"COMPLETE: {output}", flush=True)


if __name__ == "__main__":
    main()
