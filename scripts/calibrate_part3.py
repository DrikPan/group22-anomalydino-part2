"""Calibrate the fixed 8-shot/seed-0 Part 3 score on 20 train normals/category."""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "external/AnomalyDINO")]
from cvad.common import DATA, load_manifest, load_rgb, write_json
from cvad.experiments import read_json
from run_official import LocalDINO
from benchmark import DinoPredictor
from src.utils import limit_cpu_threads
from run_top_tail import CATEGORIES, FRACTION, top_mean


def rates(rows: list[dict], threshold: float, key: str) -> dict:
    normals = [r for r in rows if int(r["label"]) == 0]
    defects = [r for r in rows if int(r["label"]) == 1]
    fp = sum(float(r[key]) > threshold for r in normals)
    tp = sum(float(r[key]) > threshold for r in defects)
    return {"false_positives": fp, "normals": len(normals), "fpr": fp / len(normals),
            "true_positives": tp, "defects": len(defects), "tpr": tp / len(defects),
            "false_negatives": len(defects) - tp}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "artifacts/part3_reproduction/scoring/image_scores.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/part3_reproduction/calibration_and_errors.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output file: {args.output}")
    limit_cpu_threads(4)
    manifest = load_manifest()
    saved = read_json(ROOT / "artifacts/part2_demo_calibration.json")
    with args.scores.open(encoding="utf-8", newline="") as file:
        all_rows = list(csv.DictReader(file))
    cases = read_json(ROOT / "artifacts/part2_qualitative/cases.json")["cases"]
    model = LocalDINO("dinov2_vits14", "cpu", 448)
    result = {"status": "COMPLETE", "shot": 8, "seed": 0, "quantile": 0.95,
              "calibration": "same 20 reserved train normals per category; no test labels used",
              "method": "top-0.25%-patch mean", "categories": {}, "cases": []}
    for category in CATEGORIES:
        info = manifest["categories"][category]
        refs = info["references"]["8:0"]
        calibration = info["calibration"]
        prior = saved["categories"][category]
        if refs != prior["references"] or calibration != prior["calibration_files"]:
            raise ValueError(f"Reference/calibration mismatch: {category}")
        predictor = DinoPredictor(model, [DATA / path for path in refs])
        scores = []
        seconds = []
        baseline_errors = []
        for path, expected in zip(calibration, prior["calibration_scores"]):
            np.random.seed(0)
            start = time.perf_counter()
            original, _, distances = predictor.predict(load_rgb(DATA / path))
            seconds.append(time.perf_counter() - start)
            error = abs(original - expected)
            baseline_errors.append(error)
            if error > 1e-6:
                raise ValueError(f"Part 2 calibration mismatch: {path}: {original} vs {expected}")
            scores.append(top_mean(distances, FRACTION))
        threshold = float(np.quantile(scores, .95, method="linear"))
        rows = [r for r in all_rows if r["category"] == category and r["shot"] == "8" and r["seed"] == "0"]
        if [(r["image"], int(r["label"])) for r in rows] != [(item["image"], item["label"]) for item in info["test"]]:
            raise ValueError(f"Test scores do not match the manifest: {category}")
        original_rates = rates(rows, float(prior["threshold"]), "part2_score")
        improved_rates = rates(rows, threshold, "part3_score")
        result["categories"][category] = {"references": refs, "calibration_files": calibration,
            "part2_threshold": prior["threshold"], "part3_threshold": threshold,
            "part3_calibration_scores": scores, "part2_calibration_match_max_abs": max(baseline_errors),
            "mean_seconds_per_calibration_image": float(np.mean(seconds)),
            "part2_test_rates": original_rates, "part3_test_rates": improved_rates}
        print(f"{category}: threshold {prior['threshold']:.4f}->{threshold:.4f}; "
              f"FP {original_rates['false_positives']}->{improved_rates['false_positives']}; "
              f"FN {original_rates['false_negatives']}->{improved_rates['false_negatives']}", flush=True)
    for case in cases:
        category = case["category"]
        row = next(r for r in all_rows if r["category"] == category and r["shot"] == "8" and r["seed"] == "0"
                   and r["image"] == case["image"])
        threshold = result["categories"][category]["part3_threshold"]
        result["cases"].append({"image": case["image"], "label": case["label"],
                                "part2_score": float(row["part2_score"]), "part2_threshold": case["threshold"],
                                "part3_score": float(row["part3_score"]), "part3_threshold": threshold,
                                "part3_decision": "NG" if float(row["part3_score"]) > threshold else "OK"})
    write_json(args.output, result)
    print(f"COMPLETE: {args.output}")


if __name__ == "__main__":
    main()
