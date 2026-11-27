"""Audit completed Part 2 runs and compare them with the frozen Part 1 CSV."""
import ast
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cvad.metrics import image_auc, seed_summary


def main():
    manifest = json.loads((ROOT / "artifacts/manifest.json").read_text(encoding="utf-8"))
    protocol = manifest["protocol"]
    baseline = {}
    with (ROOT / "reference/part1_seed_results.csv").open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            baseline[(row["category"], int(row["shot"]), int(row["seed"]))] = row
    rows = []
    for shot in protocol["shots"]:
        for seed in protocol["seeds"]:
            for category in protocol["categories"]:
                directory = ROOT / f"artifacts/anomalydino/{shot}shot/seed{seed}/{category}"
                if not (directory / "metrics.json").exists():
                    continue
                metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                records = json.loads((directory / "predictions.json").read_text(encoding="utf-8"))
                info = manifest["categories"][category]
                expected_refs = info["references"][f"{shot}:{seed}"]
                key = (category, shot, seed)
                assert metrics["references"] == expected_refs
                assert ast.literal_eval(baseline[key]["references"]) == expected_refs
                assert (metrics["category"], metrics["shot"], metrics["seed"]) == key
                assert len(records) == len(info["test"])
                assert [r["item"] for r in records] == info["test"]
                scores = np.asarray([r["score"] for r in records], dtype=float)
                assert np.isfinite(scores).all()
                assert abs(image_auc([r["label"] for r in info["test"]], scores)
                           - metrics["image_auroc"]) < 1e-12
                assert 0 <= metrics["pixel_auroc"] <= 1 and np.isfinite(metrics["pixel_auroc"])
                for item in info["test"]:
                    path = directory / f"anomaly_maps/seed={seed}" / Path(item["image"]).with_suffix(".npy")
                    amap = np.load(path, mmap_mode="r", allow_pickle=False)
                    assert amap.ndim == 2 and amap.size > 0 and np.issubdtype(amap.dtype, np.floating)
                rows.append({"category": category, "shot": shot, "seed": seed,
                             "part1_image_auroc": float(baseline[key]["image_auroc"]),
                             "part2_image_auroc": metrics["image_auroc"],
                             "image_delta": metrics["image_auroc"] - float(baseline[key]["image_auroc"]),
                             "part1_pixel_auroc": float(baseline[key]["pixel_auroc"]),
                             "part2_pixel_auroc": metrics["pixel_auroc"],
                             "pixel_delta": metrics["pixel_auroc"] - float(baseline[key]["pixel_auroc"])})
    out = ROOT / "artifacts/part2_paired_results.csv"
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["category", "shot", "seed", "part1_image_auroc",
            "part2_image_auroc", "image_delta", "part1_pixel_auroc", "part2_pixel_auroc", "pixel_delta"])
        writer.writeheader()
        writer.writerows(rows)
    macro = {}
    per_category = {}
    for shot in protocol["shots"]:
        selected = [r for r in rows if r["shot"] == shot]
        per_category[str(shot)] = {}
        for category in protocol["categories"]:
            cat = [r for r in selected if r["category"] == category]
            if len(cat) == len(protocol["seeds"]):
                per_category[str(shot)][category] = {metric: {
                    "mean": float(np.mean([r[metric] for r in cat])),
                    "std": float(np.std([r[metric] for r in cat], ddof=1))}
                    for metric in ("part1_image_auroc", "part2_image_auroc",
                                   "part1_pixel_auroc", "part2_pixel_auroc")}
        if len(selected) == len(protocol["categories"]) * len(protocol["seeds"]):
            macro[str(shot)] = {metric: seed_summary([[next(r[metric] for r in selected
                if r["category"] == category and r["seed"] == seed) for seed in protocol["seeds"]]
                for category in protocol["categories"]]) for metric in
                ("part1_image_auroc", "part2_image_auroc", "part1_pixel_auroc", "part2_pixel_auroc")}
    summary = {"status": "COMPLETE" if len(rows) == 72 else "IN_PROGRESS", "verified_runs": len(rows),
               "planned_runs": 72, "macro": macro, "per_category": per_category,
               "pixel_auroc_check": "stored values checked for range; exact rank count not rerun"}
    (ROOT / "artifacts/part2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
