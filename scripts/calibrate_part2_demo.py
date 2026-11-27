"""Calibrate a fixed 8-shot seed-0 demo using only reserved normal images."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "external/AnomalyDINO")]
from cvad.common import DATA, load_manifest, load_rgb, sha256, write_json
from run_official import LocalDINO
from benchmark import DinoPredictor
from src.utils import limit_cpu_threads


def main():
    limit_cpu_threads(4)
    manifest = load_manifest()
    wrapper = LocalDINO("dinov2_vits14", "cpu", 448)
    result = {"method": "anomalydino", "shot": 8, "seed": 0, "quantile": .95,
              "manifest_sha256": sha256(ROOT / "artifacts/manifest.json"), "categories": {}}
    for category, info in manifest["categories"].items():
        refs = info["references"]["8:0"]
        calibration = info["calibration"]
        assert len(refs) == 8 and len(calibration) == 20
        assert not set(refs) & set(calibration)
        predictor = DinoPredictor(wrapper, [DATA / path for path in refs])
        saved = json.loads((ROOT / f"artifacts/anomalydino/8shot/seed0/{category}/predictions.json").read_text())
        np.random.seed(0)
        check_score = predictor.predict(load_rgb(DATA / saved[0]["item"]["image"]))[0]
        error = abs(check_score - saved[0]["score"])
        if error > 1e-6:
            raise ValueError(f"Official score mismatch for {category}: {error}")
        scores = []
        for path in calibration:
            np.random.seed(0)
            scores.append(predictor.predict(load_rgb(DATA / path))[0])
        threshold = float(np.quantile(scores, .95, method="linear"))
        result["categories"][category] = {"references": refs, "calibration_files": calibration,
            "calibration_scores": scores, "threshold": threshold, "official_score_check_error": error}
        print(f"{category}: threshold={threshold:.6f}, official delta={error:.2g}", flush=True)
    write_json(ROOT / "artifacts/part2_demo_calibration.json", result)


if __name__ == "__main__":
    main()
