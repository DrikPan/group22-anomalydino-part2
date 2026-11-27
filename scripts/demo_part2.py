"""Run the calibrated 8-shot AnomalyDINO demo on one product image."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "external/AnomalyDINO")]
from cvad.common import DATA, load_rgb, sha256, write_json
from run_official import LocalDINO
from benchmark import DinoPredictor
from src.utils import limit_cpu_threads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    calibration = json.loads((ROOT / "artifacts/part2_demo_calibration.json").read_text())
    if calibration["manifest_sha256"] != sha256(ROOT / "artifacts/manifest.json"):
        parser.error("Calibration manifest does not match current data")
    if args.category not in calibration["categories"]:
        parser.error("Unknown category")
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    limit_cpu_threads(4)
    info = calibration["categories"][args.category]
    predictor = DinoPredictor(LocalDINO("dinov2_vits14", args.device, 448), [DATA / p for p in info["references"]])
    raw = load_rgb(args.image)
    np.random.seed(0)
    score, amap, _ = predictor.predict(raw)
    decision = "NG" if score > info["threshold"] else "OK"
    heat = cv2.cvtColor(cv2.applyColorMap(np.clip(amap / .6 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    overlay = np.clip(raw.astype(float) * .55 + heat.astype(float) * .45, 0, 255).astype(np.uint8)
    canvas = Image.new("RGB", (1080, 320), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    for index, (label, array) in enumerate((("Input", raw), ("Heatmap", heat), ("Overlay", overlay))):
        canvas.paste(ImageOps.pad(Image.fromarray(array), (360, 260), method=Image.Resampling.LANCZOS, color="white"), (index * 360, 45))
        draw.text((index * 360 + 8, 10), label, fill="black", font=font)
    draw.text((8, 304), f"{args.category} | score {score:.5f} | threshold {info['threshold']:.5f} | {decision}", fill="black", font=font)
    args.output.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output / "comparison.png")
    write_json(args.output / "result.json", {"category": args.category, "input": str(args.image.resolve()),
        "score": score, "threshold": info["threshold"], "decision": decision,
        "heatmap_scale_display_only": [0, .6], "shot": 8, "seed": 0,
        "references": info["references"], "device": args.device})
    print(json.dumps({"score": score, "threshold": info["threshold"], "decision": decision,
                      "comparison": str(args.output / "comparison.png")}, indent=2))


if __name__ == "__main__":
    main()
