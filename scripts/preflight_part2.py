"""Check that the archived Part 1 protocol can be executed for Part 2.

This is read-only and uses only the Python standard library.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/VisA_pytorch/1cls"


def inspect(device="cuda"):
    protocol = json.loads((ROOT / "configs/protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "artifacts/manifest.json").read_text(encoding="utf-8"))
    errors = []
    if manifest["protocol"] != protocol:
        errors.append("manifest protocol differs from configs/protocol.json")
    for name in ("AnomalyDINO", "dinov2", "spot-diff"):
        if not (ROOT / "external" / name / ".git").exists():
            errors.append(f"missing upstream checkout: external/{name}")
    if not (ROOT / "data/weights/dinov2_vits14_pretrain.pth").is_file():
        errors.append("missing DINOv2 checkpoint: data/weights/dinov2_vits14_pretrain.pth")
    for package in ("torch", "torchvision", "cv2", "faiss", "numpy", "PIL"):
        if importlib.util.find_spec(package) is None:
            errors.append(f"missing Python dependency in current interpreter: {package}")
    if device == "cuda" and importlib.util.find_spec("torch") is not None:
        import torch
        if not torch.cuda.is_available():
            errors.append("CUDA unavailable: scripts/run_official.py requires a CUDA device")
    count = 0
    for category in protocol["categories"]:
        info = manifest["categories"][category]
        refs = info["references"]
        calibration = set(info["calibration"])
        tuning = set(info["tuning"])
        if len(calibration) != protocol["calibration_count"]:
            errors.append(f"{category}: wrong calibration count")
        for shot in protocol["shots"]:
            for seed in protocol["seeds"]:
                chosen = refs[f"{shot}:{seed}"]
                if len(chosen) != shot or len(set(chosen)) != shot or set(chosen) & (calibration | tuning):
                    errors.append(f"{category} {shot}-shot seed {seed}: invalid reference selection")
                count += 1
        paths = calibration | tuning | set().union(*map(set, refs.values()))
        paths |= {item["image"] for item in info["test"]}
        paths |= {item["mask"] for item in info["test"] if item["mask"]}
        missing = [p for p in paths if not (DATA / p).is_file()]
        if missing:
            errors.append(f"{category}: {len(missing)} missing images/masks (first: {sorted(missing)[0]})")
    return {"status": "READY" if not errors else "BLOCKED", "planned_runs": count,
            "completed_runs": len(list((ROOT / "artifacts/anomalydino").glob("*shot/seed*/*/metrics.json"))),
            "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    result = inspect(parser.parse_args().device)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    sys.exit(0 if result["status"] == "READY" else 1)
