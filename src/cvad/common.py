import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = json.loads((ROOT / "configs/protocol.json").read_text())
DATA = ROOT / "data/VisA_pytorch/1cls"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_rgb(path):
    with Image.open(path) as img:
        return np.array(img.convert("RGB"))


def prepare_rgb(image, resolution=448):
    from torchvision.transforms import InterpolationMode, Resize
    # Exactly the upstream spatial transform: PIL bicubic shorter-edge resize,
    # antialias, followed by bottom/right truncation to a multiple of 14.
    resized = np.array(Resize(resolution, interpolation=InterpolationMode.BICUBIC, antialias=True)(Image.fromarray(image)))
    h, w = resized.shape[:2]
    return resized[:h - h % 14, :w - w % 14].astype(np.float32) / 255.0


def rotate(image, angle):
    center = tuple(np.array(image.shape[1::-1]) / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, image.shape[1::-1], flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT)


def build_manifest(data=DATA):
    result = {"protocol": PROTOCOL, "selection": "sorted_noncalibration[seed*shot:(seed+1)*shot]", "categories": {}}
    for category in PROTOCOL["categories"]:
        base = data / category
        normals = sorted(p for p in (base / "train/good").iterdir() if p.suffix.lower() in EXTS)
        calibration = normals[:20]
        candidates = normals[20:]
        if len(calibration) != 20 or len(candidates) < 40:
            raise ValueError(f"Insufficient normal training images: {category}")
        refs = {f"{shot}:{seed}": [p.relative_to(data).as_posix() for p in candidates[seed*shot:(seed+1)*shot]]
                for shot in PROTOCOL["shots"] for seed in PROTOCOL["seeds"]}
        # Tuning inputs are normal TRAIN files disjoint from every reference
        # selection and from calibration; never added to the template/memory bank.
        tuning = candidates[24:28]
        tests = []
        for kind in ["good", "bad"]:
            for path in sorted((base / "test" / kind).iterdir()):
                if path.suffix.lower() not in EXTS:
                    continue
                mask = base / "ground_truth/bad" / (path.stem + ".png") if kind == "bad" else None
                if mask is not None and not mask.is_file():
                    raise FileNotFoundError(mask)
                with Image.open(path) as img:
                    shape = [img.height, img.width]
                if mask:
                    with Image.open(mask) as img:
                        if [img.height, img.width] != shape:
                            raise ValueError(f"Mask shape mismatch: {mask}")
                        if not np.any(np.array(img)):
                            raise ValueError(f"Empty anomalous mask: {mask}")
                tests.append({"image": path.relative_to(data).as_posix(), "mask": mask.relative_to(data).as_posix() if mask else None,
                              "label": int(kind == "bad"), "shape": shape, "sha256": sha256(path),
                              "mask_sha256": sha256(mask) if mask else None})
        cal = [p.relative_to(data).as_posix() for p in calibration]
        tune = [p.relative_to(data).as_posix() for p in tuning]
        all_refs = set(sum(refs.values(), []))
        assert not (all_refs & set(cal) or all_refs & set(tune) or set(cal) & set(tune))
        cal_hashes = {sha256(data / p) for p in cal}
        ref_hashes = {sha256(data / p) for p in all_refs}
        tuning_hashes = {sha256(data / p) for p in tune}
        if cal_hashes & ref_hashes or cal_hashes & tuning_hashes or ref_hashes & tuning_hashes:
            raise ValueError(f"Content-identical reference/calibration/tuning leakage: {category}")
        if len({t["label"] for t in tests}) != 2:
            raise ValueError(f"Both test classes required: {category}")
        train_hashes = {sha256(p) for p in normals}
        if train_hashes & {t["sha256"] for t in tests}:
            raise ValueError(f"Exact-content train/test leakage: {category}")
        result["categories"][category] = {"calibration": cal, "references": refs, "tuning": tune,
                                           "test": tests, "normal_train_count": len(normals)}
    return result


def load_manifest():
    return json.loads((ROOT / "artifacts/manifest.json").read_text(encoding="utf-8"))
