"""Part 1 provenance and output isolation; no model or inference imports."""
import hashlib
import importlib.metadata
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from .common import ROOT, sha256, write_json

SOURCE_FILES = [
    "scripts/run_template.py", "src/cvad/experiments.py", "src/cvad/template.py",
    "src/cvad/common.py", "src/cvad/alignment.py", "src/cvad/metrics.py",
    "configs/protocol.json", "requirements-lock.txt",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def contained_path(base, name):
    base = Path(base).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base) or path == base:
        raise ValueError(f"Path must stay inside {base}: {name}")
    return path


def experiment_path(experiment_id, root=ROOT):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", experiment_id):
        raise ValueError("Experiment ID must contain only letters, digits, _ or - (1-64 chars)")
    return contained_path(Path(root) / "artifacts/part1_experiments", experiment_id)


def build_identity(config_path, manifest_path, root=ROOT):
    root = Path(root)
    manifest = read_json(manifest_path)
    runtime = {"python": sys.version}
    for name in ["numpy", "scipy", "Pillow", "opencv-python", "torch", "torchvision", "scikit-learn"]:
        try:
            runtime[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            runtime[name] = "not-installed"
    inputs = sorted({p for info in manifest["categories"].values()
                     for p in info["calibration"] + sum(info["references"].values(), [])})
    return {
        "schema_version": 1, "method": "template", "phase": "Part 1",
        "config": read_json(config_path), "config_sha256": sha256(config_path),
        "manifest_sha256": sha256(manifest_path),
        "source_sha256": {p: sha256(root / p) for p in SOURCE_FILES},
        "normal_input_sha256": {p: sha256(contained_path(root / "data/VisA_pytorch/1cls", p)) for p in inputs},
        "reference_selection": {c: i["references"] for c, i in manifest["categories"].items()},
        "runtime": runtime,
        "test_data_integrity": "manifest binds expected test hashes; verify bytes before new inference",
    }


def bind_experiment(directory, identity, execute=False):
    """Never adopt an unversioned/partial directory or rewrite a previous identity."""
    directory = Path(directory)
    path = directory / "identity.json"
    fingerprint = digest(identity)
    if path.exists():
        saved = read_json(path)
        if saved.get("fingerprint") != fingerprint or saved.get("identity") != identity:
            raise ValueError("Experiment identity changed; use a new --experiment-id")
    elif directory.exists():
        raise ValueError("Existing experiment directory has no identity; use a new --experiment-id")
    elif execute:
        directory.mkdir(parents=True, exist_ok=False)
        write_json(path, {"fingerprint": fingerprint, "identity": identity,
                          "created_at_utc": datetime.now(timezone.utc).isoformat()})
    return fingerprint


def verify_test_bytes(info, data):
    for item in info["test"]:
        for key, hash_key in [("image", "sha256"), ("mask", "mask_sha256")]:
            if item.get(key) and sha256(contained_path(data, item[key])) != item[hash_key]:
                raise ValueError(f"Test data changed: {item[key]}")


def validate_completed(directory, info, category, shot, seed, config_hash, manifest_hash,
                       fingerprint=None):
    directory = Path(directory)
    result = read_json(directory / "metrics.json")
    expected = {"method": "template", "category": category, "shot": shot, "seed": seed,
                "config_sha256": config_hash, "manifest_sha256": manifest_hash,
                "references": info["references"][f"{shot}:{seed}"]}
    if fingerprint is not None:
        expected["experiment_sha256"] = fingerprint
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"Saved result mismatch ({key}): {directory}")
    records = read_json(directory / "predictions.json")
    if [r["item"] for r in records] != info["test"]:
        raise ValueError(f"Saved prediction manifest mismatch: {directory}")
    if not all(contained_path(directory, r["map"]).is_file() for r in records):
        raise ValueError(f"Incomplete saved heatmaps: {directory}")
    return result, records


def verify_legacy_sources(root=ROOT):
    protocol = read_json(Path(root) / "artifacts/capsules_complete/protocol.json")
    for name, value in protocol["fixed_files"].items():
        if sha256(Path(root) / name) != value:
            raise ValueError(f"Historical baseline source/config changed: {name}")
    return protocol


def new_check_directory(kind, root=ROOT):
    from uuid import uuid4
    return Path(root) / "artifacts/part1_checks" / f"{kind}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid4().hex[:8]}"


def result_context(experiment_id=None):
    """Resolve archived or isolated results without initializing any predictor."""
    if experiment_id is None:
        protocol = verify_legacy_sources()
        return (ROOT / "artifacts/template", read_json(ROOT / "configs/template_smoke.json"),
                protocol["fixed_files"]["configs/template_smoke.json"],
                protocol["fixed_files"]["artifacts/manifest.json"], None)
    folder = experiment_path(experiment_id)
    saved = read_json(folder / "identity.json")
    identity = saved["identity"]
    if digest(identity) != saved["fingerprint"]:
        raise ValueError("Corrupt experiment identity")
    for name, value in identity["source_sha256"].items():
        if sha256(ROOT / name) != value:
            raise ValueError(f"Implementation changed since experiment: {name}")
    if sha256(ROOT / "artifacts/manifest.json") != identity["manifest_sha256"]:
        raise ValueError("Experiment dataset manifest changed")
    for name, value in identity["normal_input_sha256"].items():
        if sha256(contained_path(ROOT / "data/VisA_pytorch/1cls", name)) != value:
            raise ValueError(f"Experiment normal input changed: {name}")
    return folder / "runs", identity["config"], identity["config_sha256"], identity["manifest_sha256"], saved["fingerprint"]
