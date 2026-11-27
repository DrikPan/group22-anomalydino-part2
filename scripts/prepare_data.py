"""Extract official archive, invoke unmodified official 1cls preparation, audit."""
import json
import csv
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cvad.common import ROOT, DATA, PROTOCOL, build_manifest, write_json, sha256, EXTS

if __name__ == "__main__":
    destination = ROOT / "data/VisA"
    destination.mkdir(exist_ok=True)
    marker = destination / ".extracted"
    if not marker.exists():
        with tarfile.open(ROOT / "data/VisA_20220922.tar") as archive:
            # Reject paths leaving the destination and reject links/devices.
            for member in archive:
                target = (destination / member.name).resolve()
                if not target.is_relative_to(destination.resolve()) or not (member.isfile() or member.isdir()):
                    raise ValueError(f"Unsafe archive member: {member.name}")
                archive.extract(member, destination)
        marker.write_text("complete")
    split = ROOT / "external/spot-diff/split_csv/1cls.csv"
    subprocess.run([sys.executable, str(ROOT / "external/spot-diff/utils/prepare_data.py"),
                    "--split-type", "1cls", "--data-folder", str(destination),
                    "--save-folder", str(ROOT / "data/VisA_pytorch"), "--split-file", str(split)], check=True)
    expected = set()
    with split.open(newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for category, partition, label, image_path, mask_path in reader:
            if category in PROTOCOL["categories"]:
                expected.add(f"{category}/{partition}/{'good' if label == 'normal' else 'bad'}/{Path(image_path).name}")
    actual = {p.relative_to(DATA).as_posix() for category in PROTOCOL["categories"]
              for partition in ["train", "test"] for p in (DATA / category / partition).rglob("*")
              if p.is_file() and p.suffix.lower() in EXTS}
    if expected != actual:
        raise ValueError(f"Official CSV membership mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}")
    manifest = build_manifest()
    manifest["official_csv_sha256"] = sha256(split)
    archived_manifest = json.loads((ROOT / "reference/part1_manifest.json").read_text(encoding="utf-8"))
    manifest["brief_sha256"] = archived_manifest["brief_sha256"]
    write_json(ROOT / "artifacts/manifest.json", manifest)
    write_json(ROOT / "artifacts/reference_manifest.json", {
        "protocol": manifest["protocol"], "selection": manifest["selection"],
        "categories": {category: {key: value for key, value in info.items() if key != "test"}
                       for category, info in manifest["categories"].items()}})
    print(json.dumps({c: {"train": v["normal_train_count"], "test": len(v["test"]), "calibration": len(v["calibration"])}
                      for c, v in manifest["categories"].items()}, indent=2))
