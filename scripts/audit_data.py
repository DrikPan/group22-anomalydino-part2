"""Re-audit an existing prepared dataset without re-copying the raw archive."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cvad.common import DATA, PROTOCOL, EXTS, build_manifest, write_json, sha256

if __name__ == "__main__":
    split = ROOT / "external/spot-diff/split_csv/1cls.csv"
    expected = set()
    with split.open(newline="") as file:
        reader = csv.reader(file)
        next(reader)
        for category, partition, label, image_path, mask_path in reader:
            if category in PROTOCOL["categories"]:
                expected.add(f"{category}/{partition}/{'good' if label == 'normal' else 'bad'}/{Path(image_path).name}")
    actual = {p.relative_to(DATA).as_posix() for category in PROTOCOL["categories"]
              for partition in ["train", "test"] for p in (DATA / category / partition).rglob("*")
              if p.is_file() and p.suffix.lower() in EXTS}
    if actual != expected:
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
    write_json(ROOT / "artifacts/data_audit.json", {"verdict": "PASS", "official_csv_sha256": sha256(split),
               "manifest_sha256": sha256(ROOT / "artifacts/manifest.json"), "prepared_images": len(actual)})
    print(f"PASS: {len(actual)} required prepared images exactly match official split CSV")
