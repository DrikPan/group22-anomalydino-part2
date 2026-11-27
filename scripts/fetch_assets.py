"""Download primary-source assets, with restartable files and SHA256 provenance."""
import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPERS = [
    ("01_mvtec_ad", "https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf"),
    ("02_padim", "https://arxiv.org/pdf/2011.08785"),
    ("03_patchcore", "https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf"),
    ("04_draem", "https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf"),
    ("05_cutpaste", "https://openaccess.thecvf.com/content/CVPR2021/papers/Li_CutPaste_Self-Supervised_Learning_for_Anomaly_Detection_and_Localization_CVPR_2021_paper.pdf"),
    ("06_dinov2", "https://arxiv.org/pdf/2304.07193"),
    ("07_anomalyclip", "https://arxiv.org/pdf/2310.18961"),
    ("08_anomalydino", "https://arxiv.org/pdf/2405.14529"),
    ("09_efficientad", "https://arxiv.org/pdf/2303.14535"),
    ("10_mvtec_ad2", "https://arxiv.org/pdf/2503.21622"),
    ("11_visa", "https://arxiv.org/pdf/2207.14315"),
    ("12_sam", "https://arxiv.org/pdf/2304.02643"),
]


def download(url, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_suffix(dest.suffix + ".part")
        for attempt in range(4):
            try:
                offset = part.stat().st_size if part.exists() else 0
                headers = {"User-Agent": "CV-Term-Project/1.0"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90) as response:
                    append = response.status == 206 and offset > 0
                    total = int(response.headers.get("Content-Length", 0)) + (offset if append else 0)
                    size = offset if append else 0
                    last_report = time.monotonic()
                    with part.open("ab" if append else "wb") as out:
                        while block := response.read(1024 * 1024):
                            out.write(block)
                            size += len(block)
                            if time.monotonic() - last_report > 20:
                                print(f"{dest.name}: {size / 1e6:.1f}/{total / 1e6:.1f} MB", flush=True)
                                last_report = time.monotonic()
                    if total and size != total:
                        raise IOError(f"Incomplete transfer: {size}/{total}")
                part.replace(dest)
                break
            except Exception as exc:
                print(f"Attempt {attempt+1}: {url}: {exc}", flush=True)
                if attempt == 3:
                    raise
                time.sleep(2)
    digest = hashlib.file_digest(dest.open("rb"), "sha256").hexdigest()
    print(f"READY {dest.name} {dest.stat().st_size} bytes {digest}", flush=True)
    return {"url": url, "path": str(dest.relative_to(ROOT)), "bytes": dest.stat().st_size, "sha256": digest}


def paper(item):
    key, url = item
    record = download(url, ROOT / "papers/pdf" / (key + ".pdf"))
    text_path = ROOT / "papers/text" / (key + ".txt")
    text_path.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["pdftotext", "-layout", str(ROOT / record["path"]), str(text_path)], check=True)
    record["text_path"] = str(text_path.relative_to(ROOT))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("asset", choices=["papers", "visa", "weights"])
    args = parser.parse_args()
    if args.asset == "papers":
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(paper, PAPERS))
    elif args.asset == "visa":
        records = [download("https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar", ROOT / "data/VisA_20220922.tar")]
    else:
        records = [download("https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth", ROOT / "data/weights/dinov2_vits14_pretrain.pth")]
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / f"{args.asset}_provenance.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
