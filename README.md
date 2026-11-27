# Group 22 · AnomalyDINO reproduction on VisA

Zhiling Zhang and Junyu Pan · AIAA 3201 Computer Vision course project

We reproduce official AnomalyDINO using frozen DINOv2 ViT-S/14, 448-pixel agnostic preprocessing and FAISS CPU 1-nearest-neighbor search. We use the official VisA 1cls split in six categories, four reference budgets (1/2/4/8 shots) and three deterministic reference blocks (0/1/2), for 72 runs. The RGB template baseline uses the same reference filenames and spatial preprocessing. The first 20 sorted normal training files in each category are reserved for calibration and excluded from reference selection.

## Results

Eight-shot six-category macro averages across three reference blocks.

| Method | Image AUROC | Pixel AUROC |
|---|---:|---:|
| RGB template difference | 61.00% | 76.53% |
| AnomalyDINO | 96.62% | 98.21% |

See the [paired run table](artifacts/part2_paired_results.csv), [per-category and shot summaries](artifacts/part2_summary.json), and [reference manifest](artifacts/reference_manifest.json). Pixel AUROC includes normal images with all-zero masks and uses the original mask resolution. Reported SD is the sample SD across the three reference blocks.

The RTX 4060 Laptop GPU measurement averages 1.047 s/image for AnomalyDINO, with peak PyTorch allocated/reserved memory of 120.48/152.00 MiB. The template baseline averaged 0.313 s/image on the CPU of the same machine. Both methods used the same 120 calibration images, 8-shot/seed 0, batch size 1, and timed image loading through native-resolution heatmap generation. Reference-bank construction and output saving are outside the measured interval. Feature extraction uses CUDA and FAISS search uses CPU. See the [raw CUDA-machine benchmark](artifacts/part2_cuda_benchmark.json) and [earlier CPU-only benchmark](artifacts/part2_common_benchmark.json).

## Setup on Windows x64

Use Git and Python 3.11. The submodules pin the official AnomalyDINO, DINOv2, and VisA preparation code. The archive download is about 1.9 GB, and preparation uses additional local disk space.

~~~powershell
git clone --recurse-submodules https://github.com/DrikPan/group22-anomalydino-part2.git
cd group22-anomalydino-part2
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
& $python -m pip install -r requirements.txt
& $python scripts/fetch_assets.py weights
& $python scripts/fetch_assets.py visa
& $python scripts/prepare_data.py
~~~

For a CPU-only environment, use the same PyTorch and torchvision versions with the index URL ending in `/whl/cpu`. Use `--device cpu` in the commands below. The supplied weight and dataset hashes are recorded under [artifacts](artifacts). AnomalyDINO uses a frozen pretrained checkpoint and a normal-reference bank, so there is no task-specific training step.

## Evaluate

~~~powershell
& $python scripts/preflight_part2.py --device cuda
# Run one category/shot/block first.
& $python scripts/run_official.py --device cuda --categories candle --shots 1 --seeds 0
# Complete the 72-run matrix. Completed groups are reused.
& $python scripts/run_official.py --device cuda
& $python scripts/report_part2.py
~~~

Raw patch-distance maps and predictions are written to `artifacts/anomalydino/`. The summary script validates the recorded test-image and reference lists, then pairs the results with the archived template baseline. If VisA is already prepared in `data/VisA_pytorch/1cls/`, run `scripts/audit_data.py` to verify membership and regenerate the manifest. The [Part 1 reference](reference/part1_manifest.json) preserves the exact filenames used by the comparison.

To reproduce the same-scope timing on a CUDA machine:

~~~powershell
& $python scripts/benchmark.py --methods template anomalydino --execute
~~~

## Demo and difficult examples

~~~powershell
& $python scripts/demo_part2.py --device cpu --category cashew --image data/VisA_pytorch/1cls/cashew/test/bad/000.JPG --output demo_output
~~~

The demo writes a continuous anomaly score, a calibrated OK/NG decision, and a heatmap overlay. The supplied score thresholds are the category-specific 95th percentiles of the 20 reserved normal scores at 8-shot, seed 0. To recompute them after running all six 8-shot, seed-0 groups on CPU, run `scripts/calibrate_part2_demo.py`.

![Five difficult VisA cases, showing input, ground-truth mask and AnomalyDINO overlay](artifacts/part2_qualitative/five_difficult_cases.png)

See [case IDs and analysis](artifacts/part2_qualitative/visual_review.md). The figure includes four false positives and one false negative.

## Attribution

- AnomalyDINO by Simon Damm et al. ([official source](https://github.com/dammsi/AnomalyDINO)).
- DINOv2 by Maxime Oquab et al. ([official source](https://github.com/facebookresearch/dinov2)).
- VisA by Yang Zou et al. ([official data preparation](https://github.com/amazon-science/spot-diff)). The case figure crops/displays VisA test images and masks alongside our model overlays. VisA imagery is available under [CC BY 4.0](licenses/VisA-CC-BY-4.0.txt); image identifiers are in [cases.json](artifacts/part2_qualitative/cases.json).
