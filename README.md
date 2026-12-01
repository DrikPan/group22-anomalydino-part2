# Group 22 · Few-shot anomaly detection on VisA

Zhiling Zhang and Junyu Pan · AIAA 3201 Computer Vision course project

We compare RGB template difference, official AnomalyDINO, and a controlled change to AnomalyDINO's image score. AnomalyDINO uses frozen DINOv2 ViT-S/14, 448-pixel agnostic preprocessing and FAISS CPU 1-nearest-neighbor search. The three methods share the official VisA 1cls split, six categories, four reference budgets (1/2/4/8 shots) and three deterministic reference blocks (0/1/2), for 72 settings. The first 20 sorted normal training files in each category are reserved for calibration and excluded from reference selection.

## Results

Eight-shot six-category macro averages across three reference blocks.

| Method | Image AUROC | Pixel AUROC |
|---|---:|---:|
| RGB template difference | 61.00% | 76.53% |
| Official AnomalyDINO, Top 1% | 96.62% | 98.21% |
| Part 3, Top 0.25% | 96.43% | 98.21% |

See the [Part 1 and Part 2 paired runs](artifacts/part2_paired_results.csv), [per-category and shot summaries](artifacts/part2_summary.json), and [reference manifest](artifacts/reference_manifest.json). Pixel AUROC includes normal images with all-zero masks and uses the original mask resolution. Reported SD is the sample SD across the three reference blocks.

Part 3 averages the top 0.25% of the same patch distances used by Part 2, with a minimum of one patch. At eight shots, image AUROC rises on fryum and pipe_fryum and falls on the other four categories. All pixel maps stay identical, and the motivating cashew case `075.JPG` is still missed. The [Part 3 paired runs](artifacts/part3/paired_runs.csv) include all categories, shots and blocks. See also the [per-image scores](artifacts/part3/image_scores.csv), [macro summaries](artifacts/part3/summary.json), [calibration and errors](artifacts/part3/calibration_and_errors.json), and [comparison figure](artifacts/part3/part3_comparison.png).

The RTX 4060 Laptop GPU measurement averages 1.047 s/image for AnomalyDINO, with peak PyTorch allocated/reserved memory of 120.48/152.00 MiB. The template baseline averaged 0.313 s/image on the CPU of the same machine. Both methods used the same 120 calibration images, 8-shot/seed 0, batch size 1, and timed image loading through native-resolution heatmap generation. Reference-bank construction and output saving are outside the measured interval. Feature extraction uses CUDA and FAISS search uses CPU. See the [raw CUDA-machine benchmark](artifacts/part2_cuda_benchmark.json) and [earlier CPU-only benchmark](artifacts/part2_common_benchmark.json).

In a separate paired run on the RTX 4060 Laptop GPU, the Top 1% and Top 0.25% scorers averaged 0.4141 and 0.4137 s/image, respectively. Both peaked at 120.48 MiB allocated and 152.00 MiB reserved. Each of the same 120 calibration images was processed end to end twice, with alternating scorer order and identical heatmaps. See the [paired CUDA benchmark with per-image measurements](artifacts/part3_cuda_benchmark.json) and the [earlier CPU aggregation benchmark](artifacts/part3/paired_cpu_benchmark.json).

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

## Part 1 · RGB template baseline

~~~powershell
& $python scripts/run_template.py --experiment-id rgb-448-v1 --dry-run
# Run one category/shot/block first.
& $python scripts/run_template.py --experiment-id rgb-448-v1 --execute --categories cashew --shots 1 --seeds 0
# Complete the 72-run matrix and reuse verified runs under the same ID.
& $python scripts/run_template.py --experiment-id rgb-448-v1 --execute
~~~

The runner uses the same reference manifest as Part 2, Gaussian smoothing with sigma 1, and a Top 1% image score. Each run saves a 95th-percentile threshold from its reserved training normals, predictions, score maps, image AUROC and exact native-resolution pixel AUROC under `artifacts/part1_experiments/rgb-448-v1/runs/`. Use `--pixel-device cuda` to accelerate the exact pixel rank count on a CUDA machine. Template inference runs on CPU. The full matrix writes 11,520 score maps. The [archived Part 1 runs](reference/part1_seed_results.csv) are the baseline used in the reported comparison.

## Part 2 · Official AnomalyDINO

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

## Part 3 · Top 0.25% patch scoring

After completing all 72 Part 2 runs, rescore their saved raw patch-distance maps and reproduce the 8-shot, block-0 operating point.

~~~powershell
& $python scripts/run_top_tail.py
& $python scripts/calibrate_part3.py
~~~

The scorer verifies Part 2's image scores and AUROC before applying the new aggregation. It saves the paired run CSV, per-image scores and macro summaries under `artifacts/part3_reproduction/scoring/`. The calibration script uses a CPU pass over the reserved normal training images and writes `artifacts/part3_reproduction/calibration_and_errors.json`.
For a second run, choose a new `--output` path for each script and point calibration's `--scores` at the new `image_scores.csv`.

Run the paired latency and peak-memory measurement on a CUDA machine after setup.

~~~powershell
& $python scripts/benchmark_part3_cuda.py
~~~

This writes `artifacts/part3_reproduction/cuda_benchmark.json`. It uses batch size 1, a 448-pixel short edge and 8-shot reference block 0. The timer includes RGB loading, preprocessing, CUDA feature extraction, CPU PCA masking and FAISS retrieval, image scoring, and native-resolution heatmap generation. Reference-bank setup and file output occur outside the timed interval.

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
