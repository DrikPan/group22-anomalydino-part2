import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import faiss
import numpy as np
import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cvad.common import write_json, sha256

if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA unavailable"
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    model = torch.hub.load(str(ROOT / "external/dinov2"), "dinov2_vits14", source="local", pretrained=False).eval().cuda()
    weights = ROOT / "data/weights/dinov2_vits14_pretrain.pth"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    with torch.inference_mode():
        features = model.get_intermediate_layers(torch.zeros(1, 3, 448, 448, device="cuda"))[0]
    assert features.shape == (1, 1024, 384)
    array = features[0].cpu().numpy().astype(np.float32)
    index = faiss.IndexFlatL2(384)
    index.add(array)
    distances, _ = index.search(array[:4], 1)
    assert np.max(np.abs(distances)) < 1e-3
    commits = {name: subprocess.check_output(["git", "-C", str(ROOT / "external" / name), "rev-parse", "HEAD"], text=True).strip()
               for name in ["AnomalyDINO", "spot-diff", "dinov2"]}
    report = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__,
              "torchvision": torchvision.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
              "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
              "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(), "feature_shape": list(features.shape),
              "weights_sha256": sha256(weights), "upstream_commits": commits, "checks": "PASS",
              "faiss": importlib.metadata.version("faiss-cpu")}
    write_json(ROOT / "artifacts/environment.json", report)
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    frozen = "\n".join("torch==" + torch.__version__ if line.startswith("torch @") else line for line in frozen.splitlines()) + "\n"
    (ROOT / "requirements-lock.txt").write_text(frozen, encoding="utf-8")
    print(json.dumps(report, indent=2))
