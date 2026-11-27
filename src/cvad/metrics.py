"""Exact, bounded-memory AUROC, including normal-image background pixels."""
import numpy as np
from sklearn.metrics import roc_auc_score


def image_auc(labels, scores):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if labels.shape != scores.shape or not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid labels/scores")
    if np.unique(labels).size != 2:
        raise ValueError("AUROC needs both classes")
    return float(roc_auc_score(labels, scores))


def exact_pixel_auc(iter_pairs, device=None):
    """Factory yielding (binary mask, continuous score map), called twice.

    Sort only positive pixels. Count positive/negative pairs with searchsorted,
    giving half credit for ties. No quantization, bins, pixel subsampling,
    per-image normalization, or omission of normal images.
    """
    positives = []
    for mask, scores in iter_pairs():
        mask, scores = np.asarray(mask), np.asarray(scores)
        if mask.shape != scores.shape or not np.isfinite(scores).all() or not np.isin(mask, [0, 1]).all():
            raise ValueError("Invalid pixel mask/score map")
        positives.append(scores[mask.astype(bool)])
    positives = np.sort(np.concatenate(positives))
    npos = len(positives)
    if not npos:
        raise ValueError("Pixel AUROC needs positive pixels")
    twice_wins, nneg = 0, 0
    if device:
        import torch
        positive_tensor = torch.from_numpy(positives).to(device)
    for mask, scores in iter_pairs():
        negatives = scores[~np.asarray(mask, dtype=bool)]
        nneg += len(negatives)
        for start in range(0, len(negatives), 1_000_000):
            values = negatives[start:start+1_000_000]
            if device:
                query = torch.from_numpy(np.ascontiguousarray(values)).to(device)
                left = torch.searchsorted(positive_tensor, query, right=False)
                right = torch.searchsorted(positive_tensor, query, right=True)
                twice_wins += int((2 * npos - left - right).sum().item())
            else:
                left = np.searchsorted(positives, values, side="left")
                right = np.searchsorted(positives, values, side="right")
                twice_wins += int(np.sum(2 * npos - left - right, dtype=np.int64))
    if not nneg:
        raise ValueError("Pixel AUROC needs negative pixels")
    return twice_wins / (2 * npos * nneg)


def seed_summary(category_seed_values):
    matrix = np.asarray(category_seed_values, dtype=float)
    if matrix.shape != (6, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected six categories by three seeds")
    per_seed_macro = matrix.mean(axis=0)
    return {"mean": float(per_seed_macro.mean()), "std": float(per_seed_macro.std(ddof=1)),
            "per_seed_macro": per_seed_macro.tolist(), "std_ddof": 1}
