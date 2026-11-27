"""Conservative rigid ECC registration, always in the test image coordinates."""
import cv2
import numpy as np


def align_reference_to_query(reference, query, iterations=100, epsilon=1e-5,
                             gaussian_size=5, max_translation_fraction=0.10,
                             max_rotation_degrees=22.5, min_valid_fraction=0.80):
    identity = np.eye(2, 3, dtype=np.float32)
    metadata = {"applied": False, "reason": "not_attempted", "warp_query_to_reference": identity.tolist(),
                "correlation": None, "mae_before": float(np.abs(query-reference).mean())}

    def fallback(reason):
        metadata["reason"] = reason
        metadata["mae_after"] = metadata["mae_before"]
        return reference, metadata

    if reference.shape != query.shape or reference.ndim != 3:
        raise ValueError("ECC reference/query must have identical HWC geometry")
    try:
        correlation, warp = cv2.findTransformECC(
            cv2.cvtColor(query, cv2.COLOR_RGB2GRAY),
            cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), identity.copy(),
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, iterations, epsilon),
            None, gaussian_size)
    except cv2.error:
        return fallback("ecc_nonconvergence")
    if not np.isfinite(correlation) or not np.isfinite(warp).all():
        return fallback("nonfinite_transform")
    metadata.update(correlation=float(correlation), estimated_warp=warp.tolist())
    height, width = query.shape[:2]
    degrees = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
    # Measure motion at image centre, independent of the rotation pivot.
    center = np.array([width/2, height/2, 1], dtype=np.float32)
    center_displacement = warp @ center - center[:2]
    metadata.update(rotation_degrees=degrees, center_displacement=center_displacement.tolist())
    if np.max(np.abs(center_displacement)) > max_translation_fraction * min(height, width):
        return fallback("translation_out_of_bounds")
    if abs(degrees) > max_rotation_degrees:
        return fallback("rotation_out_of_bounds")
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    valid = cv2.warpAffine(np.ones((height, width), np.float32), warp, (width, height),
                           flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid_fraction = float(np.mean(valid > .999))
    metadata["valid_fraction"] = valid_fraction
    if valid_fraction < min_valid_fraction:
        return fallback("insufficient_overlap")
    # Warp only the reference; test image and GT mask remain untouched.
    # Reflect padding avoids black artificial borders; no pixels are omitted.
    aligned = cv2.warpAffine(reference, warp, (width, height), flags=flags,
                             borderMode=cv2.BORDER_REFLECT_101)
    after = float(np.abs(query-aligned).mean())
    if after >= metadata["mae_before"]:
        return fallback("no_rgb_mae_improvement")
    metadata.update(applied=True, reason="accepted", warp_query_to_reference=warp.tolist(), mae_after=after)
    return aligned, metadata
