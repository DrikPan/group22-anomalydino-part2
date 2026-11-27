import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .common import load_rgb, prepare_rgb, rotate
from .alignment import align_reference_to_query


def image_score(anomaly_map, fraction=0.01):
    values = np.asarray(anomaly_map).ravel()
    if not 0 < fraction <= 1 or not np.isfinite(values).all():
        raise ValueError("Invalid map or tail fraction")
    count = max(1, int(len(values) * fraction))
    return float(np.partition(values, len(values)-count)[-count:].mean())


class TemplateBaseline:
    def __init__(self, reference_paths, difference="rgb", sigma=1.0, fraction=0.01,
                 alignment="none", ecc_options=None):
        self.difference, self.sigma, self.fraction = difference, sigma, fraction
        if alignment not in ["none", "ecc_euclidean"]:
            raise ValueError(alignment)
        self.alignment, self.ecc_options = alignment, ecc_options or {}
        self.templates = []
        for path in reference_paths:
            raw = load_rgb(path)
            # Same eight raw-image rotation augmentations as official agnostic.
            for angle in range(0, 360, 45):
                self.templates.append((str(path), angle, prepare_rgb(rotate(raw, angle))))

    def raw_map(self, raw):
        image = prepare_rgb(raw)
        best = None
        for filename, angle, template in self.templates:
            if template.shape != image.shape:
                raise ValueError("Template/test geometry differs within a category")
            error = float(np.abs(image-template).mean())
            if best is None or error < best[0]:
                best = (error, filename, angle, template)
        template = best[3]
        alignment_info = {"applied": False, "reason": "disabled"}
        if self.alignment == "ecc_euclidean":
            template, alignment_info = align_reference_to_query(template, image, **self.ecc_options)
        if self.difference == "rgb":
            difference = np.abs(image-template).mean(axis=2)
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            ref_gray = cv2.cvtColor(template, cv2.COLOR_RGB2GRAY)
            if self.difference == "gray":
                difference = np.abs(gray-ref_gray)
            elif self.difference == "gradient":
                def gradient(x):
                    return cv2.magnitude(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
                difference = np.abs(gradient(gray)-gradient(ref_gray))
            else:
                raise ValueError(self.difference)
        return difference, {"template": best[1], "angle": best[2], "alignment": alignment_info}

    def predict(self, raw):
        difference, match = self.raw_map(raw)
        anomaly_map = gaussian_filter(difference, self.sigma) if self.sigma else difference
        return image_score(anomaly_map, self.fraction), anomaly_map.astype(np.float32), match
