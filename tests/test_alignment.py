import cv2
import numpy as np
import pytest

from cvad.alignment import align_reference_to_query


def textured_image():
    rng = np.random.default_rng(8)
    gray = cv2.GaussianBlur(rng.random((192, 224), dtype=np.float32), (9, 9), 1.5)
    cv2.ellipse(gray, (110, 90), (50, 25), 20, 0, 360, .9, -1)
    cv2.rectangle(gray, (30, 30), (50, 70), .1, -1)
    return np.repeat(gray[..., None], 3, axis=2)


@pytest.mark.parametrize("angle,dx,dy", [(0, 5, -4), (3, 4, -2)])
def test_rigid_registration_direction_and_coordinate_preservation(angle, dx, dy):
    ref = textured_image()
    h, w = ref.shape[:2]
    transform = cv2.getRotationMatrix2D((w/2, h/2), angle, 1)
    transform[:, 2] += [dx, dy]
    query = cv2.warpAffine(ref, transform, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    aligned, info = align_reference_to_query(ref, query)
    assert info["applied"]
    assert aligned.shape == query.shape
    assert np.abs(aligned-query).mean() < .30 * np.abs(ref-query).mean()
    # ECC gives query -> reference; inverse mapping must align into query.
    np.testing.assert_allclose(info["warp_query_to_reference"], cv2.invertAffineTransform(transform), atol=.4)


def test_nonconvergence_falls_back_without_changing_reference():
    reference = np.zeros((64, 64, 3), np.float32)
    aligned, info = align_reference_to_query(reference, reference.copy())
    np.testing.assert_array_equal(aligned, reference)
    assert not info["applied"] and info["reason"] == "ecc_nonconvergence"


def test_unreasonable_transform_is_rejected(monkeypatch):
    reference = textured_image()
    warp = np.array([[1, 0, 1000], [0, 1, 0]], np.float32)
    monkeypatch.setattr(cv2, "findTransformECC", lambda *a: (.9, warp))
    aligned, info = align_reference_to_query(reference, reference)
    np.testing.assert_array_equal(aligned, reference)
    assert info["reason"] == "translation_out_of_bounds"
