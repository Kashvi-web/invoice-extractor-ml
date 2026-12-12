"""Tests for OpenCV document preprocessing, deskewing, and line segmentation."""

import cv2
import numpy as np

from src.preprocessing import preprocess_document, rotate_image


def _make_synthetic_document(skew_deg: float = 0.0) -> np.ndarray:
    canvas = np.full((300, 500, 3), 255, dtype=np.uint8)
    lines = [
        ("APOLLO PHARMACY", (40, 60)),
        ("RX-2026-1042  2026-12-10", (40, 120)),
        ("Paracetamol 500mg x2  Rs 90.00", (40, 180)),
        ("Total: Rs 90.00", (40, 240)),
    ]
    for text, org in lines:
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

    if abs(skew_deg) > 0.1:
        canvas = rotate_image(canvas, skew_deg)
    return canvas


def test_preprocess_document_segments_lines():
    img = _make_synthetic_document(skew_deg=0.0)
    result = preprocess_document(img)

    assert result.gray.shape == (300, 500)
    assert result.binary.shape == (300, 500)
    assert len(result.line_boxes) >= 3


def test_preprocess_document_estimates_nonzero_skew_on_rotated_scan():
    img = _make_synthetic_document(skew_deg=8.0)
    result = preprocess_document(img)

    assert abs(result.skew_angle_deg) > 1.0
    assert result.deskewed.shape == (300, 500)
