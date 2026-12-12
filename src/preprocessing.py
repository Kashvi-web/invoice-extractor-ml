"""OpenCV document image preprocessing, deskewing, and text-line segmentation."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessedDocument:
    """Intermediate and final images produced by the OpenCV pipeline."""

    gray: np.ndarray
    deskewed: np.ndarray
    binary: np.ndarray
    skew_angle_deg: float
    line_boxes: List[Tuple[int, int, int, int]]


def estimate_skew_angle(binary_inv: np.ndarray) -> float:
    """Estimate document skew angle (degrees in [-45, 45]) from foreground pixels."""
    coords = np.column_stack(np.where(binary_inv > 0))
    if len(coords) < 25:
        return 0.0

    # np.where returns (row, col) = (y, x); minAreaRect expects (x, y)
    points = coords[:, ::-1].astype(np.float32)
    rect = cv2.minAreaRect(points)
    angle = float(rect[-1])
    width, height = rect[1]
    if width < height:
        angle += 90.0
    if angle > 45.0:
        angle -= 90.0
    if angle < -45.0:
        angle += 90.0

    if abs(angle) < 0.5:
        return 0.0
    return angle


def rotate_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate an image around its center using border replication."""
    if abs(angle_deg) < 0.1:
        return image.copy()

    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    border_val = 255 if image.ndim == 2 else (255, 255, 255)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def segment_text_lines(binary_inv: np.ndarray, min_width: int = 20, min_height: int = 8) -> List[Tuple[int, int, int, int]]:
    """Detect horizontal text-line bounding boxes sorted top-to-bottom."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
    dilated = cv2.dilate(binary_inv, kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w >= min_width and h >= min_height:
            boxes.append((int(x), int(y), int(w), int(h)))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def preprocess_document(image_bgr: np.ndarray) -> PreprocessedDocument:
    """Run full OpenCV preprocessing: grayscale, denoise, deskew, binarize, and segment."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty or unreadable.")

    gray = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if image_bgr.ndim == 3
        else image_bgr.copy()
    )
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    initial_inv = cv2.threshold(
        denoised, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    skew_angle = estimate_skew_angle(initial_inv)

    deskewed = rotate_image(denoised, skew_angle)
    binary = cv2.adaptiveThreshold(
        deskewed,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10,
    )
    binary_inv = cv2.bitwise_not(binary)
    line_boxes = segment_text_lines(binary_inv)

    return PreprocessedDocument(
        gray=gray,
        deskewed=deskewed,
        binary=binary,
        skew_angle_deg=skew_angle,
        line_boxes=line_boxes,
    )
