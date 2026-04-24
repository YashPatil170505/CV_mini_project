"""
cv_preprocessing/plate_extractor.py

Master CV Pipeline:
  Combines segmentation + corner detection into a single function
  that takes a vehicle image and returns a clean, corrected plate crop.
"""

import cv2
import numpy as np
from cv_preprocessing.segmentation import segment_plate_region
from cv_preprocessing.corner_detection import (
    detect_harris_corners,
    get_plate_boundary_corners,
    apply_perspective_correction
)

# Standard plate size used for model input
PLATE_HEIGHT = 64
PLATE_MIN_WIDTH = 300


def extract_plate(image_bgr, debug=False):
    """
    Full CV preprocessing pipeline:
      1. Segment the plate region from vehicle image
      2. Detect corners in the segmented region
      3. Apply perspective correction (if 4 corners found)
      4. Resize to standard model input size

    Args:
        image_bgr (np.ndarray): Vehicle image (H x W x 3, BGR).
        debug (bool): If True, returns intermediate images too.

    Returns:
        plate_final (np.ndarray): Preprocessed plate ready for model (224 x 64).
        info (dict): Metadata about what was detected.
    """
    info = {}

    # ── Step 1: Segment plate region ──────────────────────────────────────
    plate_roi, bbox, method = segment_plate_region(image_bgr)
    info["segmentation_method"] = method
    info["bbox"] = bbox

    if plate_roi is None or plate_roi.size == 0:
        # Nothing detected — return blank
        plate_final = np.zeros((PLATE_HEIGHT, PLATE_WIDTH, 3), dtype=np.uint8)
        info["corners_found"] = 0
        return plate_final, info

    # ── Step 2: Harris Corner Detection within the plate ROI ──────────────
    corners, corner_vis = detect_harris_corners(plate_roi)
    info["corners_found"] = len(corners)

    # ── Step 3: Perspective Correction (if 4 boundary corners found) ──────
    boundary_corners = get_plate_boundary_corners(corners, plate_roi.shape)
    if len(boundary_corners) == 4:
        plate_corrected = apply_perspective_correction(plate_roi, boundary_corners)
        info["perspective_corrected"] = True
    else:
        plate_corrected = plate_roi
        info["perspective_corrected"] = False

    # ── Step 4: Resize preserving aspect ratio ───────────────────────────
    h_crop, w_crop = plate_corrected.shape[:2]
    if h_crop == 0 or w_crop == 0:
        plate_final = np.zeros((PLATE_HEIGHT, PLATE_MIN_WIDTH, 3), dtype=np.uint8)
    else:
        scale = PLATE_HEIGHT / h_crop
        new_w = max(int(w_crop * scale), PLATE_MIN_WIDTH)
        plate_final = cv2.resize(plate_corrected, (new_w, PLATE_HEIGHT),
                                 interpolation=cv2.INTER_CUBIC)

    if debug:
        info["plate_roi"] = plate_roi
        info["corner_vis"] = corner_vis
        info["plate_corrected"] = plate_corrected

    return plate_final, info


def preprocess_for_model(plate_bgr):
    """
    Normalize a plate image for model input:
      - Convert BGR → RGB
      - Scale pixels to [0, 1]
      - Return as float32 numpy array (H, W, 3)
    """
    plate_rgb = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2RGB)
    plate_norm = plate_rgb.astype(np.float32) / 255.0
    return plate_norm
