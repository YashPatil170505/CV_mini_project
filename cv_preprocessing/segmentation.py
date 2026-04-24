"""
cv_preprocessing/segmentation.py

Classical Computer Vision pipeline for Number Plate Region Detection.
Steps:
  1. Thresholding  - isolate bright plate regions
  2. Region Growing - expand from a seed point inside the plate
  3. Canny + Contour - edge-based segmentation to find plate boundary
"""

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# 1. THRESHOLDING
# ─────────────────────────────────────────────────────────────────────────────

def apply_thresholding(image_bgr):
    """
    Convert to grayscale and apply Otsu's thresholding to isolate
    bright regions (like white/yellow number plates).

    Returns:
        binary_mask (np.ndarray): Black & white binary image.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Otsu's method automatically picks the best threshold value
    _, binary_mask = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return binary_mask


# ─────────────────────────────────────────────────────────────────────────────
# 2. REGION GROWING
# ─────────────────────────────────────────────────────────────────────────────

def region_growing(binary_mask, seed=None):
    """
    Simple flood-fill based region growing starting from a seed pixel.
    If no seed is provided, we start from the center of the image
    (a reasonable guess for plate location in a cropped vehicle image).

    Returns:
        grown_region (np.ndarray): Binary mask of the grown region.
    """
    h, w = binary_mask.shape

    # Default seed: center of image
    if seed is None:
        seed = (h // 2, w // 2)

    # Use OpenCV floodFill on a copy
    mask_for_fill = np.zeros((h + 2, w + 2), np.uint8)
    img_copy = binary_mask.copy()

    cv2.floodFill(img_copy, mask_for_fill, (seed[1], seed[0]), 128)

    # Extract grown region (pixels changed to 128)
    grown_region = np.where(img_copy == 128, 255, 0).astype(np.uint8)
    return grown_region


# ─────────────────────────────────────────────────────────────────────────────
# 3. CANNY EDGE + CONTOUR DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def apply_canny_and_find_plate(image_bgr):
    """
    Use Canny edge detection + contour analysis to find rectangular plate region.

    Returns:
        plate_roi (np.ndarray or None): Cropped plate image, or None if not found.
        plate_bbox (tuple or None): (x, y, w, h) bounding box.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Blur to reduce noise before edge detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Canny edge detection
    edges = cv2.Canny(blurred, threshold1=100, threshold2=200)

    # Find all contours in the edge image
    contours, _ = cv2.findContours(
        edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    # Sort contours by area (largest first) — plate is usually a big rectangle
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    plate_roi = None
    plate_bbox = None

    for contour in contours:
        # Approximate the contour to a polygon
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.018 * perimeter, True)

        # A rectangle has 4 corners
        if len(approx) == 4:
            x, y, w, h = cv2.boundingRect(approx)
            aspect_ratio = w / float(h)

            # Indian number plates have aspect ratio roughly 2:1 to 5:1
            if 2.0 <= aspect_ratio <= 6.0 and w > 60:
                plate_roi = image_bgr[y:y + h, x:x + w]
                plate_bbox = (x, y, w, h)
                break

    return plate_roi, plate_bbox


# ─────────────────────────────────────────────────────────────────────────────
# COMBINED SEGMENTATION PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def segment_plate_region(image_bgr):
    """
    Master function: runs all 3 segmentation techniques and returns the
    best detected plate ROI.

    Strategy:
      - Try Canny + contour first (most reliable for clean images)
      - Fall back to thresholding + bounding box if contour fails
      - Return original image if nothing found

    Returns:
        plate_roi (np.ndarray): Cropped plate region.
        plate_bbox (tuple): (x, y, w, h) or None.
        method_used (str): Which method succeeded.
    """
    # --- Method 1: Canny + Contour ---
    plate_roi, plate_bbox = apply_canny_and_find_plate(image_bgr)
    if plate_roi is not None:
        return plate_roi, plate_bbox, "canny_contour"

    # --- Method 2: Thresholding + largest white blob ---
    binary = apply_thresholding(image_bgr)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        if w > 40 and h > 15:
            plate_roi = image_bgr[y:y + h, x:x + w]
            return plate_roi, (x, y, w, h), "thresholding"

    # --- Fallback: return full image ---
    h, w = image_bgr.shape[:2]
    return image_bgr, (0, 0, w, h), "fallback"
