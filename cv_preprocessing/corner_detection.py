"""
cv_preprocessing/corner_detection.py

Harris Corner Detection to identify:
  - Plate boundary corners
  - Character junction points within the plate
"""

import cv2
import numpy as np


def detect_harris_corners(image_bgr, block_size=2, ksize=3, k=0.04, threshold=0.01):
    """
    Apply Harris Corner Detection to find corners in the image.

    How Harris Corner Detection works:
      - Compute image gradients (Ix, Iy)
      - Build structure tensor M at each pixel
      - Compute corner response: R = det(M) - k * trace(M)^2
      - High R => corner, Low R => flat, Negative R => edge

    Args:
        image_bgr: Input image (BGR).
        block_size: Neighborhood size for corner computation.
        ksize:      Aperture parameter for Sobel gradient.
        k:          Harris detector free parameter (usually 0.04–0.06).
        threshold:  Fraction of max R to call a pixel a corner.

    Returns:
        corners (list of tuples): [(x, y), ...] corner pixel coordinates.
        corner_image (np.ndarray): Visualization image with corners marked.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray_float = np.float32(gray)

    # Compute Harris response
    harris_response = cv2.cornerHarris(gray_float, block_size, ksize, k)

    # Dilate to make corners more visible
    harris_response = cv2.dilate(harris_response, None)

    # Threshold: keep only strong corner responses
    corner_mask = harris_response > threshold * harris_response.max()

    # Extract corner coordinates
    corner_pixels = np.argwhere(corner_mask)  # (row, col)
    corners = [(int(col), int(row)) for row, col in corner_pixels]

    # Draw corners on a copy of the image
    corner_image = image_bgr.copy()
    corner_image[corner_mask] = [0, 0, 255]  # Mark corners red

    return corners, corner_image


def get_plate_boundary_corners(corners, image_shape):
    """
    From all detected corners, approximate the 4 plate boundary corners
    using a convex hull approach.

    Returns:
        boundary_corners (list): Up to 4 corner points [(x,y), ...].
    """
    if not corners:
        return []

    h, w = image_shape[:2]
    pts = np.array(corners, dtype=np.float32)

    # Get convex hull of all corners
    hull = cv2.convexHull(pts.reshape(-1, 1, 2))
    hull_pts = [(int(p[0][0]), int(p[0][1])) for p in hull]

    # If we have more than 4 points, pick the 4 extreme ones
    # (top-left, top-right, bottom-right, bottom-left)
    if len(hull_pts) >= 4:
        # Sort by x+y, x-y to get TL, TR, BR, BL
        pts_arr = np.array(hull_pts)
        sums = pts_arr[:, 0] + pts_arr[:, 1]
        diffs = pts_arr[:, 0] - pts_arr[:, 1]

        tl = hull_pts[np.argmin(sums)]
        br = hull_pts[np.argmax(sums)]
        tr = hull_pts[np.argmax(diffs)]
        bl = hull_pts[np.argmin(diffs)]

        return [tl, tr, br, bl]

    return hull_pts


def apply_perspective_correction(image_bgr, corners):
    """
    Use the 4 detected plate corners to perform a perspective transform
    (warp) so the plate appears flat and rectangular.

    Args:
        image_bgr: Original image.
        corners: [top-left, top-right, bottom-right, bottom-left].

    Returns:
        warped (np.ndarray): Perspective-corrected plate image.
    """
    if len(corners) < 4:
        return image_bgr  # Can't correct without 4 corners

    src_pts = np.float32(corners)

    # Target: standard plate size 200 x 60 px
    dst_pts = np.float32([[0, 0], [200, 0], [200, 60], [0, 60]])

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(image_bgr, M, (200, 60))

    return warped
