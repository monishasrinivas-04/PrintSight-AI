"""Register a scanned sheet onto its reference page.

A flat sheet seen by a scanner or camera differs from the reference by a perspective
transform, which a 3x3 homography models exactly. ORB finds keypoints in both images,
a ratio test keeps distinctive matches, and RANSAC fits the homography while ignoring
the matches that are wrong (repeated text, defects, noise).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Alignment:
    aligned: np.ndarray          # scan warped into reference coordinates (RGB uint8)
    valid: np.ndarray            # bool mask: pixels covered by the scan
    homography: np.ndarray       # 3x3, scan -> reference
    matches: int
    inliers: int


class AlignmentError(RuntimeError):
    pass


def align(reference: np.ndarray, scan: np.ndarray, n_features: int = 6000,
          ratio: float = 0.75) -> Alignment:
    g_ref = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    g_scan = cv2.cvtColor(scan, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
    k_ref, d_ref = orb.detectAndCompute(g_ref, None)
    k_scan, d_scan = orb.detectAndCompute(g_scan, None)
    if d_ref is None or d_scan is None or len(k_ref) < 8 or len(k_scan) < 8:
        raise AlignmentError("Not enough texture to align: is this the right page?")

    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d_scan, d_ref, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    if len(good) < 12:
        raise AlignmentError(f"Only {len(good)} reliable matches: the scan may not match this PDF page.")

    src = np.float32([k_scan[m.queryIdx].pt for m in good])
    dst = np.float32([k_ref[m.trainIdx].pt for m in good])
    hmat, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0, maxIters=5000, confidence=0.999)
    if hmat is None:
        raise AlignmentError("Could not fit a homography.")

    h, w = reference.shape[:2]
    hmat = _refine_ecc(g_ref, g_scan, hmat)
    aligned = cv2.warpPerspective(scan, hmat, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(scan.shape[:2], 255, np.uint8), hmat, (w, h)) > 250
    valid = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return Alignment(aligned, valid, hmat, len(good), int(inl.sum()))


def _refine_ecc(g_ref, g_scan, hmat, scale=0.5, iters=60):
    """Sub-pixel refinement: maximise intensity correlation starting from the RANSAC fit.

    Keypoints give a good first estimate; ECC then uses every pixel, which removes the
    residual 1-5 px error that makes sharp text edges light up as false defects.
    Runs at half resolution for speed; falls back to the RANSAC result if it fails.
    """
    s = np.diag([scale, scale, 1.0])
    small_ref = cv2.resize(g_ref, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small_scan = cv2.resize(g_scan, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # ECC estimates the map from template (reference) to input (scan): the inverse of hmat.
    warp = (s @ np.linalg.inv(hmat) @ np.linalg.inv(s)).astype(np.float32)
    warp /= warp[2, 2]
    try:
        _, warp = cv2.findTransformECC(small_ref.astype(np.float32), small_scan.astype(np.float32), warp,
                                       cv2.MOTION_HOMOGRAPHY,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6),
                                       None, 5)
    except cv2.error:
        return hmat
    refined = np.linalg.inv(np.linalg.inv(s) @ warp.astype(np.float64) @ s)
    return refined / refined[2, 2]


def corner_error(h_est_scan_to_ref: np.ndarray, h_true_ref_to_scan: np.ndarray, shape) -> float:
    """Mean pixel distance at the page corners between the estimate and ground truth."""
    h, w = shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    in_scan = cv2.perspectiveTransform(corners, h_true_ref_to_scan)
    back = cv2.perspectiveTransform(in_scan, h_est_scan_to_ref)
    return float(np.linalg.norm((back - corners).reshape(-1, 2), axis=1).mean())
