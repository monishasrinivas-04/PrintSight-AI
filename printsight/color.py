"""Colour measurement in CIELAB with the CIEDE2000 colour difference.

RGB differences do not match what people see: the same numeric change looks large in
one colour and invisible in another. CIELAB is built so that equal distances look
roughly equal, and CIEDE2000 (dE00) corrects it further for blues and neutrals. It is
the print industry's standard tolerance metric: dE00 of about 1 is barely noticeable,
2-3 is visible side by side, and above 5 is an obvious mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab


def to_lab(rgb: np.ndarray) -> np.ndarray:
    return rgb2lab(rgb.astype(np.float32) / 255.0)


def delta_e_map(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> np.ndarray:
    return deltaE_ciede2000(to_lab(ref_rgb), to_lab(test_rgb)).astype(np.float32)


@dataclass
class ColourReport:
    median_de: float          # typical colour difference over printed content
    p95_de: float
    shift_lab: tuple          # mean (dL, da, db): which way the colour moved
    likely_ink: str           # ink most consistent with the shift
    verdict: str              # "within tolerance" | "visible" | "out of tolerance"


def _likely_ink(dl, da, db) -> str:
    """Rough attribution of a shift to one ink (more of an ink = darker + its hue)."""
    # Cyan pushes a* negative and b* negative; magenta pushes a* positive; yellow pushes b* positive.
    scores = {"cyan": -da - db, "magenta": da, "yellow": db}
    ink, score = max(scores.items(), key=lambda kv: abs(kv[1]))
    if abs(score) < 1.0:
        return "none"
    return f"{'more' if score > 0 else 'less'} {ink}"


def colour_report(ref_rgb, test_rgb, valid, tolerance=3.0) -> ColourReport:
    """Global colour comparison over printed content (paper and edges excluded)."""
    content = valid & (np.abs(ref_rgb.astype(np.int16) - 245).max(axis=2) > 30)
    if content.sum() < 500:
        content = valid
    lab_r, lab_t = to_lab(ref_rgb), to_lab(test_rgb)
    de = deltaE_ciede2000(lab_r, lab_t)[content]
    shift = (lab_t - lab_r)[content].mean(axis=0)
    med = float(np.median(de))
    verdict = "within tolerance" if med < tolerance * 0.66 else ("visible" if med < tolerance else "out of tolerance")
    return ColourReport(med, float(np.percentile(de, 95)), tuple(round(float(v), 2) for v in shift),
                        _likely_ink(*shift), verdict)


def fit_colour_correction(ref_rgb, test_rgb, valid, max_samples=40000, seed=0):
    """Least-squares affine map test -> ref, fitted on a random sample of valid pixels.

    Removing the global colour shift first means the local defect detector only sees
    local damage, instead of flagging the whole page when the inks drift.
    """
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(valid)
    if idx.size > max_samples:
        idx = rng.choice(idx, max_samples, replace=False)
    t = test_rgb.reshape(-1, 3)[idx].astype(np.float32)
    r = ref_rgb.reshape(-1, 3)[idx].astype(np.float32)
    a = np.hstack([t, np.ones((len(t), 1), np.float32)])
    coef, *_ = np.linalg.lstsq(a, r, rcond=None)
    # Robust refit without the worst 10% (the defects themselves).
    resid = np.abs(a @ coef - r).sum(axis=1)
    keep = resid < np.percentile(resid, 90)
    coef, *_ = np.linalg.lstsq(a[keep], r[keep], rcond=None)

    def apply(img):
        flat = img.reshape(-1, 3).astype(np.float32)
        out = np.hstack([flat, np.ones((len(flat), 1), np.float32)]) @ coef
        return np.clip(out, 0, 255).reshape(img.shape).astype(np.uint8)

    return apply
