"""Synthetic print jobs with known defects.

There is no public dataset of print defects paired with the source file, so we make one:

1. ``make_page`` draws a varied reference page (text, photo-like areas, solid tints, gradients).
2. ``inject_defects`` damages a copy the way a press would, and returns an exact mask per defect.
3. ``simulate_scan`` adds what scanning does: a small rotation/shift/scale, blur, noise, paper tone.

Because we create every defect, the ground truth is pixel-exact, which is what makes the
evaluation in ``evaluate.py`` trustworthy.

Defect classes (local, with masks):
    streak           thin vertical line of missing or extra ink (blocked nozzle, scratched drum)
    banding          periodic horizontal density bands (feed or drum speed variation)
    spot             blobs of ink or voids (dust, debris, toner spatter)
    misregistration  one ink separation shifted, leaving colour fringes at edges
Page-level (no mask):
    colour drift     a uniform shift of one ink's density (calibration, ink supply)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

CLASSES = ["streak", "banding", "spot", "misregistration"]
PAPER = np.array([246, 244, 238], np.float32)          # warm white paper, RGB


@dataclass
class Defect:
    cls: str
    mask: np.ndarray                                  # bool, reference-page coordinates

    @property
    def cls_id(self) -> int:
        return CLASSES.index(self.cls)


@dataclass
class PrintJob:
    reference: np.ndarray                             # RGB uint8, what the PDF says
    printed: np.ndarray                               # RGB uint8, with defects, same geometry
    scan: np.ndarray                                  # RGB uint8, printed sheet as scanned
    homography: np.ndarray                            # 3x3, reference -> scan coordinates
    defects: list[Defect] = field(default_factory=list)
    drift: dict | None = None                         # {"channel": "C|M|Y", "amount": float}


# ----------------------------------------------------------------- reference pages

def _photo(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """Smooth, photo-like content: low-frequency noise in three channels plus shapes."""
    out = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        small = rng.random((max(2, h // 40), max(2, w // 40))).astype(np.float32)
        out[..., c] = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    out = np.clip(out, 0, 1) * rng.uniform(140, 255, 3) + rng.uniform(0, 60, 3)
    for _ in range(rng.integers(2, 5)):
        center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.circle(out, center, int(rng.integers(h // 10, h // 3)),
                   tuple(float(v) for v in rng.uniform(20, 235, 3)), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(np.clip(out, 0, 255), (0, 0), 3)


def make_page(rng: np.random.Generator, size=(1100, 800)) -> np.ndarray:
    """A reference page of roughly A4 proportions with mixed content."""
    h, w = size
    page = np.tile(PAPER, (h, w, 1)).astype(np.uint8)
    m = int(w * 0.06)
    y = m

    # header band
    head_h = int(rng.integers(60, 110))
    page[y:y + head_h, m:w - m] = rng.uniform(30, 220, 3).astype(np.uint8)
    cv2.putText(page, "SPRING COLLECTION", (m + 20, y + head_h - 25), cv2.FONT_HERSHEY_DUPLEX,
                1.3, (255, 255, 255), 2, cv2.LINE_AA)
    y += head_h + 30

    # photo + text column
    ph_h = int(rng.integers(260, 380))
    ph_w = int((w - 2 * m) * rng.uniform(0.5, 0.62))
    page[y:y + ph_h, m:m + ph_w] = _photo(rng, ph_h, ph_w).astype(np.uint8)
    tx = m + ph_w + 25
    for i in range(ph_h // 22):
        length = int(rng.integers(60, w - m - tx))
        cv2.putText(page, "Lorem ipsum dolor sit amet"[: max(4, length // 12)], (tx, y + 20 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)
    y += ph_h + 30

    # solid tint swatches (where colour drift and banding show most)
    n = int(rng.integers(3, 6))
    sw = (w - 2 * m - (n - 1) * 12) // n
    for i in range(n):
        page[y:y + 90, m + i * (sw + 12): m + i * (sw + 12) + sw] = rng.uniform(40, 230, 3).astype(np.uint8)
    y += 120

    # gradient strip
    grad = np.linspace(0, 1, w - 2 * m, dtype=np.float32)[None, :, None]
    c1, c2 = rng.uniform(20, 240, 3), rng.uniform(20, 240, 3)
    page[y:y + 60, m:w - m] = (c1 * (1 - grad) + c2 * grad).astype(np.uint8)
    y += 90

    # body text
    while y < h - m - 10:
        cv2.putText(page, "The quick brown fox jumps over the lazy dog 0123456789"[: int(rng.integers(30, 55))],
                    (m, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (25, 25, 25), 1, cv2.LINE_AA)
        y += 24
    return page


# ----------------------------------------------------------------- defects

def _content_mask(img: np.ndarray) -> np.ndarray:
    return np.abs(img.astype(np.float32) - PAPER).max(axis=2) > 25


def _blend(img, mask, target, strength):
    a = (mask.astype(np.float32) * strength)[..., None]
    return img * (1 - a) + np.asarray(target, np.float32) * a


def _streak(rng, img):
    h, w, _ = img.shape
    x = int(rng.integers(int(w * 0.08), int(w * 0.92)))
    width = int(rng.integers(2, 6))
    y0 = int(rng.integers(0, h // 3))
    y1 = int(rng.integers(h // 2, h))
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x:x + width] = True
    light = rng.random() < 0.6                          # missing ink is the common case
    out = _blend(img, mask, PAPER if light else (20, 20, 20), rng.uniform(0.6, 0.9))
    # A streak over blank paper is only visible if it is dark.
    visible = mask & (_content_mask(img) | (not light))
    return out, visible


def _banding(rng, img):
    h, w, _ = img.shape
    period = int(rng.integers(90, 180))
    band = int(rng.integers(10, 22))
    start = int(rng.integers(0, period))
    mask = np.zeros((h, w), bool)
    for y in range(start, h, period):
        mask[y:y + band] = True
    factor = rng.uniform(0.80, 0.88) if rng.random() < 0.5 else rng.uniform(1.12, 1.2)
    f = img.astype(np.float32)
    ink = 255 - f                                       # darker = more ink
    out = np.where(mask[..., None], 255 - np.clip(ink * factor, 0, 255), f)
    visible = mask & (np.abs(out - f).max(axis=2) > 6)
    return out, visible


def _spot(rng, img):
    h, w, _ = img.shape
    mask = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(1, 4))):
        c = (int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20)))
        axes = (int(rng.integers(4, 14)), int(rng.integers(4, 14)))
        cv2.ellipse(mask, c, axes, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    mask = mask.astype(bool)
    dark = rng.random() < 0.5
    out = _blend(img, mask, (15, 15, 15) if dark else PAPER, 1.0)
    visible = mask & (np.abs(out - img.astype(np.float32)).max(axis=2) > 20)
    return out, visible


def _misregistration(rng, img):
    """Shift the magenta separation inside a region by a few pixels."""
    h, w, _ = img.shape
    rh, rw = int(rng.integers(h // 5, h // 3)), int(rng.integers(w // 3, int(w * 0.7)))
    y0, x0 = int(rng.integers(0, h - rh)), int(rng.integers(0, w - rw))
    f = img.astype(np.float32)
    region = f[y0:y0 + rh, x0:x0 + rw]
    dx, dy = int(rng.choice([-1, 1]) * rng.integers(3, 7)), int(rng.choice([-1, 1]) * rng.integers(2, 6))
    # In RGB, magenta ink absorbs green: shifting the G channel shifts the magenta plate.
    shifted = region.copy()
    shifted[..., 1] = np.roll(np.roll(region[..., 1], dy, axis=0), dx, axis=1)
    out = f.copy()
    out[y0:y0 + rh, x0:x0 + rw] = shifted
    visible = np.zeros((h, w), bool)
    visible[y0:y0 + rh, x0:x0 + rw] = np.abs(shifted - region).max(axis=2) > 25
    # The defect is the fringe area; close small gaps so it is one region.
    visible = cv2.morphologyEx(visible.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    return out, visible


_MAKERS = {"streak": _streak, "banding": _banding, "spot": _spot, "misregistration": _misregistration}


def apply_drift(img: np.ndarray, channel: str, amount: float) -> np.ndarray:
    """Change one ink's density by ``amount`` (e.g. 0.12 = 12% more cyan)."""
    idx = {"C": 0, "M": 1, "Y": 2}[channel]             # C absorbs R, M absorbs G, Y absorbs B
    f = img.astype(np.float32)
    ink = 255 - f[..., idx]
    f[..., idx] = 255 - np.clip(ink * (1 + amount), 0, 255)
    return f


def inject_defects(rng, reference, n_defects=None, drift_prob=0.4):
    img = reference.astype(np.float32)
    defects: list[Defect] = []
    n = int(rng.integers(1, 4)) if n_defects is None else n_defects
    for cls in rng.choice(CLASSES, size=n, replace=True):
        img, mask = _MAKERS[str(cls)](rng, img)
        if mask.sum() >= 30:
            defects.append(Defect(str(cls), mask))
    drift = None
    if rng.random() < drift_prob:
        drift = {"channel": str(rng.choice(["C", "M", "Y"])),
                 "amount": float(rng.choice([-1, 1]) * rng.uniform(0.08, 0.25))}
        img = apply_drift(img, drift["channel"], drift["amount"])
    return np.clip(img, 0, 255).astype(np.uint8), defects, drift


# ----------------------------------------------------------------- scanning

def random_homography(rng, h, w, max_deg=1.5, max_shift=0.02, max_scale=0.02):
    angle = rng.uniform(-max_deg, max_deg)
    scale = 1 + rng.uniform(-max_scale, max_scale)
    tx, ty = rng.uniform(-max_shift, max_shift) * w, rng.uniform(-max_shift, max_shift) * h
    a = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    a[:, 2] += (tx, ty)
    hmat = np.vstack([a, [0, 0, 1]])
    hmat[2, :2] = rng.uniform(-2e-6, 2e-6, 2)            # a touch of perspective
    return hmat


def simulate_scan(rng, printed, homography):
    h, w, _ = printed.shape
    scan = cv2.warpPerspective(printed, homography, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(200, 200, 200))
    scan = cv2.GaussianBlur(scan.astype(np.float32), (0, 0), rng.uniform(0.4, 0.9))
    scan = scan * rng.uniform(0.97, 1.02) + rng.normal(0, 2.0, scan.shape)    # exposure + sensor noise
    return np.clip(scan, 0, 255).astype(np.uint8)


def make_job(seed: int, size=(1100, 800), n_defects=None, drift_prob=0.4) -> PrintJob:
    rng = np.random.default_rng(seed)
    ref = make_page(rng, size)
    printed, defects, drift = inject_defects(rng, ref, n_defects, drift_prob)
    hmat = random_homography(rng, *size)
    scan = simulate_scan(rng, printed, hmat)
    return PrintJob(ref, printed, scan, hmat, defects, drift)
