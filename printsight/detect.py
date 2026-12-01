"""Find and label local print defects on an aligned, colour-corrected scan.

This is the classical baseline: threshold the CIEDE2000 difference map, clean it up
with morphology, split it into connected regions, and label each region from its
shape. ``yolo.py`` provides the learned detector; ``evaluate.py`` compares the two.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .synth import CLASSES


@dataclass
class Detection:
    cls: str
    mask: np.ndarray            # bool, reference coordinates
    bbox: tuple                 # x, y, w, h
    mean_de: float
    score: float = 1.0

    @property
    def area(self) -> int:
        return int(self.mask.sum())


def tolerant_difference(reference: np.ndarray, test: np.ndarray, radius: int = 2,
                        sigma: float = 0.8) -> np.ndarray:
    """Colour difference that forgives small misalignment and scanner blur.

    Each test pixel is compared with the best-matching reference pixel within
    +/- ``radius`` pixels, after blurring the reference like a scanner would.
    Text edges that moved by a pixel then score near zero, while real damage
    (and plate shifts of 3+ px) still stand out. Uses Euclidean Lab distance
    (dE76) because it is evaluated many times; reporting uses CIEDE2000.
    """
    from .color import to_lab

    ref = cv2.GaussianBlur(reference, (0, 0), sigma) if sigma > 0 else reference
    lab_r, lab_t = to_lab(ref), to_lab(test)
    h, w, _ = lab_r.shape
    pad = np.pad(lab_r, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    best = np.full((h, w), np.inf, np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = pad[radius + dy: radius + dy + h, radius + dx: radius + dx + w]
            np.minimum(best, np.sqrt(((lab_t - shifted) ** 2).sum(axis=2)), out=best)
    return best


def defect_map(tol_de: np.ndarray, valid: np.ndarray, threshold: float = 12.0) -> np.ndarray:
    """Binary map of pixels that differ visibly from every nearby reference pixel."""
    m = (cv2.medianBlur(tol_de.astype(np.float32), 3) > threshold) & valid
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return m.astype(bool)


def banding_rows(reference: np.ndarray, test: np.ndarray, valid: np.ndarray,
                 min_shift: float = 3.0, min_rows: int = 5, max_rows: int = 40) -> np.ndarray:
    """Mask of horizontal bands where ink density changed along whole rows.

    A 15% density change is faint pixel by pixel but consistent along a row. For every
    row with enough printed content we take the *median* lightness change (dL*), which
    ignores streaks and spots crossing the row, and flag runs of 5-40 rows whose median
    differs from the page's typical row by more than ``min_shift`` L* units. On the dev
    set, real bands shift by >= 5.5 and 90% of band-free pages stay below 0.75.
    """
    from .color import to_lab

    dl = to_lab(test)[..., 0] - to_lab(reference)[..., 0]
    content = valid & (np.abs(reference.astype(np.int16) - 245).max(axis=2) > 30)
    # Measure only smooth interior areas: at block borders and in text, a 1 px blur
    # or JPEG shift changes lightness along a whole row and would look like a band.
    gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    near_edge = cv2.dilate(cv2.Canny(gray, 30, 90), np.ones((7, 7), np.uint8)) > 0
    content &= ~near_edge
    h, w = dl.shape
    rows = np.full(h, np.nan, np.float32)
    for y in np.flatnonzero(content.sum(axis=1) >= 0.25 * w):
        rows[y] = np.median(dl[y][content[y]])
    use = ~np.isnan(rows)
    if use.sum() < 20:
        return np.zeros((h, w), bool)
    flagged = use & (np.abs(np.nan_to_num(rows) - np.median(rows[use])) > min_shift)
    keep = np.zeros(h, bool)
    y = 0
    while y < h:
        if flagged[y]:
            e = y
            while e < h and flagged[e]:
                e += 1
            if min_rows <= e - y <= max_rows:
                keep[y:e] = True
            y = e
        else:
            y += 1
    return keep[:, None] & content


def _components(binary: np.ndarray, min_area: int):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    return [(labels == i, tuple(int(v) for v in stats[i, :4]), int(stats[i, 4]))
            for i in range(1, n) if stats[i, 4] >= min_area]


def classify(binary: np.ndarray, de: np.ndarray, reference: np.ndarray,
             min_area: int = 30, bands: np.ndarray | None = None,
             strength: np.ndarray | None = None, min_spot_strength: float = 16.0) -> list[Detection]:
    h, w = binary.shape
    if bands is not None and bands.any():
        binary = binary & ~bands                      # band pixels are handled as one defect below
    gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    near_edge = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((9, 9), np.uint8)) > 0

    comps = _components(binary, min_area)
    labels: list[str | None] = [None] * len(comps)

    # 1. Streaks: tall, thin vertical runs. Segments in the same column are one streak.
    for i, (_, (x, y, bw, bh), _) in enumerate(comps):
        if bw <= 12 and bh >= 6 * bw and bh >= 40:
            labels[i] = "streak"

    # 2. Banding: flat horizontal pieces that line up across a large part of the page width.
    flat = [i for i, (_, (x, y, bw, bh), _) in enumerate(comps)
            if labels[i] is None and bh <= 45 and bw >= 2.5 * bh]
    rows: dict[int, list[int]] = {}
    for i in flat:
        _, (x, y, bw, bh), _ = comps[i]
        key = next((k for k in rows if abs(k - (y + bh / 2)) <= 12), int(y + bh / 2))
        rows.setdefault(key, []).append(i)
    for members in rows.values():
        xs = [comps[i][1][0] for i in members]
        xe = [comps[i][1][0] + comps[i][1][2] for i in members]
        if max(xe) - min(xs) >= 0.35 * w:
            for i in members:
                labels[i] = "banding"

    # 3. Spots: small and compact. 4. Misregistration: larger regions hugging edges.
    for i, (mask, (x, y, bw, bh), area) in enumerate(comps):
        if labels[i]:
            continue
        extent = area / float(bw * bh)
        if max(bw, bh) <= 45 and extent >= 0.35:
            # Real spots are solid ink or voids (strong contrast). Faint specks just over
            # the threshold are JPEG and resampling noise, so they are dropped.
            if strength is None or strength[mask].mean() >= min_spot_strength:
                labels[i] = "spot"
        elif near_edge[mask].mean() >= 0.6 and area >= 150:
            labels[i] = "misregistration"

    # Merge pieces of the same physical defect into one detection.
    groups: dict[tuple, list[int]] = {}
    for i, lab in enumerate(labels):
        if lab is None:
            continue
        _, (x, y, bw, bh), _ = comps[i]
        if lab == "streak":
            key = ("streak", next((k[1] for k in groups if k[0] == "streak" and abs(k[1] - (x + bw / 2)) <= 8),
                                  round(x + bw / 2)))
        elif lab == "banding":
            key = ("banding", 0)                       # periodic bands are one defect
        elif lab == "misregistration":
            key = ("misregistration", 0)               # one shifted plate region
        else:
            key = ("spot", i)
        groups.setdefault(key, []).append(i)

    out = []
    for (lab, _), members in groups.items():
        mask = np.zeros_like(binary)
        for i in members:
            mask |= comps[i][0]
        ys, xs = np.nonzero(mask)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        out.append(Detection(lab, mask, bbox, float(de[mask].mean())))
    if bands is not None and bands.sum() >= min_area:
        existing = next((d for d in out if d.cls == "banding"), None)
        if existing is not None:
            existing.mask |= bands
        else:
            ys, xs = np.nonzero(bands)
            out.append(Detection("banding", bands.copy(),
                                 (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1),
                                  int(ys.max() - ys.min() + 1)), float(de[bands].mean())))
    out = _absorb_fragments(out)
    assert all(d.cls in CLASSES for d in out)
    return out


def _absorb_fragments(dets: list[Detection], pad: int = 40) -> list[Detection]:
    """Small 'spots' that belong to a larger defect are pieces of it, not new defects.

    * a light streak is only visible where it crosses print, so it breaks into short
      pieces stacked in one column;
    * a shifted plate leaves fringes scattered around its region;
    * bands cross the page in rows.
    """
    big = [d for d in dets if d.cls in ("streak", "misregistration", "banding")]
    keep = []
    for d in dets:
        if d.cls != "spot":
            keep.append(d)
            continue
        x, y, w, h = d.bbox
        cx, cy = x + w / 2, y + h / 2
        host = None
        for b in big:
            bx, by, bw, bh = b.bbox
            if b.cls == "streak" and w <= 14 and abs(cx - (bx + bw / 2)) <= 8:
                host = b
            elif b.cls == "misregistration" and bx - pad <= cx <= bx + bw + pad and by - pad <= cy <= by + bh + pad:
                host = b
            elif b.cls == "banding" and b.mask[max(0, int(cy) - 3): int(cy) + 4].any():
                host = b
            if host:
                break
        if host is None:
            keep.append(d)
        else:
            host.mask |= d.mask
    return keep
