"""End-to-end inspection: reference + scan -> alignment, colour report, defects."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .align import Alignment, align
from .color import ColourReport, colour_report, delta_e_map, fit_colour_correction
from .detect import Detection, banding_rows, classify, defect_map, tolerant_difference


@dataclass
class Inspection:
    alignment: Alignment
    colour: ColourReport
    de_raw: np.ndarray             # dE00 before colour correction (shows drift)
    de_local: np.ndarray           # dE00 after correction (shows local damage)
    defects: list[Detection] = field(default_factory=list)
    seconds: float = 0.0
    detector: str = "classical"
    px_per_mm: float | None = None
    scan_scale: float = 1.0          # factor the scan was resized by before alignment

    @property
    def status(self) -> str:
        if self.defects or self.colour.verdict == "out of tolerance":
            return "FAIL"
        return "WARN" if self.colour.verdict == "visible" else "PASS"

    def summary(self) -> dict:
        defects: dict[str, dict] = {}
        for d in self.defects:
            entry = defects.setdefault(d.cls, {"count": 0})
            entry["count"] += 1
            if d.cls == "banding":
                period = band_period_px(d.mask)
                if period:
                    entry["period_px"] = round(period, 1)
                    if self.px_per_mm:
                        entry["period_mm"] = round(period / self.px_per_mm, 1)
        return {
            "status": self.status,
            "detector": self.detector,
            "defects": defects,
            "colour": {"median_dE00": round(self.colour.median_de, 2), "p95_dE00": round(self.colour.p95_de, 2),
                       "shift_Lab": self.colour.shift_lab, "likely_cause": self.colour.likely_ink,
                       "verdict": self.colour.verdict},
            "alignment": {"matches": self.alignment.matches, "inliers": self.alignment.inliers},
            "seconds": round(self.seconds, 2),
        }


def band_period_px(mask: np.ndarray) -> float | None:
    """Median distance between band centres, if there are at least two bands."""
    rows = mask.any(axis=1)
    centres, y = [], 0
    while y < len(rows):
        if rows[y]:
            e = y
            while e < len(rows) and rows[e]:
                e += 1
            centres.append((y + e - 1) / 2)
            y = e
        else:
            y += 1
    return float(np.median(np.diff(centres))) if len(centres) >= 2 else None


def match_scale(reference: np.ndarray, scan: np.ndarray) -> np.ndarray:
    """Bring a scan to roughly the reference's resolution so keypoints match well."""
    ratio = reference.shape[1] / scan.shape[1]
    if abs(ratio - 1) < 0.05:
        return scan
    interp = cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC
    return cv2.resize(scan, None, fx=ratio, fy=ratio, interpolation=interp)


def inspect(reference: np.ndarray, scan: np.ndarray, threshold: float = 12.0,
            tolerance: float = 3.0, yolo_model=None, px_per_mm: float | None = None) -> Inspection:
    t0 = time.perf_counter()
    scaled = match_scale(reference, scan)
    al = align(reference, scaled)
    de_raw = delta_e_map(reference, al.aligned)
    colour = colour_report(reference, al.aligned, al.valid, tolerance)
    corrected = fit_colour_correction(reference, al.aligned, al.valid)(al.aligned)
    de_local = delta_e_map(reference, corrected)
    de_local[~al.valid] = 0

    if yolo_model is not None:
        from .yolo import predict
        defects, name = predict(yolo_model, reference, corrected, de_local), "yolov8-seg"
    else:
        tol = tolerant_difference(reference, corrected)
        bands = banding_rows(reference, corrected, al.valid)
        defects = classify(defect_map(tol, al.valid, threshold), de_local, reference, bands=bands,
                           strength=tol, min_spot_strength=threshold * 1.35)
        name = "classical"
    return Inspection(al, colour, de_raw, de_local, defects, time.perf_counter() - t0, name, px_per_mm,
                      scaled.shape[1] / scan.shape[1])
