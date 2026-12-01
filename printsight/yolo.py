"""Learned defect detector: YOLOv8 instance segmentation on a 3-channel 'evidence' image.

The model does not look at the scan alone. Each training image stacks three views of
the same aligned page into the R, G, B channels:

    R = the scan (grey, colour-corrected and aligned)
    G = the tolerant colour-difference map (where the scan disagrees with the PDF)
    B = the reference page (grey)

so the network can learn which differences are real defects and what kind they are,
instead of rediscovering the page layout. Labels come straight from the generator's
exact masks, in reference-page coordinates.

Training needs a GPU; see notebooks/train_yolo_colab.ipynb.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .align import align
from .color import fit_colour_correction
from .detect import Detection, tolerant_difference
from .synth import CLASSES, make_job


def evidence_image(reference: np.ndarray, corrected: np.ndarray, tol_de: np.ndarray) -> np.ndarray:
    scan_g = cv2.cvtColor(corrected, cv2.COLOR_RGB2GRAY)
    ref_g = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    diff = np.clip(tol_de * 6.0, 0, 255).astype(np.uint8)          # dE 0..42 -> 0..255
    return np.dstack([scan_g, diff, ref_g])


def _polygons(mask: np.ndarray, min_area: int = 12, close: int = 15):
    # Close small gaps so one physical defect becomes one polygon, not dozens of fragments.
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) < min_area:
            continue
        poly = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
        if len(poly) < 3:                      # 2 points would be read as a box, not a mask
            poly = c.reshape(-1, 2)
        if len(poly) >= 3:
            yield poly


def export_dataset(out: str | Path, train_seeds, val_seeds, size=(1100, 800)) -> Path:
    """Write a YOLO-seg dataset (images/, labels/, data.yaml) from synthetic jobs."""
    out = Path(out)
    for split, seeds in (("train", train_seeds), ("val", val_seeds)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            clean = seed % 7 == 0
            job = make_job(seed, size, n_defects=0 if clean else None, drift_prob=0.0 if clean else 0.4)
            al = align(job.reference, job.scan)
            corrected = fit_colour_correction(job.reference, al.aligned, al.valid)(al.aligned)
            img = evidence_image(job.reference, corrected, tolerant_difference(job.reference, corrected))
            h, w = img.shape[:2]
            cv2.imwrite(str(out / "images" / split / f"{seed}.png"), img[..., ::-1])
            lines = []
            for d in job.defects:
                for poly in _polygons(d.mask & al.valid):
                    pts = " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in poly)
                    lines.append(f"{d.cls_id} {pts}")
            (out / "labels" / split / f"{seed}.txt").write_text("\n".join(lines))
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
                    f"names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return yaml


def predict(model, reference: np.ndarray, corrected: np.ndarray, de_local: np.ndarray,
            conf: float = 0.25) -> list[Detection]:
    img = evidence_image(reference, corrected, tolerant_difference(reference, corrected))
    res = model.predict(img[..., ::-1], conf=conf, retina_masks=True, verbose=False)[0]
    out: list[Detection] = []
    if res.masks is None:
        return out
    h, w = reference.shape[:2]
    for m, c, s in zip(res.masks.data.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        mask = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        if mask.sum() < 10:
            continue
        ys, xs = np.nonzero(mask)
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        out.append(Detection(CLASSES[int(c)], mask, bbox, float(de_local[mask].mean()), float(s)))
    return out
