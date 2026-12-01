"""Measure PrintSight on synthetic jobs with known defects.

    python evaluate.py --split dev            # for tuning (seeds 0-99)
    python evaluate.py --split test           # held out: run once, report these numbers

Writes results/<split>_metrics.json and results/<split>_metrics.md.

Matching rules (defects can be thin, so overlap is measured with a small tolerance):
* a predicted defect is correct if >= 30% of its pixels fall within 7 px of a
  ground-truth defect of the same class;
* a ground-truth defect is found if predictions of its class cover >= 20% of it;
* 15% of pages are clean (no defects, no drift) to measure false alarms.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from printsight.align import corner_error
from printsight.pipeline import inspect
from printsight.synth import CLASSES, make_job

SPLITS = {"dev": range(0, 100), "test": range(10_000, 10_200)}
KERNEL = np.ones((15, 15), np.uint8)                  # 7 px tolerance each side


def job_for(seed: int):
    clean = seed % 7 == 0                             # ~15% clean pages
    return make_job(seed, n_defects=0 if clean else None, drift_prob=0.0 if clean else 0.4)


def realistic(job, dpi: int = 100):
    """Round-trip like real files: reference through a PDF render, scan through JPEG.

    The PDF is rendered at a different resolution than the scan, so the pipeline also
    has to rescale; ground-truth masks are resized to the rendered reference.
    """
    import io

    import pymupdf
    from PIL import Image

    from printsight.render import render_pdf

    doc = pymupdf.open()
    w_pt = 210 / 25.4 * 72
    page = doc.new_page(width=w_pt, height=w_pt * job.reference.shape[0] / job.reference.shape[1])
    buf = io.BytesIO(); Image.fromarray(job.reference).save(buf, "PNG")
    page.insert_image(page.rect, stream=buf.getvalue())
    ref, px_per_mm = render_pdf(doc.tobytes(), 0, dpi)
    buf = io.BytesIO(); Image.fromarray(job.scan).save(buf, "JPEG", quality=90)
    scan = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    h, w = ref.shape[:2]
    for d in job.defects:
        d.mask = cv2.resize(d.mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    sx, sy = job.reference.shape[1] / w, job.reference.shape[0] / h
    # ground-truth homography now maps rendered-reference pixels to scan pixels
    job.homography = job.homography @ np.diag([sx, sy, 1.0])
    job.reference, job.scan = ref, scan
    return job, px_per_mm


def evaluate(seeds, threshold: float, yolo_model=None, real: bool = False) -> dict:
    pred_ok = defaultdict(int); pred_all = defaultdict(int)
    gt_found = defaultdict(int); gt_all = defaultdict(int)
    clean_pages = clean_alarms = bad_pages = bad_caught = 0
    drift_pages = drift_flagged = drift_ink_ok = 0
    no_drift_pages = no_drift_flagged = 0
    corner, secs, failures = [], [], 0

    for seed in seeds:
        job = job_for(seed)
        if real:
            job, _ = realistic(job)
        try:
            res = inspect(job.reference, job.scan, threshold=threshold, yolo_model=yolo_model)
        except Exception:
            failures += 1
            continue
        secs.append(res.seconds)
        # Alignment is measured against the scan as given (before the pipeline's rescale).
        h_est = res.alignment.homography @ np.diag([res.scan_scale, res.scan_scale, 1.0])
        corner.append(corner_error(h_est, job.homography, job.reference.shape))

        gt_by_cls = defaultdict(lambda: np.zeros(job.reference.shape[:2], bool))
        for d in job.defects:
            gt_by_cls[d.cls] |= d.mask
        near = {c: cv2.dilate(m.astype(np.uint8), KERNEL).astype(bool) for c, m in gt_by_cls.items()}
        pred_by_cls = defaultdict(lambda: np.zeros(job.reference.shape[:2], bool))

        for p in res.defects:
            pred_all[p.cls] += 1
            pred_by_cls[p.cls] |= p.mask
            if p.cls in near and near[p.cls][p.mask].mean() >= 0.3:
                pred_ok[p.cls] += 1
        for d in job.defects:
            gt_all[d.cls] += 1
            cover = cv2.dilate(pred_by_cls[d.cls].astype(np.uint8), KERNEL).astype(bool)
            if cover[d.mask].mean() >= 0.2:
                gt_found[d.cls] += 1

        if not job.defects and job.drift is None:
            clean_pages += 1
            clean_alarms += int(res.status != "PASS")
        if job.defects:
            bad_pages += 1
            bad_caught += int(bool(res.defects))
        if job.drift:
            drift_pages += 1
            flagged = res.colour.verdict != "within tolerance"
            drift_flagged += int(flagged)
            ink = {"C": "cyan", "M": "magenta", "Y": "yellow"}[job.drift["channel"]]
            word = "more" if job.drift["amount"] > 0 else "less"
            drift_ink_ok += int(res.colour.likely_ink == f"{word} {ink}")
        else:
            no_drift_pages += 1
            no_drift_flagged += int(res.colour.verdict != "within tolerance")

    def ratio(a, b):
        return round(a / b, 3) if b else None

    per_class = {c: {"precision": ratio(pred_ok[c], pred_all[c]), "recall": ratio(gt_found[c], gt_all[c]),
                     "predicted": pred_all[c], "ground_truth": gt_all[c]} for c in CLASSES}
    tp, pa = sum(pred_ok.values()), sum(pred_all.values())
    gf, ga = sum(gt_found.values()), sum(gt_all.values())
    return {
        "pages": len(list(seeds)), "failed_alignments": failures, "mode": "pdf+jpeg" if real else "in-memory",
        "detector": "yolov8-seg" if yolo_model is not None else "classical", "threshold": threshold,
        "defects": {"precision": ratio(tp, pa), "recall": ratio(gf, ga), "per_class": per_class},
        "pages_with_defects_flagged": ratio(bad_caught, bad_pages),
        "clean_pages_false_alarm": ratio(clean_alarms, clean_pages), "clean_pages": clean_pages,
        "colour": {"drift_flagged": ratio(drift_flagged, drift_pages),
                   "ink_and_direction_correct": ratio(drift_ink_ok, drift_pages),
                   "false_drift_flags": ratio(no_drift_flagged, no_drift_pages), "drift_pages": drift_pages},
        "alignment_px": {"mean": round(float(np.mean(corner)), 3), "p95": round(float(np.percentile(corner, 95)), 3)},
        "seconds_per_page": round(float(np.mean(secs)), 2),
    }


def to_markdown(r: dict, split: str) -> str:
    d = r["defects"]
    lines = [f"**{split} set, {r['mode']}:** {r['pages']} synthetic pages ({r['clean_pages']} clean), "
             f"detector: {r['detector']}.", "",
             "| Defect | Precision | Recall | Predicted | Ground truth |", "| --- | --- | --- | --- | --- |"]
    for c, m in d["per_class"].items():
        lines.append(f"| {c} | {m['precision']} | {m['recall']} | {m['predicted']} | {m['ground_truth']} |")
    lines.append(f"| **all** | **{d['precision']}** | **{d['recall']}** | | |")
    c = r["colour"]
    lines += ["", "| Check | Result |", "| --- | --- |",
              f"| Pages with defects flagged | {r['pages_with_defects_flagged']} |",
              f"| False alarms on clean pages | {r['clean_pages_false_alarm']} |",
              f"| Colour drift flagged (drifted pages) | {c['drift_flagged']} |",
              f"| Drift attributed to the right ink and direction | {c['ink_and_direction_correct']} |",
              f"| Drift wrongly flagged (no drift) | {c['false_drift_flags']} |",
              f"| Alignment error, mean / p95 (px) | {r['alignment_px']['mean']} / {r['alignment_px']['p95']} |",
              f"| Time per page (s, 2-core CPU) | {r['seconds_per_page']} |",
              f"| Alignment failures | {r['failed_alignments']} |"]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--threshold", type=float, default=12.0)
    p.add_argument("--yolo", help="path to trained YOLOv8-seg weights (best.pt)")
    p.add_argument("--limit", type=int, help="evaluate only the first N pages")
    p.add_argument("--realistic", action="store_true",
                   help="round-trip each page through a PDF render and a JPEG scan")
    a = p.parse_args()

    model = None
    if a.yolo:
        from ultralytics import YOLO
        model = YOLO(a.yolo)
    seeds = list(SPLITS[a.split])[: a.limit]
    t = time.time()
    r = evaluate(seeds, a.threshold, model, a.realistic)
    out = Path("results"); out.mkdir(exist_ok=True)
    tag = f"{a.split}_{r['detector']}" + ("_realistic" if a.realistic else "")
    (out / f"{tag}_metrics.json").write_text(json.dumps(r, indent=2))
    md = to_markdown(r, a.split)
    (out / f"{tag}_metrics.md").write_text(md)
    print(md, f"\n({time.time() - t:.0f} s)")


if __name__ == "__main__":
    main()
