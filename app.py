"""PrintSight AI dashboard.

    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from printsight.advisor import Retriever, advise, build_agent
from printsight.align import AlignmentError
from printsight.pipeline import inspect
from printsight.render import load_image, load_reference
from printsight.synth import CLASSES

ROOT = Path(__file__).parent
SAMPLES = ROOT / "examples" / "samples"
WEIGHTS = ROOT / "models" / "best.pt"
COLOURS = {"streak": (230, 57, 70), "banding": (255, 183, 3), "spot": (33, 158, 188),
           "misregistration": (155, 93, 229)}

st.set_page_config(page_title="PrintSight AI", page_icon="🖨️", layout="wide")


@st.cache_resource
def agent():
    return build_agent(Retriever())


@st.cache_resource
def yolo_model():
    if not WEIGHTS.exists():
        return None
    from ultralytics import YOLO
    return YOLO(str(WEIGHTS))


def _boxes(d):
    """One box per band for banding (a single box would cover the whole page)."""
    if d.cls != "banding":
        return [d.bbox]
    rows, boxes, y = d.mask.any(axis=1), [], 0
    while y < len(rows):
        if rows[y]:
            e = y
            while e < len(rows) and rows[e]:
                e += 1
            xs = np.flatnonzero(d.mask[y:e].any(axis=0))
            boxes.append((int(xs.min()), y, int(xs.max() - xs.min() + 1), e - y))
            y = e
        else:
            y += 1
    return boxes


def overlay(aligned: np.ndarray, defects) -> np.ndarray:
    out = aligned.copy()
    for d in defects:
        colour = COLOURS[d.cls]
        tint = out[d.mask].astype(np.float32) * 0.35 + np.array(colour, np.float32) * 0.65
        out[d.mask] = tint.astype(np.uint8)
        for i, (x, y, w, h) in enumerate(_boxes(d)):
            cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), colour, 2)
            if i == 0:
                cv2.putText(out, d.cls, (x, max(12, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return out


def heat(de: np.ndarray, vmax: float = 20.0) -> np.ndarray:
    v = np.clip(de / vmax * 255, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(v, cv2.COLORMAP_INFERNO)[..., ::-1]


# ----------------------------------------------------------------- sidebar

st.sidebar.title("🖨️ PrintSight AI")
st.sidebar.caption("Compare a printed sheet with the PDF it came from.")

sample_names = sorted(p.stem for p in SAMPLES.glob("*.pdf")) if SAMPLES.exists() else []
source = st.sidebar.radio("Job", ["Try a sample", "Upload my own"], horizontal=True)

ref_bytes = scan_bytes = None
ref_name = ""
if source == "Try a sample" and sample_names:
    name = st.sidebar.selectbox("Sample job", sample_names,
                                format_func=lambda s: s.replace("_", " ").capitalize())
    ref_bytes, ref_name = (SAMPLES / f"{name}.pdf").read_bytes(), f"{name}.pdf"
    scan_bytes = (SAMPLES / f"{name}_scan.jpg").read_bytes()
else:
    ref_file = st.sidebar.file_uploader("Reference (PDF or image)", type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"])
    scan_file = st.sidebar.file_uploader("Scan or photo of the print", type=["png", "jpg", "jpeg", "tif", "tiff"])
    page = st.sidebar.number_input("PDF page", min_value=1, value=1)
    if ref_file and scan_file:
        ref_bytes, ref_name, scan_bytes = ref_file.getvalue(), ref_file.name, scan_file.getvalue()

with st.sidebar.expander("Settings"):
    threshold = st.slider("Defect sensitivity (ΔE threshold, lower = more sensitive)", 6.0, 24.0, 12.0, 0.5)
    tolerance = st.slider("Colour tolerance (ΔE00)", 1.0, 6.0, 3.0, 0.5)
    have_yolo = WEIGHTS.exists()
    use_yolo = st.checkbox("Use the trained YOLOv8 detector", value=False, disabled=not have_yolo,
                           help=None if have_yolo else "Train it with notebooks/train_yolo_colab.ipynb "
                                                       "and put best.pt in models/.")

# ----------------------------------------------------------------- main

st.title("PrintSight AI")
st.caption("Finds streaks, banding, spots, misregistration and colour drift by comparing the scan "
           "with the PDF, then tells the operator what to check.")

if not (ref_bytes and scan_bytes):
    st.info("Pick a sample job in the sidebar, or upload a reference PDF and a scan of the print.")
    st.stop()

try:
    reference, px_per_mm = load_reference(ref_bytes, ref_name, page=(page - 1) if source != "Try a sample" else 0)
    scan = load_image(scan_bytes)
except Exception as exc:
    st.error(f"Could not read the files: {exc}")
    st.stop()

with st.spinner("Aligning the scan and comparing colours…"):
    try:
        res = inspect(reference, scan, threshold=threshold, tolerance=tolerance,
                      yolo_model=yolo_model() if use_yolo else None, px_per_mm=px_per_mm)
    except AlignmentError as exc:
        st.error(f"Could not align the scan to the reference. {exc}")
        st.stop()

summary = res.summary()
badge = {"PASS": "🟢 PASS", "WARN": "🟡 CHECK", "FAIL": "🔴 FAIL"}[res.status]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Verdict", badge)
c2.metric("Local defects", sum(v["count"] for v in summary["defects"].values()))
c3.metric("Median ΔE00", f"{res.colour.median_de:.2f}", help="Colour difference over printed areas. "
          "About 1 is barely visible; 2 to 3 is visible side by side.")
c4.metric("Colour shift", res.colour.likely_ink.capitalize())
st.caption(f"Checked in {res.seconds:.1f} s · colour verdict: {res.colour.verdict} · detector: {res.detector}")

tab_def, tab_col, tab_side, tab_rep, tab_ask = st.tabs(
    ["Defects", "Colour difference", "Side by side", "Operator report", "Ask"])

with tab_def:
    left, right = st.columns([3, 2])
    left.image(overlay(res.alignment.aligned, res.defects), use_container_width=True,
               caption=f"Aligned scan with detections ({res.detector} detector)")
    with right:
        if not res.defects:
            st.success("No local defects found.")
        for cls in CLASSES:
            ds = [d for d in res.defects if d.cls == cls]
            if not ds:
                continue
            extra = ""
            info = summary["defects"][cls]
            if cls == "banding" and info.get("period_mm"):
                extra = f" · repeats every **{info['period_mm']} mm**"
            st.markdown(f"**{cls.capitalize()}** × {len(ds)}{extra}")
            st.caption(", ".join(f"{d.area} px at ({d.bbox[0]}, {d.bbox[1]}), ΔE00 {d.mean_de:.1f}" for d in ds[:4]))

with tab_col:
    a, b = st.columns(2)
    a.image(heat(res.de_raw), use_container_width=True, caption="ΔE00 before correction: shows overall colour drift")
    b.image(heat(res.de_local), use_container_width=True, caption="ΔE00 after removing the global shift: shows local damage")
    st.write(f"Shift in L\\*a\\*b\\* (scan minus PDF): **{res.colour.shift_lab}** · "
             f"95th percentile ΔE00 {res.colour.p95_de:.1f} · verdict: **{res.colour.verdict}**")

with tab_side:
    a, b = st.columns(2)
    a.image(reference, use_container_width=True, caption="Reference (from the PDF)")
    b.image(res.alignment.aligned, use_container_width=True,
            caption=f"Scan, aligned ({res.alignment.inliers} of {res.alignment.matches} keypoint matches kept)")

with tab_rep:
    state = advise(summary, agent=agent())
    st.markdown(state["report"])
    st.caption("Written by " + ("the configured LLM" if state["used_llm"] else "the retrieval template (no LLM configured)")
               + ", using only the knowledge base in printsight/kb.")
    report = {"file": ref_name, **summary, "report": state["report"],
              "sources": sorted({r["source"] for r in state["retrieved"]})}
    st.download_button("Download report (JSON)", json.dumps(report, indent=2), "printsight_report.json",
                       "application/json")

with tab_ask:
    q = st.text_input("Describe what you see on the press", placeholder="e.g. white lines running down every sheet")
    if q:
        ans = advise({"defects": {}, "colour": {}}, question=q, agent=agent())
        st.markdown(ans["report"])
