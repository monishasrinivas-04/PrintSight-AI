# PrintSight AI: Print-Quality Inspection

PrintSight compares a scan of a printed sheet with the PDF it was printed from. It finds **streaks, banding, spots, misregistration and colour drift**, measures colour accuracy with **CIEDE2000**, and writes the press operator a short report on the likely cause and what to check, grounded in a troubleshooting knowledge base.

![PrintSight dashboard](docs/dashboard.png)

## What it does

| Step | Technique |
| --- | --- |
| Align the scan to the PDF | ORB keypoints + RANSAC homography, refined to sub-pixel accuracy with ECC |
| Measure colour | CIELAB and CIEDE2000 (ΔE00); the direction of the shift names the likely ink ("more yellow") |
| Separate drift from damage | A robust colour correction removes the page-wide shift, so local defects stand out |
| Find local defects | Misalignment-tolerant colour difference (each pixel compared with the best match within ±2 px), then shape rules; a row-median profile for faint banding |
| Learned detector | YOLOv8 instance segmentation on a 3-channel evidence image (scan, difference, reference), trained on synthetic defects ([Colab notebook](notebooks/train_yolo_colab.ipynb)) |
| Explain | A LangGraph agent (plan, retrieve, write) that answers only from the knowledge base in [`printsight/kb`](printsight/kb) and cites the source file. Uses an LLM if one is configured, otherwise assembles the report from the retrieved sections |
| Diagnose banding | Measures the band period in millimetres: on toner presses it matches the circumference of the faulty roller |

## Results

All numbers come from `python evaluate.py`, which generates pages with known defects so every pixel of ground truth is exact. Tuning used only the **dev** pages (seeds 0–99). The **test** pages (seeds 10,000–10,199) were evaluated once at the end. *Realistic* mode puts every page through a real PDF render and a JPEG-compressed scan at a different resolution.

**Classical detector, held-out test set (200 pages, 29 clean):**

| | In-memory | Realistic (PDF + JPEG) |
| --- | --- | --- |
| Defects found (recall) | 90% | 90% |
| Detections that are real (precision) | 70% | 62% |
| &nbsp;&nbsp;streak: recall / precision | 76% / 57% | 76% / 44% |
| &nbsp;&nbsp;banding: recall / precision | 100% / 76% | 100% / 74% |
| &nbsp;&nbsp;spot: recall / precision | 83% / 63% | 83% / 54% |
| &nbsp;&nbsp;misregistration: recall / precision | 96% / 96% | 96% / 94% |
| Clean pages wrongly flagged | 0% | 14% (4 of 29) |
| Colour drift caught | 100% | 100% |
| Drift traced to the right ink and direction | 100% | 100% |
| Alignment error, mean / 95th percentile | 0.585 / 2.021 px | 0.646 / 2.121 px |
| Time per page (2-core CPU) | 1.09 s | 1.11 s |

On the dev pages realistic mode had 6% false alarms. On test it rose to 14%; that number was not tuned away. The weakest class is streaks (44% precision in realistic mode).

Matching rules: a prediction is correct if at least 30% of it lies within 7 px of a real defect of the same class; a real defect counts as found if predictions of its class cover at least 20% of it.

**Operator assistant:** typical complaints written in plain language ("everything looks a bit cooler than yesterday") are routed to the right knowledge-base topic in **19 of 20** held-out questions (23 of 25 on the dev questions). Before the knowledge base gained an "Also described as" section with common operator wording, this was 12 of 20. The same person wrote the vocabulary and the questions, so a fairer test is 20 questions written by someone else.

**YOLOv8 detector:** run [`notebooks/train_yolo_colab.ipynb`](notebooks/train_yolo_colab.ipynb) on a free Colab GPU (about 30–40 min). It trains on 1,500 synthetic pages and reports on the same 200 test pages, so the two detectors can be compared directly.

## Quick start

```bash
pip install -r requirements.txt
python examples/make_samples.py          # sample PDFs + scans in examples/samples/
streamlit run app.py                     # pick a sample job in the sidebar
pytest -q                                # 19 tests
python evaluate.py --split dev           # or --split test, --realistic
```

To have an LLM write the operator report (optional, e.g. with [Ollama](https://ollama.com)):

```bash
export PRINTSIGHT_LLM_BASE_URL=http://localhost:11434/v1
export PRINTSIGHT_LLM_MODEL=qwen2.5:3b
```

## Project layout

```
printsight/
  synth.py      synthetic pages, defects with exact masks, scanner simulation
  align.py      ORB + RANSAC + ECC registration
  color.py      CIELAB, CIEDE2000, colour report and correction
  detect.py     tolerant difference, banding rows, defect classification
  pipeline.py   end to end: reference + scan -> inspection
  yolo.py       evidence image, YOLO dataset export, inference
  advisor.py    LangGraph agent + TF-IDF retrieval over kb/
  render.py     PDF and image loading
  kb/           troubleshooting notes: streak, banding, spot, misregistration, colour drift
app.py          Streamlit dashboard
evaluate.py     metrics on dev / test pages
train_yolo.py   dataset export + YOLOv8-seg training
tests/          unit and end-to-end tests, operator question sets
```

## Why these choices

- **Synthetic data:** no public dataset pairs print defects with their source PDFs. Generating defects gives pixel-exact masks, and the realistic mode checks that results survive real file handling.
- **CIEDE2000 instead of RGB difference:** RGB distances don't match what people see. ΔE00 is the print industry's standard tolerance measure.
- **Tolerant difference:** after alignment, text edges still move by a pixel, and a plain difference flags every letter. Comparing with the best match within ±2 px removes that while keeping plate shifts of 3 px or more.
- **Row medians for banding:** a 15% density change is faint per pixel but consistent along a row; the median ignores streaks and spots crossing the row.

## Limitations

- Trained and tested on synthetic pages; real presses produce subtler and more varied defects. The next step is a small set of real printed and scanned sheets.
- Scanner RGB is not a calibrated colour measurement. Production systems use inline spectrophotometers.
- The classical detector confuses some streak fragments with spots; the learned detector is meant to fix this.
- The knowledge base is a short, generic guide, not a specific press's service manual.

## License

MIT
