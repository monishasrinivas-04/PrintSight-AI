"""Write sample jobs for the dashboard: each is a reference PDF plus a scan of the printed sheet.

    python examples/make_samples.py            # -> examples/samples/<name>.pdf, <name>_scan.jpg
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from printsight.synth import make_job  # noqa: E402

# (seed, n_defects, drift probability), picked from the generator to show each case.
SAMPLES = {
    "banding_and_drift": (0, None, 1.0),
    "streaks_and_spots": (100, None, 0.0),
    "misregistration": (105, None, 0.0),
    "clean": (14, 0, 0.0),
}
WIDTH_MM = 210


def write_pdf(img: np.ndarray, path: Path) -> None:
    """Embed the reference image on a 210 mm wide page with the image's own aspect ratio."""
    doc = pymupdf.open()
    w_pt = WIDTH_MM / 25.4 * 72
    h_pt = w_pt * img.shape[0] / img.shape[1]
    page = doc.new_page(width=w_pt, height=h_pt)
    tmp = path.with_suffix(".png")
    Image.fromarray(img).save(tmp)
    page.insert_image(page.rect, filename=str(tmp))
    tmp.unlink()
    doc.save(path, deflate=True)


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, (seed, n, drift) in SAMPLES.items():
        job = make_job(seed, n_defects=n, drift_prob=drift)
        write_pdf(job.reference, out / f"{name}.pdf")
        Image.fromarray(job.scan).save(out / f"{name}_scan.jpg", quality=92)
        print(name, [d.cls for d in job.defects], job.drift)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "samples")
