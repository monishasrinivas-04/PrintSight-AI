import cv2
import numpy as np
import pytest

from printsight.align import AlignmentError, align, corner_error
from printsight.color import colour_report, delta_e_map
from printsight.detect import banding_rows, tolerant_difference
from printsight.pipeline import band_period_px, inspect
from printsight.synth import apply_drift, make_job


@pytest.fixture(scope="module")
def clean():
    return make_job(21, n_defects=0, drift_prob=0.0)


def test_alignment_is_subpixel_on_average(clean):
    al = align(clean.reference, clean.scan)
    assert corner_error(al.homography, clean.homography, clean.reference.shape) < 2.0


def test_alignment_rejects_unrelated_images(clean):
    noise = np.random.default_rng(0).integers(0, 255, clean.reference.shape, dtype=np.uint8)
    with pytest.raises(AlignmentError):
        align(clean.reference, cv2.GaussianBlur(noise, (0, 0), 8))


def test_clean_page_passes(clean):
    res = inspect(clean.reference, clean.scan)
    assert res.status == "PASS" and res.defects == []


def test_delta_e_identity_is_zero():
    img = make_job(1).reference
    assert float(delta_e_map(img, img).max()) == pytest.approx(0, abs=1e-4)


def test_tolerant_difference_ignores_one_pixel_shift():
    ref = make_job(2).reference
    shifted = np.roll(ref, 1, axis=1)
    plain = delta_e_map(ref, shifted)
    tol = tolerant_difference(ref, shifted, sigma=0)
    assert np.percentile(tol, 99) < 0.2 * np.percentile(plain, 99)


def test_colour_drift_is_measured_and_attributed():
    ref = make_job(4, n_defects=0, drift_prob=0.0).reference
    valid = np.ones(ref.shape[:2], bool)
    drifted = np.clip(apply_drift(ref, "Y", 0.25), 0, 255).astype(np.uint8)
    rep = colour_report(ref, drifted, valid)
    assert rep.verdict != "within tolerance"
    assert rep.likely_ink == "more yellow"


def test_banding_rows_find_bands_and_period():
    ref = make_job(6, n_defects=0, drift_prob=0.0).reference
    banded = ref.astype(np.float32)
    for y in range(100, ref.shape[0], 150):              # 15 rows darker every 150 px
        banded[y:y + 15] = 255 - (255 - banded[y:y + 15]) * 1.2
    banded = np.clip(banded, 0, 255).astype(np.uint8)
    mask = banding_rows(ref, banded, np.ones(ref.shape[:2], bool))
    assert mask.any()
    assert band_period_px(mask) == pytest.approx(150, abs=5)


@pytest.mark.parametrize("seed,cls", [(100, "streak"), (105, "misregistration"), (0, "banding")])
def test_known_defects_are_found(seed, cls):
    job = make_job(seed)
    assert cls in {d.cls for d in job.defects}
    res = inspect(job.reference, job.scan)
    assert cls in {d.cls for d in res.defects}
