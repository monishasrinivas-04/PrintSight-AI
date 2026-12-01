import numpy as np

from printsight.synth import CLASSES, apply_drift, make_job


def test_jobs_are_reproducible():
    a, b = make_job(5), make_job(5)
    assert np.array_equal(a.scan, b.scan)
    assert [d.cls for d in a.defects] == [d.cls for d in b.defects]


def test_defect_masks_are_valid():
    for seed in range(10):
        job = make_job(seed)
        for d in job.defects:
            assert d.cls in CLASSES
            assert d.mask.shape == job.reference.shape[:2] and d.mask.any()


def test_clean_job_has_no_defects():
    job = make_job(3, n_defects=0, drift_prob=0.0)
    assert job.defects == [] and job.drift is None
    assert np.array_equal(job.reference, job.printed)


def test_drift_moves_the_right_channel():
    img = np.full((4, 4, 3), 128, np.uint8)
    out = apply_drift(img, "M", 0.2)                      # more magenta = less green light
    assert out[..., 1].mean() < 128 and out[..., 0].mean() == 128 and out[..., 2].mean() == 128
