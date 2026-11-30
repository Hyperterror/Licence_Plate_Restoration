"""The demo's computation path (no window, no OCR)."""

from __future__ import annotations

import numpy as np

from demo.app import METHODS, choose_params, run_case


def test_run_case_synthetic_true_kernel() -> None:
    panels = run_case("synthetic", 3, 6, 20.0, 0.0, 30.0, "true", ocr=False)
    assert len(panels) == 2 + len(METHODS)              # clean, degraded, one per method
    assert panels[0].psnr is None                       # no PSNR of the clean plate
    for p in panels[1:]:
        assert np.isfinite(p.psnr)
        assert p.image.min() >= 0 and p.image.max() <= 1
    # with the true kernel, deconvolution beats the degraded image in PSNR
    by = {p.title.split(" ")[0]: p.psnr for p in panels}
    assert by["cls"] > by["degraded"] + 3


def test_run_case_captured_and_params() -> None:
    panels = run_case("captured", 0, 0, 0.0, 0.0, 30.0, "disk", ocr=False)
    assert all(p.psnr is None for p in panels)          # no clean reference
    params = choose_params("captured", 0, 0.0, 30.0, "disk")
    assert params["cls"] == 1.0                         # frozen disc-kernel CLS choice
    syn = choose_params("synthetic", 8, 0.0, 30.0, "true")
    assert set(METHODS) <= set(syn)
    if "tv" in METHODS:                                 # every TV code must decode
        from license_plate_restoration.tv_deconv import decode_tv
        for p in (params, syn, choose_params("captured", 0, 0.0, 30.0, "estimated")):
            decode_tv(p["tv"])
        assert decode_tv(params["tv"]) == (0.01, 10)    # captured disc-kernel TV choice
