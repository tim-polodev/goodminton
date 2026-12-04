"""Tests for native 16:9 TrackNetV3 bands and tracklet orphan post-processing."""

from __future__ import annotations

import numpy as np

from goodminton.core.types import ShuttlePoint
from goodminton.shuttle.postprocess import clean_shuttle_track
from goodminton.shuttle.tracker import _build_crop_bands, _letterbox_patch


def test_native_16x9_bands_have_zero_padding() -> None:
    roi = (0, 0, 1080, 1920)
    bands = _build_crop_bands(roi, "native_16x9")
    assert len(bands) == 3
    dummy = np.zeros((1920, 1080, 3), dtype=np.uint8)
    for b in bands:
        x0, y0, x1, y1 = b
        assert (x1 - x0) == 1080
        assert (y1 - y0) == 608
        chw, meta = _letterbox_patch(dummy, b)
        assert chw.shape == (3, 288, 512)
        assert meta["pad_x"] == 0.0
        assert meta["pad_y"] == 0.0


def test_clean_shuttle_track_drops_orphan_flickers_and_bridges_arc() -> None:
    pts = [ShuttlePoint(frame_idx=i, timestamp_s=i / 30.0) for i in range(25)]

    # Continuous shuttle arc on frames 3..10 (with 1-frame gap at frame 6)
    for idx, (fx, fy) in [(3, (300, 900)), (4, (330, 880)), (5, (360, 865)), (7, (420, 845)), (8, (450, 840)), (9, (480, 842))]:
        pts[idx].visible = True
        pts[idx].x = float(fx)
        pts[idx].y = float(fy)
        pts[idx].confidence = 0.80

    # Isolated 1-frame racket flicker on frame 15 and weak 2-frame noise burst on frames 20..21
    pts[15].visible = True
    pts[15].x = 800.0
    pts[15].y = 1350.0
    pts[15].confidence = 0.85

    for idx in (20, 21):
        pts[idx].visible = True
        pts[idx].x = 150.0 + (idx - 20) * 10.0
        pts[idx].y = 1400.0
        pts[idx].confidence = 0.50

    cleaned = clean_shuttle_track(pts)
    assert cleaned[6].visible is True and cleaned[6].interpolated is True
    assert cleaned[15].visible is False
    assert cleaned[20].visible is False and cleaned[21].visible is False
    for idx in (3, 4, 5, 7, 8, 9):
        assert cleaned[idx].visible is True
