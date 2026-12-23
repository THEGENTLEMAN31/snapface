"""Tests du showreel : découpage temporel, zoom Ken Burns, rendu MP4."""
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from snapface.config import Config
from snapface.demo import (INTRO, OUTRO, KenBurns, make_showreel, segment_at,
                           timeline, total_duration)

TMP = Path("/tmp/opencode/sftest")
EFFECTS = ["identity", "bulge", "swirl"]


def _photo() -> np.ndarray:
    TMP.mkdir(parents=True, exist_ok=True)
    dst = TMP / "lena.jpg"
    if not dst.exists():
        url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg"
        try:
            urllib.request.urlretrieve(url, dst)
        except Exception:
            pytest.skip("photo de test indisponible")
    img = cv2.imread(str(dst))
    if img is None:
        pytest.skip("photo illisible")
    return img


def test_timeline_covers_every_effect_in_order():
    segs = timeline(EFFECTS, per_effect=3.0)
    assert [s.effect for s in segs if s.phase == "warp"] == EFFECTS
    assert segs[0].start == INTRO
    for a, b in zip(segs, segs[1:]):
        assert a.end == pytest.approx(b.start)
    assert total_duration(segs) == pytest.approx(INTRO + OUTRO + 3.0 * len(EFFECTS))


def test_timeline_phases_are_contiguous_per_effect():
    segs = timeline(["bulge"], per_effect=3.0)
    assert [s.phase for s in segs] == ["grid", "warp", "split"]
    mid = (segs[1].start + segs[1].end) / 2
    assert segment_at(segs, mid).phase == "warp"
    assert segment_at(segs, 0.0) is None


def test_ken_burns_returns_requested_size():
    img = _photo()
    ken = KenBurns(img, (320, 180))
    a, b = ken.frame(0.0), ken.frame(1.0)
    assert a.shape == (180, 320, 3) and b.shape == (180, 320, 3)
    assert not np.array_equal(a, b), "le plan doit bouger"


def test_showreel_renders_a_readable_mp4(tmp_path: Path):
    img = _photo()
    size = (320, 180)
    ken = KenBurns(img, size)
    out = tmp_path / "reel.mp4"
    cfg = Config(clean=True, device="cpu", crop_size=128)
    path = make_showreel(cfg, lambda i, t: ken.frame(i / 200.0), out, size=size,
                         fps=20.0, per_effect=0.4, effects=EFFECTS)
    assert path.exists() and path.stat().st_size > 5000
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[:2] == (180, 320)
    expected = total_duration(timeline(EFFECTS, 0.4)) * 20.0
    assert abs(n - expected) <= 3, f"{n} frames au lieu de {expected:.0f}"
