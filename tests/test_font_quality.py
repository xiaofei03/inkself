"""Regression tests for problems seen in real handwriting (no photos needed).

  * writer puts every letter above the printed guide line  -> descenders must still descend
  * a speck of ink next to a letter in its cell             -> must not widen the glyph
  * OS/2 code pages / style bits left empty                 -> Office apps hide the font

Run:  python tests/test_font_quality.py      (or pytest tests/test_font_quality.py)"""
import os
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fontTools.ttLib import TTFont

from engine import qa
from engine.build import XH, BuildOptions, build_font
from engine.charset import CHARS
from engine.samples import GlyphSample, drop_stray_ink, prepare_samples
from engine.template import BASE_Y, CELL_H, CELL_W, COLS, LABEL_H

FONT, SCALE, THICK = cv2.FONT_HERSHEY_SIMPLEX, 2.0, 5
LIFT = 30                         # the writer writes this many px above the printed line


def _cell(ch: str, lift: int, speck: bool = False) -> np.ndarray:
    """Cell interior (below the label strip) with `ch` drawn `lift` px above the guide line."""
    h, w = CELL_H - LABEL_H - 7, CELL_W - 18
    img = np.zeros((h, w), np.uint8)
    (tw, _), _ = cv2.getTextSize(ch, FONT, SCALE, THICK)
    cv2.putText(img, ch, ((w - tw) // 2, BASE_Y - LABEL_H - lift), FONT, SCALE, 255, THICK, cv2.LINE_AA)
    if speck:
        cv2.circle(img, (8, BASE_Y - LABEL_H - lift - 20), 3, 255, -1)
    return img


def _sample(ch: str, i: int, lift: int, speck: bool = False) -> GlyphSample:
    a = _cell(ch, lift, speck)
    ys, xs = np.where(a > 127)
    y0, x0 = max(0, ys.min() - 3), max(0, xs.min() - 3)
    m = a[y0:ys.max() + 4, x0:xs.max() + 4]
    idx = CHARS.index(ch) * 2 + i
    return GlyphSample(sid=f"t0_{i}_{ord(ch)}", char=ch, source="template", mask=m,
                       baseline=float(BASE_Y - LABEL_H - y0), row=(idx % 120) // COLS)


def _samples():
    return [_sample(c, i, LIFT + 4 * i, speck=(c == "l" and i == 1)) for c in CHARS for i in range(2)]


def test_drop_stray_ink_keeps_dots():
    m_l = _sample("l", 1, 0, speck=True).mask
    out, _ = drop_stray_ink(m_l)
    assert out.shape[1] < m_l.shape[1] - 10, "speck beside the l was not removed"
    m_i = _sample("i", 0, 0).mask
    out, _ = drop_stray_ink(m_i)
    assert out.shape == m_i.shape, "the dot of the i must be kept"


def test_baseline_follows_the_writer():
    S = _samples()
    prepare_samples(S)
    for s in S:
        if s.char in "anox":
            assert abs(s.baseline - s.ink_bottom) < 6, (s.char, s.baseline, s.ink_bottom)


def test_built_font_shapes_and_metadata():
    out = tempfile.mkdtemp()
    r = build_font(_samples(), BuildOptions(variants=4), out, "t")
    f = TTFont(r["files"]["ttf"])
    g, cmap = f["glyf"], f.getBestCmap()
    for ch in "gpqy":
        n = cmap[ord(ch)]
        assert g[n].yMin < -0.12 * XH, f"{ch} does not descend ({g[n].yMin})"
    for ch in "anox":
        n = cmap[ord(ch)]
        assert abs(g[n].yMin) < 0.12 * XH, f"{ch} is off the baseline ({g[n].yMin})"
    for k in range(4):
        n = "l" if k == 0 else f"l.v{k}"
        assert g[n].xMax - g[n].xMin < 0.95 * XH, f"{n} too wide"
    assert qa.check_font(r["files"]["ttf"]) == []
    os2 = f["OS/2"]
    assert os2.ulCodePageRange1 & 1 and os2.fsSelection & 0x40


def test_check_font_catches_empty_code_pages():
    out = tempfile.mkdtemp()
    r = build_font(_samples(), BuildOptions(variants=2), out, "t")
    f = TTFont(r["files"]["ttf"])
    f["OS/2"].ulCodePageRange1 = 0
    bad = os.path.join(out, "bad.ttf")
    f.save(bad)
    assert any("code page" in e for e in qa.check_font(bad))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
