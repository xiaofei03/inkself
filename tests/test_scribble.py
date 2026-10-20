"""Crossed-out mistakes in grid cells (no photos needed).

  * a wrong letter scribbled over, the right one written beside it -> only the right one is a glyph
  * a full stop next to a scribble                                   -> the dot is kept
  * clean cells (i j : ; " % = ...)                                  -> nothing is set aside
  * the optional effect: rare "<scribble><letter>" glyphs swapped in by calt, never by default

Run:  python tests/test_scribble.py      (or pytest tests/test_scribble.py)"""
import os
import random
import sys
import tempfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fontTools.ttLib import TTFont

from engine.build import BuildOptions, build_font
from engine.charset import CHARS
from engine.samples import verify_samples
from test_font_quality import FONT, LIFT, SCALE, THICK, _sample, _samples
from engine.samples import GlyphSample
from engine.template import BASE_Y, CELL_H, CELL_W, COLS, LABEL_H


def _scribbled_cell(ch: str, wrong: str) -> GlyphSample:
    """`wrong` written and scribbled over on the left, `ch` written again on the right."""
    h, w = CELL_H - LABEL_H - 7, CELL_W - 18
    img = np.zeros((h, w), np.uint8)
    base = BASE_Y - LABEL_H - LIFT
    cv2.putText(img, wrong, (4, base), FONT, SCALE, 255, THICK, cv2.LINE_AA)
    rng = np.random.default_rng(1)
    pts = np.array([(6 + 34 * (k % 2) + rng.integers(-3, 4), base - 42 + 4 * k) for k in range(11)], np.int32)
    cv2.polylines(img, [pts], False, 255, THICK + 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(ch, FONT, SCALE, THICK)
    cv2.putText(img, ch, (w - tw - 6, base), FONT, SCALE, 255, THICK, cv2.LINE_AA)
    ys, xs = np.where(img > 127)
    y0, x0 = max(0, ys.min() - 3), max(0, xs.min() - 3)
    m = img[y0:ys.max() + 4, x0:xs.max() + 4]
    idx = CHARS.index(ch) * 2
    return GlyphSample(sid=f"t0_0_{ord(ch)}", key=f"t0_0_{ord(ch)}", char=ch, source="template", mask=m,
                       baseline=float(BASE_Y - LABEL_H - y0), row=(idx % 120) // COLS)


def _with_mistakes():
    S = [s for s in _samples() if s.sid not in (f"t0_0_{ord('a')}", f"t0_0_{ord('.')}")]
    S += [_scribbled_cell("a", "e"), _scribbled_cell(".", "s")]
    return S


def test_clean_cells_are_left_alone():
    S = _samples()
    verify_samples(S)
    assert not [s.sid for s in S if s.scribble], [s.char for s in S if s.scribble]


def test_mistake_is_set_aside():
    S = _with_mistakes()
    verify_samples(S)
    for ch in "a.":
        kept = [s for s in S if s.char == ch and not s.scribble and s.sid.startswith("t0_0_")]
        aside = [s for s in S if s.char == ch and s.scribble]
        assert len(kept) == 1 and len(aside) == 1, (ch, [s.sid for s in S if s.char == ch])
        ref = next(s for s in S if s.char == ch and s.sid.startswith("t0_1_"))
        # the kept part looks like the clean sample of that character, not like the scribble
        assert abs(kept[0].mask.shape[1] - ref.mask.shape[1]) < 0.35 * ref.mask.shape[1] + 6, ch


def test_effect_is_off_by_default_and_rare_when_on():
    S = _with_mistakes()
    verify_samples(S)
    out = tempfile.mkdtemp()
    r = build_font(S, BuildOptions(variants=4), out, "off")
    assert not [g for g in TTFont(r["files"]["ttf"]).getGlyphOrder() if g.endswith(".sc")]
    assert r["scribble"]["on"] is False

    r = build_font(S, BuildOptions(variants=4, scribble=True, scribble_rate=0.02), out, "on")
    sc = r["scribble"]
    assert sc["on"] and sc["marks"] >= 2 and not sc["synthetic"], sc
    import uharfbuzz as hb
    font = hb.Font(hb.Face(hb.Blob.from_file_path(r["files"]["ttf"])))
    random.seed(5)
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "message", "example", "write"]
    txt = " ".join(random.choice(words) for _ in range(3000))
    buf = hb.Buffer(); buf.add_str(txt); buf.guess_segment_properties()
    hb.shape(font, buf, {"calt": True})
    names = [font.glyph_to_string(g.codepoint) for g in buf.glyph_infos]
    hits = [n.split(".")[0] for n in names if n.endswith(".sc")]
    rate = len(hits) / sum(c.isalpha() for c in txt)
    assert 0.008 < rate < 0.04, rate
    assert len(set(hits)) >= 6, "crossed-out letters must not stick to a few characters"


def test_synthetic_mark_when_none_was_written():
    out = tempfile.mkdtemp()
    r = build_font(_samples(), BuildOptions(variants=3, scribble=True), out, "syn")
    assert r["scribble"]["on"] and r["scribble"]["synthetic"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
