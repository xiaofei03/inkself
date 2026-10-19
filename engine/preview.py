"""Render text with a generated font using HarfBuzz shaping, so the result shows
exactly what an application with OpenType support (calt, kern) will show."""
from __future__ import annotations

import cv2
import numpy as np
import uharfbuzz as hb
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont


class _Flat(BasePen):
    def __init__(self, gs):
        super().__init__(gs)
        self.contours, self.cur = [], []

    def _moveTo(self, p): self.cur = [p]
    def _lineTo(self, p): self.cur.append(p)

    def _qCurveToOne(self, p1, p2):
        p0 = self.cur[-1]
        for t in np.linspace(0, 1, 9)[1:]:
            a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
            self.cur.append((a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1]))

    def _closePath(self):
        if self.cur:
            self.contours.append(self.cur)
        self.cur = []

    _endPath = _closePath


def shape(ttf_path: str, text: str, features=None):
    if not text:
        return [], [], []
    data = open(ttf_path, "rb").read()
    face = hb.Face(data)
    font = hb.Font(face)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, features or {"calt": True, "kern": True})
    names = [font.glyph_to_string(i.codepoint) for i in buf.glyph_infos]
    adv = [p.x_advance for p in buf.glyph_positions]
    off = [(p.x_offset, p.y_offset) for p in buf.glyph_positions]
    return names, adv, off


def render(ttf_path: str, text: str, px: int = 90, width: int = 1500, features=None,
           ink=(110, 40, 20), paper=(255, 255, 255), ruled: bool = False):
    tt = TTFont(ttf_path)
    gs = tt.getGlyphSet()
    upm = tt["head"].unitsPerEm
    asc = tt["hhea"].ascent; desc = -tt["hhea"].descent
    sc = px / upm
    ss = 2
    line_h = int((asc + desc) * sc * 1.08)
    lines = text.split("\n")
    H = line_h * len(lines) + int(px * 0.6)
    canvas = np.zeros((H * ss, width * ss), np.uint8)
    cache = {}
    for li, line in enumerate(lines):
        names, adv, off = shape(ttf_path, line, features)
        base_y = (int(px * 0.3) + li * line_h + int(asc * sc)) * ss
        x = 40 * ss
        for n, a, (ox, oy) in zip(names, adv, off):
            if n not in cache:
                p = _Flat(gs)
                gs[n].draw(p)
                cache[n] = p.contours
            if cache[n]:
                gl = np.zeros_like(canvas)
                for c in cache[n]:
                    pts = np.array([[x + (px_ + ox) * sc * ss, base_y - (py_ + oy) * sc * ss]
                                    for px_, py_ in c], np.float32)
                    tmp = np.zeros_like(canvas)
                    cv2.fillPoly(tmp, [np.round(pts * 16).astype(np.int32)], 255, shift=4)
                    gl ^= tmp          # even-odd inside one glyph
                canvas |= gl
            x += a * sc * ss
    a = cv2.resize(canvas, (width, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    out = np.empty((H, width, 3), np.float32)
    for i in range(3):
        out[..., i] = paper[i] * (1 - a) + ink[i] * a
    if ruled:
        for li in range(len(lines)):
            y = int(px * 0.3) + li * line_h + int(asc * sc)
            out[y:y + 1, :, :] = np.minimum(out[y:y + 1, :, :], (225, 215, 200))
    return np.clip(out, 0, 255).astype(np.uint8)
