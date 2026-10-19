"""Synthesise additional natural-looking variants of a glyph from a real one.

The transformations model what actually differs between two real pen strokes
of the same letter: a slightly different slant and size, a low-frequency wobble
of the stroke, and a slightly different pen pressure. They are deliberately
small so that the variant still reads as the same writer.
"""
from __future__ import annotations

import cv2
import numpy as np

from .samples import GlyphSample


def synthesize(src: GlyphSample, rng: np.random.Generator, strength: float = 1.0) -> GlyphSample:
    xh = max(src.xh_px, 8.0)
    pad = int(0.6 * xh) + 6
    a = np.pad(src.mask.astype(np.float32) / 255.0, pad)
    H, W = a.shape
    base = src.baseline + pad

    st = max(strength, 0.0)
    th = np.deg2rad(np.clip(rng.normal(0, 2.0 * st), -5.5 * max(st, .3), 5.5 * max(st, .3)))
    shx = np.clip(rng.normal(0, 0.055 * st), -0.14, 0.14)
    sx = 1 + np.clip(rng.normal(0, 0.055 * st), -0.12, 0.12)
    sy = 1 + np.clip(rng.normal(0, 0.04 * st), -0.09, 0.09)
    ty = rng.normal(0, 0.03 * xh * st)
    pivot = np.array([W / 2.0, base])

    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Sh = np.array([[1, -shx], [0, 1]])        # slant about the baseline
    S = np.diag([sx, sy])
    A = R @ Sh @ S
    t = pivot - A @ pivot + np.array([0, ty])
    M = np.hstack([A, t.reshape(2, 1)]).astype(np.float32)
    out = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=0)

    # low-frequency stroke wobble
    sigma = max(2.0, 0.26 * xh)
    amp = 0.04 * xh * st
    nx = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), sigma)
    ny = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), sigma)
    nx *= amp / (nx.std() + 1e-6)
    ny *= amp / (ny.std() + 1e-6)
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = cv2.remap(out, gx + nx, gy + ny, cv2.INTER_CUBIC, borderValue=0)
    out = np.clip(out, 0, 1)

    # tight crop
    ys, xs = np.where(out > 0.4)
    if len(xs) == 0:
        return src
    y0, y1 = max(0, ys.min() - 3), min(H, ys.max() + 4)
    x0, x1 = max(0, xs.min() - 3), min(W, xs.max() + 4)
    level = float(np.clip(0.5 + rng.normal(0, 0.045 * st), 0.4, 0.6))
    return GlyphSample(
        sid=src.sid + "~s", char=src.char, source=src.source,
        mask=(out[y0:y1, x0:x1] * 255).astype(np.uint8),
        baseline=float(base + ty - y0), synthetic=True, level=level, xh_px=src.xh_px,
    )
