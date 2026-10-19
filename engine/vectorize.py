"""Bitmap -> smooth TrueType outlines (quadratic B-spline control polygons)."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def mask_contours(alpha: np.ndarray, level: float = 0.5, up: int = 4, smooth: float = 2.4):
    """alpha: float32 0..1. Returns [(pts Nx2 in input-pixel coords, is_hole)]."""
    pad = 4
    a = np.pad(alpha.astype(np.float32), pad)
    big = cv2.resize(a, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    big = cv2.GaussianBlur(big, (0, 0), 0.9 * up / 2)
    binm = (big > level).astype(np.uint8) * 255
    cs, hier = cv2.findContours(binm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    if hier is None:
        return out
    for i, c in enumerate(cs):
        if len(c) < 12 or cv2.contourArea(c) < 5 * up * up:
            continue
        p = c.reshape(-1, 2).astype(np.float64)
        p[:, 0] = gaussian_filter1d(p[:, 0], smooth, mode="wrap")
        p[:, 1] = gaussian_filter1d(p[:, 1], smooth, mode="wrap")
        p = (p + 0.5) / up - pad
        out.append((p, hier[0][i][3] != -1))
    return out


def _signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def to_truetype_contours(contours_units, eps: float = 1.3, corner_deg: float = 52.0):
    """contours_units: [(pts Nx2 in font units, is_hole)] with y up.
    Returns [[(x, y, on_curve), ...], ...] with proper winding."""
    res = []
    for pts, hole in contours_units:
        poly = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2)
        if len(poly) < 3:
            continue
        # winding: outer clockwise (negative area in y-up), holes counter-clockwise
        area = _signed_area(poly)
        if (not hole and area > 0) or (hole and area < 0):
            poly = poly[::-1]
        n = len(poly)
        v_in = poly - np.roll(poly, 1, axis=0)
        v_out = np.roll(poly, -1, axis=0) - poly
        ln_in = np.linalg.norm(v_in, axis=1) + 1e-9
        ln_out = np.linalg.norm(v_out, axis=1) + 1e-9
        cosang = np.clip((v_in * v_out).sum(axis=1) / (ln_in * ln_out), -1, 1)
        turn = np.degrees(np.arccos(cosang))
        on = turn > corner_deg
        if not on.any() and n < 4:
            on[:] = True
        res.append([(float(x), float(y), bool(o)) for (x, y), o in zip(poly, on)])
    return res
