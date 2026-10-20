"""Corrections on the page: a letter written wrong, scribbled over, and written again.

Such marks must never become a normal glyph variant. They are cut out of the cell (or the
line of running text) and kept apart as `scribble` samples: the builder ignores them,
unless the user asks for an occasional crossed-out letter in the font (see build.py).

Two signals are used:
  * layout: a grid cell holds one character, so two separate ink groups side by side
    mean one of them is a mistake. The one that looks like the writer's other samples of
    that character is kept; the rest is set aside.
  * texture: scribbling over a letter leaves extra strokes inside it - several small
    enclosed holes and strokes thicker than the writer's pen.
"""
from __future__ import annotations

import cv2
import numpy as np

# characters whose normal shape is two groups side by side
_MULTI = set('"%')


def pen_width(binm: np.ndarray) -> float:
    """Typical stroke width (px) of the ink in a binary image: twice the ridge distance."""
    if not binm.any():
        return 0.0
    d = cv2.distanceTransform(binm.astype(np.uint8), cv2.DIST_L2, 5)
    mx = cv2.dilate(d, np.ones((3, 3), np.uint8))
    ridge = d[(d >= mx - 1e-3) & (binm > 0) & (d >= 1)]
    return float(2 * np.median(ridge)) if len(ridge) else 0.0


def texture(binm: np.ndarray, pen: float) -> dict:
    """Holes and relative stroke width of one ink group."""
    binm = binm.astype(np.uint8)
    a = float(binm.sum())
    cs, hier = cv2.findContours(binm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return {"holes": 0, "small_holes": 0, "width": 0.0, "score": 0.0}
    per = sum(cv2.arcLength(c, True) for c in cs)
    holes = [cv2.contourArea(cs[k]) for k in range(len(cs)) if hier[0][k][3] >= 0]
    h_tot = max(1, binm.shape[0])
    small = sum(1 for x in holes if x < (0.22 * h_tot) ** 2)
    width = (2 * a / max(per, 1.0)) / max(pen, 1.0)          # mean stroke width / pen width
    # 0 = clean letter ... >= 1 = clearly scribbled
    score = 0.35 * max(0, small - 1) + 1.6 * max(0.0, width - 1.0)
    return {"holes": len(holes), "small_holes": small, "width": round(width, 2), "score": round(score, 2)}


def is_scribbled(tex: dict) -> bool:
    return tex["score"] >= 0.9 or (tex["small_holes"] >= 3 and tex["width"] >= 1.12)


def split_groups(alpha: np.ndarray, ch: str) -> list[tuple[int, int]]:
    """Column ranges of separate ink groups in one grid cell (components that overlap
    horizontally belong together, e.g. the dot of an i). One range = a normal cell."""
    if ch in _MULTI:
        return []
    binm = (alpha > 0.5).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    comps = [(st[i, 0], st[i, 0] + st[i, 2], st[i, 4]) for i in range(1, n) if st[i, 4] >= 14]
    if len(comps) < 2:
        return []
    comps.sort()
    groups = [[comps[0][0], comps[0][1], comps[0][2]]]
    for x0, x1, a in comps[1:]:
        g = groups[-1]
        gap = x0 - g[1]
        if gap < 0.25 * min(x1 - x0, g[1] - g[0]) + 2:     # overlapping or touching columns
            g[1] = max(g[1], x1); g[2] += a
        else:
            groups.append([x0, x1, a])
    if len(groups) < 2:
        return []
    amax = max(g[2] for g in groups)
    small_char = ch in ".,'`-_:;"
    # tiny specks are noise, not a second attempt (a full stop is the exception)
    groups = [g for g in groups if g[2] >= (0.08 if small_char else 0.18) * amax]
    if len(groups) < 2:
        return []
    return [(int(g[0]), int(g[1])) for g in groups]


def pick_keeper(parts: list[np.ndarray], ch: str, pen: float) -> int:
    """Without reference samples: prefer the group that is not scribbled, then the
    rightmost one (people cross out and write the right letter after it). For small
    punctuation prefer the smallest clean group."""
    tex = [texture(p > 127, pen) for p in parts]
    best, key = 0, None
    for i, (p, t) in enumerate(zip(parts, tex)):
        area = float((p > 127).sum())
        size_pen = area if ch in ".,'`-_:;" else 0.0
        k = (is_scribbled(t), t["score"], size_pen, -i)
        if key is None or k < key:
            best, key = i, k
    return best


def resolve(samples) -> int:
    """Re-decide, with all samples known, which group of a split cell is the real
    character: the one closest to the writer's other samples of that character.
    Also isolates single cells that are both scribbled and unlike their siblings.
    Returns the number of isolated samples."""
    from .samples import descriptor
    tmpl = [s for s in samples if s.source == "template" and not s.synthetic]
    cells: dict[str, list] = {}
    for s in tmpl:
        cells.setdefault(s.cell or s.key, []).append(s)
    refs: dict[str, list] = {}
    for key, grp in cells.items():
        if len(grp) == 1 and not grp[0].scribble:
            refs.setdefault(grp[0].char, []).append(grp[0])
    pen = float(np.median([pen_width(s.mask > 127) for s in tmpl])) if tmpl else 0.0

    def dist(s):
        r = [x for x in refs.get(s.char, []) if x is not s]
        if not r:
            return None
        d = descriptor(s)
        return float(min(np.linalg.norm(descriptor(x) - d) for x in r))

    for key, grp in cells.items():
        if any(x.user_set for x in grp):
            continue
        if len(grp) >= 2:
            ds = [dist(x) for x in grp]
            if all(d is not None for d in ds):
                keep = int(np.argmin(ds))
                if ds[keep] < 0.85 * min(d for i, d in enumerate(ds) if i != keep):
                    for i, x in enumerate(grp):
                        x.scribble = i != keep
            continue
        s = grp[0]
        tex = texture(s.mask > 127, pen)
        if not is_scribbled(tex):
            s.scribble = False
            continue
        d = dist(s)
        r = refs.get(s.char, [])
        if d is None or len(r) < 2:
            continue
        others = [x for x in r if x is not s]
        typ = [dist(x) for x in others]
        typ = [t for t in typ if t is not None]
        # unlike the writer's other samples of this character -> overwritten letter
        s.scribble = bool(typ) and d > 1.6 * max(typ) or (not typ and tex["score"] >= 1.4)
    return sum(1 for s in samples if s.scribble)


# ------------------------------------------------------------------ synthetic fallback

def synthetic_mark(xh: float, pen: float, seed: int = 0) -> np.ndarray:
    """A loose back-and-forth scribble about one x-height wide, in the writer's pen width.
    Only used when the effect is on and no real crossed-out letter was found."""
    rng = np.random.default_rng(seed)
    w, h = int(1.0 * xh), int(1.05 * xh)
    pad = int(pen * 2 + 4)
    img = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
    pts = []
    n = 9 + int(rng.integers(0, 4))
    for k in range(n):
        y = pad + h * (0.1 + 0.8 * (k % 2)) + rng.normal(0, 0.06 * h)
        x = pad + w * (k / (n - 1)) + rng.normal(0, 0.05 * w)
        pts.append((x, y))
    pts = np.array(pts, np.float32)
    # smooth the zig-zag a little so it looks drawn, not plotted
    t = np.linspace(0, len(pts) - 1, len(pts) * 8)
    xs = np.interp(t, np.arange(len(pts)), pts[:, 0]); ys = np.interp(t, np.arange(len(pts)), pts[:, 1])
    xs = np.convolve(xs, np.ones(5) / 5, mode="same"); ys = np.convolve(ys, np.ones(5) / 5, mode="same")
    poly = np.round(np.stack([xs, ys], 1)[3:-3] * 4).astype(np.int32)
    cv2.polylines(img, [poly], False, 255, max(1, int(round(pen))), cv2.LINE_AA, shift=2)
    return img
