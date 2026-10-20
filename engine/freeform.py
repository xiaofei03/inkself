"""Free-form mode: a photo of lines of handwriting + the text that was written.

Pipeline: normalise -> deskew -> split lines -> split ink blobs -> align blobs
to the transcript with dynamic programming -> cut out one sample per character.
Characters that are touching (joined writing) are detected and skipped, so
they never pollute the glyph set.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .charset import BASELINE_SITTERS, CHARS, NARROW, TWO_PART, WIDE
from .samples import GlyphSample
from .scribble import is_scribbled, pen_width, texture
from .template import ink_alpha

_VALID = set(CHARS)
INF = 1e9


class FreeformError(Exception):
    pass


def _order_quad(p: np.ndarray) -> np.ndarray:
    s = p.sum(axis=1); d = np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]])  # tl,tr,br,bl


def crop_paper(img_bgr: np.ndarray) -> np.ndarray:
    """If the photo shows a sheet on a darker table, cut the sheet out and flatten it."""
    h, w = img_bgr.shape[:2]
    s = 1000 / max(h, w)
    small = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (0, 0), 3)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    cs, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return img_bgr
    c = max(cs, key=cv2.contourArea)
    frac = cv2.contourArea(c) / (small.shape[0] * small.shape[1])
    if frac < 0.3 or frac > 0.93:
        return img_bgr
    hull = cv2.convexHull(c)
    approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(approx) != 4:
        approx = cv2.boxPoints(cv2.minAreaRect(hull))
    quad = _order_quad(np.float32(approx) / s)
    ctr = quad.mean(axis=0)
    quad = ctr + (quad - ctr) * 0.975          # step inside the paper edge
    wd = int(max(np.linalg.norm(quad[1] - quad[0]), np.linalg.norm(quad[2] - quad[3])))
    ht = int(max(np.linalg.norm(quad[3] - quad[0]), np.linalg.norm(quad[2] - quad[1])))
    if wd < 600 or ht < 600:
        return img_bgr
    M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [wd, 0], [wd, ht], [0, ht]]))
    return cv2.warpPerspective(img_bgr, M, (wd, ht), flags=cv2.INTER_CUBIC)


def _prep(img_bgr: np.ndarray) -> np.ndarray:
    img_bgr = crop_paper(img_bgr)
    h, w = img_bgr.shape[:2]
    scale = 3000 / max(h, w)
    if abs(scale - 1) > 0.05:
        img_bgr = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                             interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # kernel for background estimation must exceed the stroke width
    return ink_alpha(gray, thr=None, soft=0.16, cap=0.78)


def _deskew(alpha: np.ndarray) -> np.ndarray:
    small = cv2.resize((alpha > 0.5).astype(np.float32), None, fx=0.25, fy=0.25,
                       interpolation=cv2.INTER_AREA)
    h, w = small.shape
    c = (w / 2, h / 2)

    def score(a):
        M = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(small, M, (w, h))
        p = r.sum(axis=1)
        return float(np.var(p))

    best = max(np.arange(-15, 15.01, 1.0), key=score)
    best = max(np.arange(best - 1, best + 1.01, 0.2), key=score)
    if abs(best) < 0.15:
        return alpha
    H, W = alpha.shape
    M = cv2.getRotationMatrix2D((W / 2, H / 2), best, 1.0)
    return cv2.warpAffine(alpha, M, (W, H), flags=cv2.INTER_CUBIC, borderValue=0)


def _remove_rules(alpha: np.ndarray) -> np.ndarray:
    b = (alpha > 0.5).astype(np.uint8)
    H, W = b.shape
    out = alpha.copy()
    for ksz, vertical in ((int(0.06 * W), False), (int(0.06 * H), True)):
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, ksz) if vertical else (ksz, 1))
        lines = cv2.morphologyEx(b, cv2.MORPH_OPEN, k)
        lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
        out[lines > 0] = 0
    return out


def _bands(binm: np.ndarray, med_h: float, frac: float, merge_gap: float):
    prof = binm.sum(axis=1).astype(np.float32)
    k = max(3, int(med_h * 0.3) | 1)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, k), 0).ravel()
    on = prof > frac * prof.max()
    bands, start = [], None
    for i, v in enumerate(on):
        if v and start is None:
            start = i
        if not v and start is not None:
            bands.append([start, i]); start = None
    if start is not None:
        bands.append([start, len(on)])
    merged = []
    for b in bands:
        if merged and b[0] - merged[-1][1] < merge_gap * med_h:
            merged[-1][1] = b[1]
        else:
            merged.append(b)
    return [b for b in merged if b[1] - b[0] > 0.45 * med_h]


class Blob:
    __slots__ = ("ids", "x0", "y0", "x1", "y1", "area")

    def __init__(self, i, st):
        x, y, w, h, a = st
        self.ids = [i]; self.x0, self.y0, self.x1, self.y1, self.area = x, y, x + w, y + h, a

    @property
    def w(self): return self.x1 - self.x0

    @property
    def h(self): return self.y1 - self.y0

    @property
    def cx(self): return (self.x0 + self.x1) / 2

    def absorb(self, o: "Blob"):
        self.ids += o.ids
        self.x0, self.y0 = min(self.x0, o.x0), min(self.y0, o.y0)
        self.x1, self.y1 = max(self.x1, o.x1), max(self.y1, o.y1)
        self.area += o.area


def _merge_dots(blobs: list[Blob]) -> list[Blob]:
    blobs = sorted(blobs, key=lambda b: b.cx)
    changed = True
    while changed:
        changed = False
        for i in range(len(blobs)):
            for j in range(i + 1, len(blobs)):
                a, b = blobs[i], blobs[j]
                ov = min(a.x1, b.x1) - max(a.x0, b.x0)
                if ov <= 0:
                    continue
                if ov >= 0.4 * min(a.w, b.w) and min(a.area, b.area) < 0.3 * max(a.area, b.area):
                    a.absorb(b); blobs.pop(j); changed = True
                    break
            if changed:
                break
        blobs.sort(key=lambda b: b.cx)
    return blobs


def _fcls(ch: str) -> float:
    return 0.5 if ch in NARROW else (1.7 if ch in WIDE else 1.0)


def _align(blobs: list[Blob], chars: str, mw: float, skipped: list | None = None):
    """DP alignment; returns list of (blob_indices, char_index, cost) for confident matches.
    Indices of blobs that match no character at all are appended to `skipped`."""
    n, m = len(blobs), len(chars)
    D = np.full((n + 1, m + 1), INF)
    back = {}
    D[0, 0] = 0
    SKIP_B, SKIP_C = 2.2, 2.4
    for i in range(n + 1):
        for j in range(m + 1):
            cur = D[i, j]
            if cur >= INF:
                continue

            def upd(ni, nj, c, op):
                v = cur + c
                if v < D[ni, nj]:
                    D[ni, nj] = v
                    back[(ni, nj)] = (i, j, op)

            if i < n:
                upd(i + 1, j, SKIP_B, ("skipb",))
            if j < m:
                upd(i, j + 1, SKIP_C, ("skipc",))
            if i < n and j < m:
                r = blobs[i].w / (mw * _fcls(chars[j]))
                c = min(2.0, 0.9 * abs(math.log(max(r, 1e-3))))
                upd(i + 1, j + 1, c, ("m1", i, j, c))
                if chars[j] in TWO_PART and i + 1 < n:
                    uw = max(blobs[i].x1, blobs[i + 1].x1) - min(blobs[i].x0, blobs[i + 1].x0)
                    r2 = uw / (mw * _fcls(chars[j]))
                    c2 = 0.5 + min(2.0, 0.9 * abs(math.log(max(r2, 1e-3))))
                    upd(i + 2, j + 1, c2, ("m2", i, j, c2))
                for k in (2, 3, 4):           # one blob = k touching characters
                    if j + k <= m:
                        fs = sum(_fcls(x) for x in chars[j:j + k])
                        rr = blobs[i].w / (mw * fs)
                        ck = 1.3 * (k - 1) + 0.5 * min(2.0, abs(math.log(max(rr, 1e-3))))
                        upd(i + 1, j + k, ck, ("merge",))
    # backtrack
    i, j = n, m
    out = []
    while (i, j) != (0, 0):
        pi, pj, op = back[(i, j)]
        if op[0] == "m1":
            out.append(([op[1]], op[2], op[3]))
        elif op[0] == "m2":
            out.append(([op[1], op[1] + 1], op[2], op[3]))
        elif op[0] == "skipb" and skipped is not None:
            skipped.append(pi)
        i, j = pi, pj
    return out[::-1]


def _fit_baseline(pts: list[tuple[float, float]], med_h: float):
    """Robust y = a*x + b through the bottoms of baseline-sitting glyphs."""
    if not pts:
        return None
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    if len(pts) < 5:
        return 0.0, float(np.median(ys))
    keep = np.ones(len(pts), bool)
    a = b = 0.0
    for _ in range(4):
        a, b = np.polyfit(xs[keep], ys[keep], 1)
        res = np.abs(ys - (a * xs + b))
        new = res < max(0.12 * med_h, 3)
        if new.sum() < 4 or (new == keep).all():
            break
        keep = new
    if abs(a) > 0.08:
        a = 0.0
        b = float(np.median(ys[keep]))
    return float(a), float(b)


def clean_transcript(transcript: str):
    lines_txt, ignored = [], set()
    for raw in transcript.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').splitlines():
        kept = []
        for ch in raw:
            if ch == " " or ch in _VALID:
                kept.append(ch)
            elif not ch.isspace():
                ignored.add(ch)
        t = " ".join("".join(kept).split())
        if t.replace(" ", ""):
            lines_txt.append(t)
    return lines_txt, ignored


def page_components(alpha: np.ndarray):
    binm = (alpha > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n < 6:
        raise FreeformError("No handwriting found in the image.")
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = stats[1:][areas >= np.percentile(areas, 50)]
    med_h = float(np.median(big[:, cv2.CC_STAT_HEIGHT]))
    comp_blobs = [Blob(i, stats[i]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 12]
    widths = [b.w for b in comp_blobs if b.h > 0.5 * med_h]
    mw = float(np.median(widths)) if widths else med_h * 0.6
    return binm, lab, comp_blobs, med_h, mw


def extract_lines(alpha, lab, comp_blobs, bands, lines_txt, med_h, mw, source):
    """Align the ink blobs of each band with its known text.

    Returns (samples, records, info). `records` keeps the geometry of every
    confidently matched glyph (position, ink box, baseline, word number) so the
    spacing / size / rhythm of the writer can be measured afterwards."""
    samples: list[GlyphSample] = []
    records: list[dict] = []
    info = {"lines": len(bands), "matched": 0, "skipped_joined": 0, "scribbles": 0}
    pen = pen_width(alpha > 0.5)
    for li, ((y0, y1), txt) in enumerate(zip(bands, lines_txt)):
        in_band = [Blob_copy(b) for b in comp_blobs
                   if y0 - 0.2 * med_h <= (b.y0 + b.y1) / 2 <= y1 + 0.2 * med_h]
        blobs = _merge_dots(in_band)
        # a heavily scribbled-over mistake is ink that is not in the text: out before aligning
        crossed = [b for b in blobs if _crossed_out(b, lab, med_h, pen, strict=True)]
        blobs = [b for b in blobs if b not in crossed]
        words = txt.split()
        chars = "".join(words)
        word_of = [wi for wi, w in enumerate(words) for _ in w]
        skipped: list[int] = []
        al = _align(blobs, chars, mw, skipped)
        # ink the alignment could not place in the text, and scribbled: a crossed-out attempt
        crossed += [blobs[i] for i in skipped if _crossed_out(blobs[i], lab, med_h, pen)]
        good = [(bi, cj, c) for bi, cj, c in al if c < 1.15]
        info["skipped_joined"] += len(chars) - len(al)
        pts = []
        for bi, cj, c in good:
            if chars[cj] in BASELINE_SITTERS and len(bi) == 1 and c < 0.7:
                bl = blobs[bi[0]]
                pts.append((bl.cx, float(bl.y1)))
        fit = _fit_baseline(pts, med_h)
        if fit is None:
            continue
        a, b0 = fit
        glyphs = []
        for bi, cj, c in good:
            sel = [blobs[k] for k in bi]
            ids = [i for bl in sel for i in bl.ids]
            x0 = min(bl.x0 for bl in sel); x1 = max(bl.x1 for bl in sel)
            yy0 = min(bl.y0 for bl in sel); yy1 = max(bl.y1 for bl in sel)
            pad = 3
            cy0, cy1 = max(0, yy0 - pad), min(alpha.shape[0], yy1 + pad)
            cx0, cx1 = max(0, x0 - pad), min(alpha.shape[1], x1 + pad)
            m = np.isin(lab[cy0:cy1, cx0:cx1], ids) * alpha[cy0:cy1, cx0:cx1]
            xc = (x0 + x1) / 2
            base = a * xc + b0
            key = f"{source}:{li}:{cj}"
            samples.append(GlyphSample(
                sid=key, key=key, char=chars[cj], source=source,
                mask=(m * 255).astype(np.uint8), baseline=float(base - cy0), cost=float(c)))
            glyphs.append({"j": cj, "ch": chars[cj], "word": word_of[cj], "x0": float(x0), "x1": float(x1),
                           "top": float(yy0), "bot": float(yy1), "base": float(base),
                           "blobs": len(bi), "cost": float(c)})
            info["matched"] += 1
        for k, bl in enumerate(crossed):
            m, cy0 = _cut(alpha, lab, [bl])
            key = f"{source}:{li}:x{k}"
            samples.append(GlyphSample(sid=key, key=key, char="", source=source, mask=m,
                                       baseline=float(a * bl.cx + b0 - cy0), scribble=True))
            info["scribbles"] += 1
        glyphs.sort(key=lambda g: g["j"])
        records.append({"source": source, "line": li, "slope": float(a), "glyphs": glyphs,
                        "xh": _line_xheight(alpha, y0, y1, glyphs, a, b0, med_h)})
    return samples, records, info


def _cut(alpha, lab, sel):
    ids = [i for bl in sel for i in bl.ids]
    x0 = min(bl.x0 for bl in sel); x1 = max(bl.x1 for bl in sel)
    yy0 = min(bl.y0 for bl in sel); yy1 = max(bl.y1 for bl in sel)
    pad = 3
    cy0, cy1 = max(0, yy0 - pad), min(alpha.shape[0], yy1 + pad)
    cx0, cx1 = max(0, x0 - pad), min(alpha.shape[1], x1 + pad)
    m = np.isin(lab[cy0:cy1, cx0:cx1], ids) * alpha[cy0:cy1, cx0:cx1]
    return (m * 255).astype(np.uint8), cy0


def _crossed_out(bl: Blob, lab, med_h: float, pen: float, strict: bool = False) -> bool:
    """Letter-sized, not wide like a joined word, and scribbled. `strict` is for blobs that
    the alignment has not rejected yet (joined letters and $ # @ also enclose holes)."""
    if bl.h < 0.5 * med_h or bl.w > 2.2 * med_h or pen <= 0:
        return False
    sub = np.isin(lab[bl.y0:bl.y1, bl.x0:bl.x1], bl.ids)
    t = texture(sub, pen)
    if strict:
        return t["small_holes"] >= 4 and t["width"] >= 1.15
    return is_scribbled(t)


def _line_xheight(alpha, y0, y1, glyphs, a, b0, med_h):
    """x-height of one line from its ink-row density only (no character labels): the main
    body of lower-case writing is dense between the baseline and the x-height line, and
    thins out above it. Robust against mis-segmented glyphs."""
    if len(glyphs) < 4:
        return None
    xa = int(min(g["x0"] for g in glyphs)); xb = int(max(g["x1"] for g in glyphs))
    prof = alpha[max(0, int(y0)):int(y1), max(0, xa):xb].sum(axis=1)
    base = int(round(a * (xa + xb) / 2 + b0 - max(0, int(y0))))
    if base < 8 or base >= len(prof) + 40:
        return None
    reach = int(min(base, 1.1 * med_h))
    if reach < 6:
        return None
    body = float(np.percentile(prof[max(0, base - reach):base], 70))
    if body <= 0:
        return None
    for d in range(max(3, int(0.35 * med_h)), base):
        if prof[base - d] < 0.42 * body:
            return float(d)
    return None


def parse_freeform(img_bgr: np.ndarray, transcript: str, source: str):
    lines_txt, ignored = clean_transcript(transcript)
    if not lines_txt:
        raise FreeformError("Please enter the text you wrote (one line per written line).")

    alpha = _remove_rules(_deskew(_prep(img_bgr)))
    binm, lab, comp_blobs, med_h, mw = page_components(alpha)

    # try several settings until the number of detected lines matches the transcript
    bands = None
    for frac in (0.08, 0.04, 0.15, 0.25, 0.02):
        for gap in (0.25, 0.1, 0.4):
            b = _bands(binm, med_h, frac, gap)
            if len(b) == len(lines_txt):
                bands = b
                break
        if bands:
            break
    if bands is None:
        got = len(_bands(binm, med_h, 0.08, 0.25))
        raise FreeformError(f"Found {got} lines of writing but the text has {len(lines_txt)} lines. "
                            "Check that line breaks match, that lines do not touch each other, "
                            "and that the photo is sharp and evenly lit.")

    samples, records, info = extract_lines(alpha, lab, comp_blobs, bands, lines_txt, med_h, mw, source)
    if not samples:
        raise FreeformError("Could not match the writing to the text. Try writing the lines further "
                            "apart with clear gaps between letters.")
    from .analysis import page_xheights
    xh = page_xheights(records).get(source)
    for x in samples:
        x.xh_hint = xh or 0.0
    info["ignored_chars"] = "".join(sorted(ignored))
    info["records"] = records
    return samples, info


def Blob_copy(b: Blob) -> Blob:
    n = Blob.__new__(Blob)
    n.ids = list(b.ids); n.x0, n.y0, n.x1, n.y1, n.area = b.x0, b.y0, b.x1, b.y1, b.area
    return n
