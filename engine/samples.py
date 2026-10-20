"""Glyph sample container and helpers shared by the parsers and the builder."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .charset import BASELINE_SITTERS, XH_CHARS


@dataclass
class GlyphSample:
    sid: str
    char: str
    source: str                  # "template" or "freeform:<n>"
    mask: np.ndarray             # uint8 alpha, tightly cropped (+3px pad)
    baseline: float              # baseline row, in mask coordinates (may be outside)
    clipped: bool = False
    cost: float = 0.0            # alignment cost (free-form only)
    enabled: bool = True
    synthetic: bool = False
    level: float = 0.5           # iso-level used when vectorising (weight jitter)
    xh_px: float = 0.0           # x-height of the writer in this source (filled later)
    key: str = ""                # stable identity (re-uploading a sheet replaces its samples)
    suspect: bool = False        # failed verification (probably mis-segmented); ignored by the builder
    xh_hint: float = 0.0         # label-free x-height of the source page, when known (px)
    weak: bool = False           # comes from a page where most glyphs failed verification
    row: int = -1                # template grid row on its page (-1: unknown / not a template cell)
    scribble: bool = False       # crossed-out / overwritten mistake: kept apart, never a normal variant
    user_set: bool = False       # the user decided scribble / not scribble; automatic checks keep out
    cell: str = ""               # grid cell this came from, when one cell was split into several parts

    @property
    def ink_bottom(self) -> float:
        rows = np.where((self.mask > 127).any(axis=1))[0]
        return float(rows.max() + 1) if len(rows) else float(self.mask.shape[0])

    @property
    def ink_top(self) -> float:
        rows = np.where((self.mask > 127).any(axis=1))[0]
        return float(rows.min()) if len(rows) else 0.0


def drop_stray_ink(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Remove small specks that sit entirely beside the letter (a smudge, the tail of the
    neighbouring cell, dust). Dots above i/j, the parts of : ; ! ? " % = etc. overlap the
    letter's horizontal extent or are not small, so they are kept.
    Returns (mask, dy): the re-cropped mask and how many rows were cut off its top."""
    binm = (mask > 127).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n <= 2:
        return mask, 0
    areas = st[1:, cv2.CC_STAT_AREA].astype(float)
    big = [i + 1 for i, a in enumerate(areas) if a >= 0.25 * areas.max()]
    bx0 = min(st[i, cv2.CC_STAT_LEFT] for i in big)
    bx1 = max(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] for i in big)
    gap_min = max(4.0, 0.08 * mask.shape[0])
    drop = np.zeros(n, bool)
    for i in range(1, n):
        if i in big or areas[i - 1] >= 0.12 * areas.sum():
            continue
        x0, x1 = st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH]
        if x1 + gap_min <= bx0 or x0 >= bx1 + gap_min:
            drop[i] = True
    if not drop.any():
        return mask, 0
    k = np.ones((5, 5), np.uint8)
    dropped = cv2.dilate((drop[lab] & (binm > 0)).astype(np.uint8), k) > 0     # incl. soft edges
    kept = cv2.dilate((~drop[lab] & (binm > 0)).astype(np.uint8), k) > 0
    out = mask.copy()
    out[dropped & ~kept] = 0
    ys, xs = np.where(out > 127)
    if len(xs) == 0:
        return mask, 0
    p = 3
    y0, x0 = max(0, ys.min() - p), max(0, xs.min() - p)
    return np.ascontiguousarray(out[y0:ys.max() + 1 + p, x0:xs.max() + 1 + p]), int(y0)


def clean_sample(s: GlyphSample) -> None:
    """Remove stray specks from a sample's mask, keeping its baseline in place."""
    new, dy = drop_stray_ink(s.mask)
    if new is not s.mask:
        s.mask = new
        s.baseline -= dy


def _infer_rows(cells: list[GlyphSample]) -> None:
    """Fill in the grid row of cells parsed before rows were recorded (sid = t{page}_{v}_{ord})."""
    todo = [s for s in cells if s.row < 0]
    if not todo:
        return
    from .template import CELL_H, GRID_Y0, layout     # template imports this module
    try:
        V = 1 + max(int(s.sid.split("_")[1]) for s in cells)
        pos = {(c.page, c.vidx, c.char): (c.y0 - GRID_Y0) // CELL_H for c in layout(V)[0]}
    except (ValueError, IndexError):
        return
    for s in todo:
        try:
            pg, v, _ = s.sid[1:].split("_")
            s.row = pos.get((int(pg), int(v), s.char), -1)
        except ValueError:
            pass


def fit_template_baselines(samples: list[GlyphSample]) -> int:
    """Measure where the writer actually put the baseline in the grid cells.

    The printed guide line is only a suggestion: many people write a little above it (or
    below), and a skewed photo shifts it too. Trusting it makes every glyph float or sink,
    and descenders (g j p q y , ;) end up above the baseline. For every grid row (or page
    when the row is unknown) we take the median bottom of the letters that sit on the
    baseline and move all baselines of that row by the same amount, so descenders keep
    their depth. Idempotent: a second call finds a ~zero offset."""
    def page(s):
        head = s.sid.split("_", 1)[0]
        return head[1:] if head.startswith("t") else "?"

    cells = [s for s in samples if s.source == "template" and not s.synthetic and not s.scribble]
    _infer_rows(cells)
    by_page: dict[str, list[float]] = {}
    by_row: dict[tuple, list[float]] = {}
    for s in cells:
        if s.char in BASELINE_SITTERS and not s.clipped:
            off = s.baseline - s.ink_bottom          # > 0: ink sits above the printed line
            by_page.setdefault(page(s), []).append(off)
            if s.row >= 0:
                by_row.setdefault((page(s), s.row), []).append(off)
    n = 0
    for s in samples:                     # set-aside crossed-out marks move with their row
        if s.source != "template" or s.synthetic:
            continue
        v = by_row.get((page(s), s.row)) if s.row >= 0 else None
        if not v or len(v) < 3:
            v = by_page.get(page(s))
        if not v or len(v) < 5:
            continue
        off = float(np.median(v))
        if abs(off) >= 1.0:
            s.baseline -= off
            n += 1
    return n


# descender letters whose top is the x-height line: their own baseline can be read off the shape
XH_TOP_DESCENDERS = set("gpqy")


def fit_descender_baselines(samples: list[GlyphSample]) -> None:
    """In a single grid cell the writer's baseline wanders by a fair fraction of the x-height,
    and for g p q y that decides whether the tail descends at all. Their body is exactly one
    x-height tall, so put the baseline one x-height below the top of the ink (never above
    the row estimate's ink bottom, never deeper than 0.25 x-height below it)."""
    for s in samples:
        if s.source != "template" or s.synthetic or s.scribble or s.char not in XH_TOP_DESCENDERS or s.xh_px <= 0:
            continue
        est = s.ink_top + s.xh_px
        if s.ink_bottom - est >= 0.15 * s.xh_px:      # shape gives a real descender
            s.baseline = float(np.clip(est, s.baseline - 0.6 * s.xh_px, s.baseline + 0.25 * s.xh_px))


def prepare_samples(samples: list[GlyphSample]) -> None:
    """Geometry clean-up that every sample set gets before verification and building."""
    for s in samples:
        if not s.synthetic:
            clean_sample(s)
    fit_template_baselines(samples)
    compute_xheights(samples)
    fit_descender_baselines(samples)


def compute_xheights(samples: list[GlyphSample]) -> dict[str, float]:
    """Median x-height (px) per source group; free-form images are separate groups."""
    hints = {s.source: s.xh_hint for s in samples if s.xh_hint > 0}
    groups: dict[str, list[float]] = {}
    for s in samples:
        if s.char in XH_CHARS and not s.clipped and not s.scribble:
            groups.setdefault(s.source, []).append(s.baseline - s.ink_top)
    allh = [h for v in groups.values() for h in v]
    res: dict[str, float] = {}
    for s in samples:
        if s.source in res:
            continue
        if s.source in hints:
            res[s.source] = float(hints[s.source])
            continue
        v = groups.get(s.source, [])
        if len(v) >= 3:
            res[s.source] = float(np.median(v))
        else:
            # fall back: any lowercase glyph height * 0.62
            lows = [x.baseline - x.ink_top for x in samples
                    if x.source == s.source and x.char.islower() and x.char not in "bdfhklt" and not x.scribble]
            res[s.source] = float(np.median(lows)) if lows else (float(np.median(allh)) if allh else 40.0)
    for s in samples:
        s.xh_px = res[s.source]
    return res


def max_width_xh(ch: str) -> float:
    """Widest plausible ink width of a single character, in x-heights. Anything wider is
    almost certainly two or more touching letters that were matched as one."""
    if ch in "il1I|.,'!:;":
        return 0.95
    if ch in "jtf()rJ":
        return 1.15
    if ch in "mw":
        return 1.9
    if ch in "MW@%&":
        return 2.5
    if ch.isupper():
        return 1.7
    if ch.isdigit():
        return 1.25
    if ch.islower():
        return 1.4
    return 1.6


def is_plausible(s: GlyphSample) -> bool:
    if s.xh_px <= 0:
        return True
    w = (s.mask.shape[1] - 6) / s.xh_px
    if s.source == "template":                       # one character per cell: only absurd widths
        return w <= 1.6 * max_width_xh(s.char)
    return w <= max_width_xh(s.char)


def descriptor(s: GlyphSample, size: int = 14) -> np.ndarray:
    """Shape descriptor in writer-normalised coordinates, for diversity selection."""
    xh = max(s.xh_px, 1.0)
    h, w = s.mask.shape
    # canvas: x in [0,2.2xh], y from 1.8xh above baseline to 1.0xh below
    cw, ch = int(2.2 * xh), int(2.8 * xh)
    canvas = np.zeros((ch, cw), np.float32)
    top = int(1.8 * xh - s.baseline)
    y0, x0 = max(top, 0), 0
    sub = s.mask[max(-top, 0):, :].astype(np.float32) / 255
    hh, ww = min(sub.shape[0], ch - y0), min(sub.shape[1], cw)
    if hh > 0 and ww > 0:
        canvas[y0:y0 + hh, x0:x0 + ww] = sub[:hh, :ww]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).ravel()


def pick_diverse(cands: list[GlyphSample], k: int) -> list[GlyphSample]:
    """Choose k samples: first the most typical one, then farthest-point sampling."""
    if len(cands) <= k:
        return list(cands)
    D = np.stack([descriptor(c) for c in cands])
    dist = np.linalg.norm(D[:, None] - D[None], axis=2)
    penalty = np.array([(0.4 if c.clipped else 0.0) + 0.3 * min(c.cost, 1.2) for c in cands])
    first = int(np.argmin(dist.sum(axis=1) + penalty * 100))
    if len(cands) >= 6:                                   # never pick the strangest 15 %
        far = dist[:, first].argsort()[int(0.85 * len(cands)):]
        penalty[far] += 5.0
    chosen = [first]
    while len(chosen) < k:
        d = dist[:, chosen].min(axis=1) - penalty * 5
        d[chosen] = -1
        chosen.append(int(np.argmax(d)))
    return [cands[i] for i in chosen]


def _calibrate_text_scale(samples: list[GlyphSample]) -> None:
    """Put the x-height of every running-text source on the same scale as the grid cells,
    using the characters both have (so that mixing glyphs from both gives equal sizes)."""
    cells = [x for x in samples if x.source == "template" and not x.clipped and not x.synthetic
             and not x.scribble and x.xh_px > 0]
    if len(cells) < 40:
        return
    h_cell: dict[str, float] = {}
    for ch in XH_CHARS:
        v = [(x.baseline - x.ink_top) / x.xh_px for x in cells if x.char == ch]
        if len(v) >= 2:
            h_cell[ch] = float(np.median(v))
    sources = {x.source for x in samples if x.source != "template" and not x.synthetic}
    for src in sources:
        est = []
        for ch, hc in h_cell.items():
            v = [x.baseline - x.ink_top for x in samples
                 if x.source == src and x.char == ch and not x.suspect and not x.clipped and not x.synthetic
                 and not x.scribble]
            if len(v) >= 2 and hc > 0:
                est.append(float(np.median(v)) / hc)
        if len(est) >= 4:
            new = float(np.median(est))
            for x in samples:
                if x.source == src:
                    x.xh_hint = new
                    x.xh_px = new


def verify_samples(samples: list[GlyphSample]) -> int:
    """Flag glyphs cut from running text whose shape does not fit the character they were
    matched to (touching letters make the alignment slip). Uses the writer's own single-letter
    cells as ground truth where there are any; otherwise checks consistency within the char.
    Returns the number of samples flagged."""
    from .scribble import isolate_suspects, resolve, split_cells
    samples[:] = split_cells(samples)
    prepare_samples(samples)
    compute_xheights(samples)
    resolve(samples)
    n = _verify_once(samples)
    _calibrate_text_scale(samples)
    n = _verify_once(samples)
    n -= isolate_suspects(samples)
    for x in samples:
        x.weak = False
    for src in {x.source for x in samples if x.source != "template" and not x.synthetic}:
        grp = [x for x in samples if x.source == src and not x.synthetic and not x.scribble]
        if len(grp) >= 20 and sum(x.suspect for x in grp) > 0.35 * len(grp):
            for x in grp:
                x.weak = True          # letters touch too much on this page: spacing only
    return n


def _verify_once(samples: list[GlyphSample]) -> int:
    for x in samples:
        x.suspect = False
    cells = [x for x in samples if x.source == "template" and not x.clipped and not x.synthetic and not x.scribble]
    text = [x for x in samples if x.source != "template" and not x.synthetic and not x.scribble]
    if not text:
        return 0

    by_char_cells: dict[str, list[int]] = {}
    for i, c in enumerate(cells):
        by_char_cells.setdefault(c.char, []).append(i)
    n_flag = 0
    if len(cells) >= 40:
        Dc = np.stack([descriptor(c) for c in cells])
        labels = np.array([c.char for c in cells])
        # typical nearest-neighbour distance between two cell samples of the same character
        intra = []
        for ch, idx in by_char_cells.items():
            if len(idx) >= 2:
                d = np.linalg.norm(Dc[idx][:, None] - Dc[idx][None], axis=2)
                np.fill_diagonal(d, np.inf)
                intra.extend(d.min(axis=1).tolist())
        tau = 1.8 * float(np.percentile(intra, 75)) if intra else np.inf
        chars_u = sorted(set(labels))
        for x in text:
            if x.char not in by_char_cells:
                continue
            d = np.linalg.norm(Dc - descriptor(x), axis=1)
            per = {ch: float(d[labels == ch].min()) for ch in chars_u}
            rank = sorted(per, key=per.get)
            ok = x.char in rank[:2] and per[x.char] <= tau
            if not ok:
                x.suspect = True; n_flag += 1
    # self-consistency for characters that have no cell sample (or when there are no cells)
    groups: dict[str, list[GlyphSample]] = {}
    for x in text:
        if not x.suspect and (x.char not in by_char_cells or len(cells) < 40):
            groups.setdefault(x.char, []).append(x)
    for ch, g in groups.items():
        if len(g) < 5:
            continue
        D = np.stack([descriptor(x) for x in g])
        d = np.linalg.norm(D[:, None] - D[None], axis=2)
        med = int(np.argmin(d.sum(axis=1)))
        dm = d[med]
        thr = 2.2 * float(np.median(dm[dm > 0])) if (dm > 0).any() else np.inf
        for x, v in zip(g, dm):
            if v > thr:
                x.suspect = True; n_flag += 1
    return n_flag
