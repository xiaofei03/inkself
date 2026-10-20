"""Glyph sample container and helpers shared by the parsers and the builder."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .charset import XH_CHARS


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
    if s.source == "template" or s.xh_px <= 0:      # grid cells hold exactly one character
        return True
    return (s.mask.shape[1] - 6) / s.xh_px <= max_width_xh(s.char)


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
    from .scribble import resolve
    compute_xheights(samples)
    resolve(samples)
    n = _verify_once(samples)
    _calibrate_text_scale(samples)
    n = _verify_once(samples)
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
