"""Measure how a person writes, from text whose content is known.

Input: `records` produced by freeform.extract_lines (position, ink box, baseline and word
number of every confidently recognised glyph) plus the glyph samples themselves.
Everything is measured in units of the writer's own x-height, so it does not depend on
photo resolution or handwriting size.

Output (`profile`) is a plain dict that is stored with the job, shown in the UI and used
by the font builder to set side bearings, word space, per-character size and the strength
of the synthesised variation.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .charset import BASELINE_SITTERS, XH_CHARS
from .samples import max_width_xh

MIN_GAPS = 25          # fewer adjacent letter pairs than this -> no spacing profile


def _mad_std(x) -> float:
    x = np.asarray(x, float)
    if len(x) < 3:
        return float("nan")
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def page_xheights(records) -> dict[str, float]:
    """x-height (px) per source. Preferred: median of the per-line, label-free estimates;
    fallback: median height of the letters that are meant to be x-height letters."""
    lines = defaultdict(list)
    for r in records:
        if r.get("xh"):
            lines[r["source"]].append(r["xh"])
    out = {k: float(np.median(v)) for k, v in lines.items() if len(v) >= 3}
    hs = defaultdict(list)
    for r in records:
        if r["source"] in out:
            continue
        for g in r["glyphs"]:
            if g["ch"] in XH_CHARS and g["blobs"] == 1:
                hs[r["source"]].append(g["base"] - g["top"])
    out.update({k: float(np.median(v)) for k, v in hs.items() if len(v) >= 5})
    return out


def analyse(records: list[dict], samples) -> dict | None:
    xhs = page_xheights(records)
    xhs.update({x.source: x.xh_px for x in samples if x.xh_px > 0 and x.source in xhs})   # calibrated scale
    if not xhs:
        return None
    bad = {x.key for x in samples if x.suspect and x.key}
    weak_src = {x.source for x in samples if x.weak}      # touching letters: only word gaps are trustworthy

    letter_gaps: list[float] = []
    pair_gaps: dict[str, list[float]] = defaultdict(list)
    word_gaps: list[float] = []
    heights: dict[str, list[float]] = defaultdict(list)
    own_heights: dict[str, list[float]] = defaultdict(list)   # top..own bottom (baseline-free)
    base_dev: list[float] = []
    slopes: list[float] = []
    n_glyphs = 0

    for r in records:
        xh = xhs.get(r["source"])
        if not xh:
            continue
        gl = [g for g in r["glyphs"] if (g["x1"] - g["x0"]) / xh <= max_width_xh(g["ch"])
              and f"{r['source']}:{r['line']}:{g['j']}" not in bad]
        slopes.append(math.degrees(math.atan(r["slope"])))
        weak = r["source"] in weak_src
        for g in ([] if weak else gl):
            n_glyphs += 1
            heights[g["ch"]].append((g["base"] - g["top"]) / xh)
            if g["ch"] in XH_CHARS and g["ch"] in BASELINE_SITTERS and g["blobs"] == 1:
                own_heights[g["ch"]].append((g["bot"] - g["top"]) / xh)
            if g["ch"] in BASELINE_SITTERS and g["ch"] not in "ij":
                base_dev.append((g["bot"] - g["base"]) / xh)
        for a, b in zip(gl, gl[1:]):
            if b["j"] != a["j"] + 1:
                continue
            gap = (b["x0"] - a["x1"]) / xh
            if not -0.6 < gap < 2.5:
                continue
            if a["word"] == b["word"]:
                if weak:
                    continue
                letter_gaps.append(gap)
                pair_gaps[a["ch"] + b["ch"]].append(gap)
            elif b["word"] == a["word"] + 1 and a["ch"].isalnum() and b["ch"].isalnum():
                word_gaps.append(gap)

    prof: dict = {"glyphs": n_glyphs, "lines": len(records)}

    # ---- spacing ---------------------------------------------------------------
    if len(letter_gaps) >= MIN_GAPS:
        srt = np.sort(letter_gaps)
        cut = int(0.05 * len(srt))
        prof["letter_gap"] = float(srt[cut:len(srt) - cut].mean())        # trimmed mean: a line's width follows the mean
        prof["letter_gap_median"] = float(np.median(letter_gaps))
        prof["letter_gap_spread"] = _mad_std(letter_gaps)
        prof["pair_gaps"] = {k: [float(np.median(v)), len(v)] for k, v in pair_gaps.items() if len(v) >= 2}
        prof["pair_all"] = {k: [float(np.mean(v)), len(v)] for k, v in pair_gaps.items()}
    if len(word_gaps) >= 6:
        prof["word_gap"] = float(np.median(word_gaps))
    prof["letter_gap_n"] = len(letter_gaps)
    prof["word_gap_n"] = len(word_gaps)

    # ---- relative size of every character (height above baseline / x-height) --------
    prof["rel_height"] = {c: [float(np.median(v)), len(v)] for c, v in heights.items() if len(v) >= 2}
    if "H" in prof["rel_height"] or "E" in prof["rel_height"]:
        caps = [prof["rel_height"][c][0] for c in "HEBDFLTZ" if c in prof["rel_height"]]
        if caps:
            prof["cap_ratio"] = float(np.median(caps))

    # ---- rhythm: how much the writer varies --------------------------------------
    lh = [np.std(np.log(np.clip(v, 0.2, None))) for c, v in own_heights.items() if len(v) >= 4]
    if lh:
        prof["size_jitter"] = float(np.median(lh))
    bs = _mad_std(base_dev)
    if not math.isnan(bs):
        prof["baseline_jitter"] = bs
    if slopes:
        prof["line_slope_deg"] = float(np.median(slopes))

    # ---- slant of upright strokes ----------------------------------------------------
    sl = []
    for s in samples:
        if s.synthetic or s.scribble or s.char not in "lIit1hbdkTf|":
            continue
        m = s.mask > 127
        ys, xs = np.nonzero(m)
        if len(xs) < 60:
            continue
        xs = xs - xs.mean(); ys = ys - ys.mean()
        mu02 = float((ys * ys).mean())
        if mu02 < 1e-6:
            continue
        shear = float((xs * ys).mean()) / mu02
        sl.append(math.degrees(math.atan(-shear)))
    if len(sl) >= 4:
        prof["slant_deg"] = float(np.median(sl))
    return prof


def cell_heights(samples) -> dict[str, list]:
    """Relative height (above baseline / x-height) of every character as written in the
    single-letter grid cells."""
    out: dict[str, list[float]] = defaultdict(list)
    for s in samples:
        if s.source != "template" or s.clipped or s.scribble or s.xh_px <= 0:
            continue
        out[s.char].append((s.baseline - s.ink_top) / s.xh_px)
    return out


def size_adjustments(profile: dict | None, samples) -> dict[str, float]:
    """How much each grid-cell glyph has to be scaled so that its size relative to the
    x-height matches how the person writes when writing sentences."""
    if not profile or not profile.get("rel_height"):
        return {}
    cells = cell_heights(samples)
    adj = {}
    for ch, (rel, n) in profile["rel_height"].items():
        cv = cells.get(ch)
        if n < 2 or not cv or len(cv) < 2:
            continue
        ratio = rel / float(np.median(cv))
        if abs(ratio - 1) > 0.03:
            adj[ch] = float(np.clip(ratio, 0.8, 1.22))
    return adj


def describe(profile: dict | None) -> list[dict]:
    """Short human-readable facts for the UI."""
    if not profile:
        return []
    out = []
    lg = profile.get("letter_gap")
    if lg is not None:
        out.append({"key": "letter_gap", "value": round(lg, 2), "n": profile.get("letter_gap_n", 0)})
    wg = profile.get("word_gap")
    if wg is not None:
        out.append({"key": "word_gap", "value": round(wg, 2), "n": profile.get("word_gap_n", 0)})
    if "slant_deg" in profile:
        out.append({"key": "slant", "value": round(profile["slant_deg"], 1)})
    if "cap_ratio" in profile:
        out.append({"key": "cap_ratio", "value": round(profile["cap_ratio"], 2)})
    if "baseline_jitter" in profile:
        out.append({"key": "baseline_jitter", "value": round(profile["baseline_jitter"], 3)})
    if "size_jitter" in profile:
        out.append({"key": "size_jitter", "value": round(profile["size_jitter"], 3)})
    return out
