"""Assemble a TrueType font (+WOFF2) from glyph samples.

Features
  * several real/synthetic variants per character
  * OpenType `calt` rules that rotate the variants along the text in a long,
    never-immediately-repeating pattern (state is carried across spaces)
  * pair kerning measured from the actual ink shapes (`kern`)
"""
from __future__ import annotations

import hashlib
import io
import random
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from fontTools.agl import UV2AGL
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables import ttProgram
from fontTools.ttLib.tables._g_l_y_f import Glyph, GlyphCoordinates

from .augment import synthesize
from .charset import BASELINE_SITTERS, CHARS, CMAP_ALIASES
from . import analysis, qa
from .samples import GlyphSample, compute_xheights, is_plausible, pick_diverse, prepare_samples
from .vectorize import mask_contours, to_truetype_contours

UPM = 1000
XH = 500


@dataclass
class BuildOptions:
    family: str = "My Handwriting"
    variants: int = 4          # 1..6
    weight: float = 0.0        # -1 thinner .. +1 bolder
    spacing: float = 1.0       # side bearing multiplier
    baseline_snap: float = 0.6 # 0 keep natural bounce .. 1 snap to baseline
    kerning: bool = True
    rotate: bool = True        # calt variant rotation
    seed: int = 1
    variation: float | None = None  # synthesised variation: 0 none .. 1.5 max; None = auto (from profile)
    profile: dict | None = None     # measured handwriting profile (see analysis.py)
    use_profile: bool = True        # apply spacing / word gap / size calibration from the profile
    scribble: bool = False          # now and then a crossed-out attempt in front of a letter
    scribble_rate: float = 0.015    # share of letters that get one (needs rotation, 2+ variants)


def glyph_name(ch: str) -> str:
    return UV2AGL.get(ord(ch)) or f"uni{ord(ch):04X}"


def vname(base: str, k: int) -> str:
    return base if k == 0 else f"{base}.v{k}"


# ---------------------------------------------------------------- selection

def choose_variants(samples: list[GlyphSample], opts: BuildOptions):
    """Return {char: [GlyphSample]*V} and per-char stats."""
    prepare_samples(samples)
    compute_xheights(samples)
    by_char: dict[str, list[GlyphSample]] = {}
    for s in samples:
        if s.enabled and not s.synthetic and not s.suspect and not s.weak and not s.scribble:
            by_char.setdefault(s.char, []).append(s)
    chosen: dict[str, list[GlyphSample]] = {}
    stats: dict[str, dict] = {}
    V = opts.variants
    for ch, cands in by_char.items():
        good = [c for c in cands if not c.clipped and is_plausible(c)] or [c for c in cands if is_plausible(c)] or cands
        real = pick_diverse(good, V)
        out = list(real)
        k = 0
        while len(out) < V:
            h = hashlib.md5(f"{opts.seed}:{ch}:{k}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            out.append(synthesize(real[k % len(real)], rng, opts.variation))
            k += 1
        chosen[ch] = out
        stats[ch] = {"real": len(real), "synthetic": V - len(real), "available": len(cands)}
    return chosen, stats


# ---------------------------------------------------------------- outlines

def _outline(sample: GlyphSample, opts: BuildOptions, size_adj: dict | None = None):
    """Return (contours [[(x,y,on)]], ink_w, y_top, y_bot) with ink left edge at x=0."""
    xh = max(sample.xh_px, 1.0)
    s = XH / xh
    if size_adj and sample.source == "template":
        s *= size_adj.get(sample.char, 1.0)
    baseline = sample.baseline
    if sample.char and sample.char in BASELINE_SITTERS and opts.baseline_snap > 0:
        off = float(np.clip(sample.ink_bottom - baseline, -0.6 * xh, 0.6 * xh))
        baseline = baseline + opts.baseline_snap * off
    level = float(np.clip(sample.level - 0.09 * opts.weight, 0.3, 0.7))
    cs = mask_contours(sample.mask.astype(np.float32) / 255.0, level=level)
    if not cs:
        return None
    allp = np.vstack([p for p, _ in cs])
    x0 = allp[:, 0].min()
    units = []
    for p, hole in cs:
        q = np.empty_like(p)
        q[:, 0] = (p[:, 0] - x0) * s
        q[:, 1] = (baseline - p[:, 1]) * s
        units.append((q, hole))
    tt = to_truetype_contours(units)
    if not tt:
        return None
    ys = [pt[1] for c in tt for pt in c]
    xs = [pt[0] for c in tt for pt in c]
    return tt, max(xs), max(ys), min(ys)


MID_MARKS = set("-+=")     # typeset around the middle of the x-height, wherever they were written


HIGH_MARKS = set("'\"")      # hang from the ascender line


def _recenter(ch: str, o):
    """Move - + = to the middle of the x-height, and ' " to the ascender line, when the
    writer put them far off (one stray cell would otherwise make them jump around)."""
    if o is None or ch not in MID_MARKS | HIGH_MARKS:
        return o
    tt, w, top, bot = o
    if ch in MID_MARKS:
        mid = (top + bot) / 2
        if 0.15 * XH <= mid <= 0.85 * XH:
            return o
        dy = 0.45 * XH - mid
    else:
        if 1.1 * XH <= top <= 1.6 * XH:
            return o
        dy = 1.4 * XH - top
    tt = [[(x, y + dy, on) for x, y, on in c] for c in tt]
    return tt, w, top + dy, bot + dy


def _make_glyph(contours, dx: float) -> Glyph:
    coords, flags, ends = [], [], []
    for c in contours:
        for x, y, on in c:
            coords.append((round(x + dx), round(y)))
            flags.append(1 if on else 0)
        ends.append(len(coords) - 1)
    g = Glyph()
    if not coords:
        g.numberOfContours = 0
        return g
    g.coordinates = GlyphCoordinates(coords)
    g.flags = bytearray(flags)
    g.endPtsOfContours = ends
    g.numberOfContours = len(ends)
    g.program = ttProgram.Program()
    g.program.fromBytecode(b"")
    return g


# ---------------------------------------------------------------- kerning

ROW0, ROW1, ROWSTEP = -320, 920, 8


def _profiles(contours, dx: float, adv: float):
    """Left/right ink profiles on a row grid (units), with a +-24 unit dilation."""
    n = (ROW1 - ROW0) // ROWSTEP
    sc = 4.0
    wpx = int((adv + 40) / sc) + 2
    canvas = np.zeros((n, wpx), np.uint8)
    for c in contours:
        pts = np.array([[(x + dx) / sc, (ROW1 - y) / ROWSTEP] for x, y, _ in c], np.float32)
        cv2.fillPoly(canvas, [np.round(pts).astype(np.int32)], 255)  # even-odd
    left = np.full(n, np.inf); right = np.full(n, -np.inf)
    for r in range(n):
        xs = np.where(canvas[r] > 0)[0]
        if len(xs):
            left[r] = xs.min() * sc; right[r] = (xs.max() + 1) * sc
    w = 3
    ld = np.full(n, np.inf); rd = np.full(n, -np.inf)
    for r in range(n):
        a, b = max(0, r - w), min(n, r + w + 1)
        ld[r] = left[a:b].min(); rd[r] = right[a:b].max()
    return ld, rd


def _repad(glyphs: dict, old: float, new: float):
    for g in glyphs.values():
        for v in g["variants"]:
            v["adv"] = v["adv"] - 2 * old + 2 * new
            v["lsb"] = new
        g["lsb"] = new
        g["adv"] = g["variants"][0]["adv"]


def compute_kerning(glyphs: dict[str, dict], pad: float, opts: BuildOptions):
    chars = [c for c in glyphs if c != " "]
    L, R, A = [], [], []
    for c in chars:
        g = glyphs[c]
        ld, rd = _profiles(g["contours"], g["lsb"], g["adv"])
        L.append(ld); R.append(rd); A.append(g["adv"])
    L = np.array(L); R = np.array(R); A = np.array(A)
    # gap[i, j] = min_y ( adv_i + left_j[y] - right_i[y] )
    with np.errstate(invalid="ignore"):
        d = A[:, None, None] + L[None, :, :] - R[:, None, :]
    d[~np.isfinite(d)] = np.inf
    gap = d.min(axis=2)
    target = 2.0 * pad * 0.95
    k = np.where(np.isfinite(gap), target - gap, 0.0)
    k = np.clip(k, -0.22 * UPM, 70) * 0.75
    pairs = []
    for i, a in enumerate(chars):
        for j, b in enumerate(chars):
            if abs(k[i, j]) >= 8:
                pairs.append((a, b, int(round(k[i, j]))))
    return pairs


# ---------------------------------------------------------------- rotation

def _allowed(V: int, state: tuple) -> list[int]:
    last = state[-1]
    if V >= 3:
        return [x for x in range(V) if x != last]
    if len(state) >= 2 and state[-1] == state[-2]:
        return [x for x in range(V) if x != last]
    return list(range(V))


def design_rotation(V: int, attempts: int = 400, seed: int = 11):
    """Find a long cycle of variant choices.

    The variant used for the next glyph depends on the variants of the previous
    k glyphs (k is chosen so that there are ~100+ states). We walk the state
    graph with a randomised Warnsdorff rule to get a long cycle: the same
    pattern only repeats after `period` glyphs, and equal letters never get
    the same variant twice in a row."""
    import itertools
    k = 3
    while k < 7:
        n = sum(1 for st in itertools.product(range(V), repeat=k)
                if all(st[i + 1] in _allowed(V, st[:i + 1]) for i in range(k - 1)))
        if n >= 100 or V >= 6:
            break
        k += 1
    rng = random.Random(seed)

    def succ(st):
        return [st[1:] + (x,) for x in _allowed(V, st)]

    best = None
    for _ in range(attempts):
        # start: k symbols that begin with 0
        st = [0]
        while len(st) < k:
            st.append(rng.choice(_allowed(V, tuple(st))))
        cur = tuple(st)
        path, seen = [cur], {cur}
        while True:
            cand = [n for n in succ(cur) if n not in seen]
            if not cand:
                break
            rng.shuffle(cand)
            cand.sort(key=lambda n: sum(1 for m in succ(n) if m not in seen))
            cur = cand[0]
            path.append(cur); seen.add(cur)
        closing = [j for j, p in enumerate(path) if p in succ(path[-1])]
        if not closing:
            continue
        j = closing[0]
        period = len(path) - j
        if best is None or period > best[0]:
            best = (period, path, j)
        if period >= len(seen) and period > 0.9 * len(path):
            pass
    period, path, j = best
    nxt = {p: path[i + 1][-1] for i, p in enumerate(path[:-1])}
    nxt[path[-1]] = path[j][-1]
    start = path[0]
    prefix = {start[:i]: start[i] for i in range(1, k)}
    seq = list(start)
    stt = tuple(start)
    for _ in range(60):
        x = nxt[stt]
        seq.append(x)
        stt = stt[1:] + (x,)
    return {"k": k, "next": nxt, "prefix": prefix, "period": period, "seq": seq[:60], "cycle": path[j:]}


def rotation_fea(V: int, classes: dict[int, str], tables) -> str:
    k = tables["k"]
    lines = ["lookup HW_ROTATE {"]
    for st, x in tables["next"].items():
        ctx = " ".join(f"@V{c}" for c in st)
        lines.append(f"  sub {ctx} @V0' by @V{x};")
    for pre, x in sorted(tables["prefix"].items(), key=lambda kv: -len(kv[0])):
        ctx = " ".join(f"@V{c}" for c in pre)
        lines.append(f"  sub {ctx} @V0' by @V{x};")
    lines.append("} HW_ROTATE;")
    return "\n".join(lines)


# ---------------------------------------------------------------- crossed-out letters

SCRIBBLE_TARGETS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def scribble_marks(samples: list[GlyphSample], opts: BuildOptions) -> tuple[list, bool]:
    """Outlines of the writer's own crossed-out attempts; a synthetic scribble drawn with
    their pen width when there are none. Returns (outlines, synthetic)."""
    from .scribble import pen_width, synthetic_mark
    outs = []
    for s in samples:
        if s.scribble and s.enabled:
            o = _outline(s, opts)
            if o and o[1] <= 2.2 * XH and o[2] <= 2.2 * XH and o[2] - o[3] >= 0.4 * XH:   # not a speck
                outs.append(_on_baseline(o))
    if outs:
        return outs, False
    real = [s for s in samples if s.source == "template" and not s.synthetic and not s.scribble]
    if not real:
        return [], True
    xh = float(np.median([s.xh_px for s in real if s.xh_px > 0] or [60.0]))
    pen = float(np.median([pen_width(s.mask > 127) for s in real[:40]]))
    for k in range(3):
        m = synthetic_mark(xh, pen, seed=opts.seed * 7 + k)
        pad = int(pen * 2 + 4)
        g = GlyphSample(sid=f"synth-x{k}", char="", source="synthetic", mask=m,
                        baseline=float(pad + 0.98 * xh), xh_px=xh, synthetic=True, scribble=True)
        o = _outline(g, opts)
        if o:
            outs.append(_on_baseline(o))
    return outs, True


def _on_baseline(o):
    """A crossed-out attempt stands on the line like the letter written after it."""
    tt, w, top, bot = o
    dy = -bot - 0.02 * XH
    return [[(x, y + dy, on) for x, y, on in c] for c in tt], w, top + dy, bot + dy


def scribble_fea(tables, targets: dict[int, list[tuple[str, str]]], rate: float, seed: int) -> tuple[str, dict]:
    """Contextual rule set that swaps a letter for its crossed-out version now and then.

    OpenType has no randomness, but the variant rotation already walks a long, irregular
    cycle of states. A handful of those states is picked, and in each one only a random
    part of the alphabet is affected, so where a crossed-out letter appears depends on the
    rotation *and* on the text: no fixed letter, no fixed spacing."""
    cyc = tables["cycle"]
    P = len(cyc)
    rng = random.Random(seed * 1009 + 17)
    # about one glyph in five is a space or punctuation mark, which never gets a scribble;
    # many states with a small share of the alphabet each keep the spacing irregular
    per_glyph = rate * 0.8
    n = int(np.clip(np.ceil(per_glyph * P / 0.3), 1, max(1, P // 4)))
    frac = float(np.clip(per_glyph * P / n, 0.1, 1.0))
    # spread the chosen states around the cycle, with jitter
    step = P / n
    picks = sorted({int((i * step + rng.uniform(0, step)) % P) for i in range(n)})
    lines, classes = [], []
    rules = []
    for pi, idx in enumerate(picks):
        st = cyc[idx]
        x = tables["next"][st]
        pairs = targets.get(x, [])
        if not pairs:
            continue
        sub = [p for p in pairs if rng.random() < frac] or [rng.choice(pairs)]
        src = " ".join(a for a, _ in sub); dst = " ".join(b for _, b in sub)
        classes.append(f"@SCS{pi} = [{src}];")
        classes.append(f"@SCD{pi} = [{dst}];")
        ctx = " ".join(f"@V{c}" for c in st)
        rules.append(f"  sub {ctx} @SCS{pi}' by @SCD{pi};")
    if not rules:
        return "", {}
    lines = classes + ["lookup HW_SCRIBBLE {"] + rules + ["} HW_SCRIBBLE;"]
    return "\n".join(lines), {"states": len(rules), "period": P, "letter_share": round(frac, 2),
                              "expected_rate": round(len(rules) * frac / P / 0.8, 4)}


# ---------------------------------------------------------------- main build

def build_font(samples: list[GlyphSample], opts: BuildOptions, out_dir: str, basename: str):
    V = max(1, min(6, int(opts.variants)))
    opts.variants = V
    prof = opts.profile if opts.use_profile else None
    if opts.variation is None:
        sj = (prof or {}).get("size_jitter")
        used_variation = float(np.clip(0.6 + 0.4 * sj / 0.07, 0.6, 1.3)) if sj else 1.0
    else:
        used_variation = float(opts.variation)
    opts_v = opts.variation
    opts.variation = used_variation
    chosen, stats = choose_variants(samples, opts)
    opts.variation = opts_v
    size_adj = analysis.size_adjustments(prof, samples)
    if not chosen:
        raise ValueError("No usable glyph samples.")

    lg = (prof or {}).get("letter_gap")
    pad = (float(np.clip(lg * XH / 2, 16, 95)) if lg is not None else 42.0) * opts.spacing
    glyphs: dict[str, dict] = {}     # char -> {"variants": [...], contours/lsb/adv of v0}
    all_top, all_bot = [], []
    qa_replaced: list[dict] = []
    qa_warnings: list[dict] = []
    for ch, vs in chosen.items():
        outs = []                                   # (sample, outline, problems)
        for s in vs:
            o = _recenter(ch, _outline(s, opts, size_adj))
            if o is not None:
                outs.append((s, o, qa.glyph_problems(ch, o[1], o[2], o[3])))
        good = [x for x in outs if not x[2]]
        if good and len(good) < len(outs):
            # a variant failed the glyph check (mis-cut, floating, ...): rebuild it from a
            # variant that passed, so the font keeps V distinct-looking variants
            fixed = []
            for i, (s, o, probs) in enumerate(outs):
                if not probs:
                    fixed.append((s, o, probs)); continue
                src = good[i % len(good)][0]
                h = hashlib.md5(f"{opts.seed}:{ch}:qa{i}".encode()).digest()
                rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
                alt = _recenter(ch, _outline(synthesize(src, rng, used_variation), opts, size_adj))
                if alt is None or qa.glyph_problems(ch, alt[1], alt[2], alt[3]):
                    alt = good[i % len(good)][1]
                qa_replaced.append({"char": ch, "variant": i, "sample": s.sid, "problems": probs})
                fixed.append((src, alt, []))
            outs = fixed
        elif outs and not good:
            qa_warnings.append({"char": ch, "problems": sorted({p for *_, ps in outs for p in ps})})
        vlist = []
        for _, (tt, w, top, bot), _ in outs:
            vlist.append({"contours": tt, "lsb": pad, "adv": w + 2 * pad, "top": top, "bot": bot})
            all_top.append(top); all_bot.append(bot)
        if not vlist:
            continue
        while len(vlist) < V:                       # a variant failed to vectorise
            vlist.append(vlist[len(vlist) % max(1, len(vlist))])
        glyphs[ch] = {"variants": vlist, "contours": vlist[0]["contours"],
                      "lsb": vlist[0]["lsb"], "adv": vlist[0]["adv"]}
    if not glyphs:
        raise ValueError("No glyph could be vectorised.")

    # The measured gaps are between ink boxes, while the kerning pass tightens pairs by their
    # closest points. Re-balance the side bearings so that the gaps this font produces for the
    # letter pairs the person actually wrote (same frequencies) average what they really wrote.
    pa = (prof or {}).get("pair_all")
    if pa and opts.kerning:
        pl = [(k[0], k[1], g, n) for k, (g, n) in pa.items() if k[0] in glyphs and k[1] in glyphs]
        tot = float(sum(n for *_, n in pl)) or 1.0
        target_gap = sum(g * n for _, _, g, n in pl) / tot * XH * opts.spacing
        for _ in range(3):
            km = {(a, b): v for a, b, v in compute_kerning(glyphs, pad, opts)}
            pred = sum((2 * pad + km.get((a, b), 0)) * n for a, b, _, n in pl) / tot
            if abs(pred - target_gap) < 3:
                break
            new_pad = float(np.clip(pad - (pred - target_gap) / 2, 10, 110))
            _repad(glyphs, pad, new_pad)
            pad = new_pad

    low_adv = [g["adv"] for c, g in glyphs.items() if c.islower()]
    med_adv = float(np.median(low_adv)) if low_adv else 400.0
    wg = (prof or {}).get("word_gap")
    if wg is not None:
        space_adv = round(float(np.clip(wg * XH - 2 * pad, 150, 700)))
    else:
        space_adv = round(max(220.0, 0.62 * med_adv))

    # ---- glyph table
    order = [".notdef"]
    metrics: dict[str, tuple[int, int]] = {".notdef": (500, 50)}
    glyf: dict[str, Glyph] = {}
    # .notdef: hollow box
    box_out = [(50, 0, True), (50, 700, True), (450, 700, True), (450, 0, True)]
    box_in = [(100, 50, True), (400, 50, True), (400, 650, True), (100, 650, True)]
    glyf[".notdef"] = _make_glyph([box_out, box_in], 0)
    cmap: dict[int, str] = {}
    classes: dict[int, list[str]] = {k: [] for k in range(V)}
    present = [c for c in CHARS if c in glyphs]

    def add(name, glyph, adv, lsb):
        order.append(name); glyf[name] = glyph; metrics[name] = (int(round(adv)), int(round(lsb)))

    # space (variants carry the rotation state across words)
    for k in range(V):
        n = vname("space", k)
        add(n, _make_glyph([], 0), space_adv, 0)
        classes[k].append(n)
    cmap[0x20] = "space"; cmap[0xA0] = "space"
    for ch in present:
        base = glyph_name(ch)
        cmap[ord(ch)] = base
        for k, v in enumerate(glyphs[ch]["variants"]):
            n = vname(base, k)
            g = _make_glyph(v["contours"], v["lsb"])
            add(n, g, v["adv"], v["lsb"])
            classes[k].append(n)
    for cp, target in CMAP_ALIASES.items():
        if target in glyphs:
            cmap[cp] = glyph_name(target)

    # ---- crossed-out attempts (optional): "<scribble> <letter>" glyphs, swapped in by calt
    sc_targets: dict[int, list[tuple[str, str]]] = {}
    sc_info = {"on": False}
    sc_ext: list[float] = []
    if opts.scribble:
        if V < 2 or not opts.rotate:
            sc_info["reason"] = "needs_rotation"
        else:
            marks, synth = scribble_marks(samples, opts)
            if not marks:
                sc_info["reason"] = "no_marks"
            for ch in (SCRIBBLE_TARGETS if marks else ""):
                if ch not in glyphs:
                    continue
                base = glyph_name(ch)
                for k, v in enumerate(glyphs[ch]["variants"]):
                    h = int(hashlib.md5(f"{opts.seed}:{ch}:{k}:x".encode()).hexdigest()[:8], 16)
                    mt, mw, mtop, mbot = marks[h % len(marks)]
                    gap = pad * (1.6 + 0.8 * ((h >> 8) % 100) / 100)   # a slightly uneven restart
                    shift = mw + gap
                    cont = [[(x + v["lsb"], y, on) for x, y, on in c] for c in mt]
                    cont += [[(x + v["lsb"] + shift, y, on) for x, y, on in c] for c in v["contours"]]
                    n = vname(base, k) + ".sc"
                    add(n, _make_glyph(cont, 0), v["adv"] + shift, v["lsb"])
                    sc_ext.extend((mtop, mbot))
                    sc_targets.setdefault(k, []).append((vname(base, k), n))
            sc_info.update({"marks": len(marks), "synthetic": synth})

    full_asc = int(max(850, max(all_top + sc_ext) + 40))            # never clip any glyph (Windows)
    full_desc = int(max(260, -min(all_bot + sc_ext) + 40))
    asc = int(max(820, np.percentile(all_top, 97) + 50))    # line spacing: ignore rare tall glyphs
    desc = int(max(240, -np.percentile(all_bot, 3) + 50))
    cap = int(np.median([glyphs[c]["variants"][0]["top"] for c in "HEBDF" if c in glyphs] or [700]))

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf)
    metrics = {n: (adv, (int(glyf[n].xMin) if glyf[n].numberOfContours else 0))
               for n, (adv, _) in metrics.items()}
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=asc, descent=-desc, lineGap=0)
    fam = re.sub(r"[^A-Za-z0-9 _-]", "", opts.family).strip() or "My Handwriting"
    ps = re.sub(r"[^A-Za-z0-9]", "", fam) or "MyHandwriting"
    fb.setupNameTable({
        "familyName": fam, "styleName": "Regular", "fullName": fam,
        "psName": ps + "-Regular", "uniqueFontIdentifier": f"{ps}-Regular-1.0",
        "version": "Version 1.000", "copyright": "Generated from the owner's own handwriting.",
    })
    fb.setupOS2(sTypoAscender=asc, sTypoDescender=-desc, sTypoLineGap=0, usWinAscent=full_asc,
                usWinDescent=full_desc, sxHeight=XH, sCapHeight=cap, achVendID="HNDW",
                usWeightClass=400, fsType=0)
    fb.setupPost(keepGlyphNames=True)
    font = fb.font
    os2 = font["OS/2"]
    os2.version = 4
    os2.fsSelection = (1 << 6) | (1 << 7)     # REGULAR | USE_TYPO_METRICS
    font["head"].macStyle = 0
    # Office (Word, WPS) uses these bit fields to decide which scripts a font supports;
    # left at zero, the font may be hidden from the menu or treated as missing.
    os2.recalcUnicodeRanges(font)
    os2.recalcCodePageRanges(font)
    os2.ulCodePageRange1 |= 1                 # Latin 1, whatever the heuristics say

    # ---- OpenType features
    fea = ["languagesystem DFLT dflt;", "languagesystem latn dflt;"]
    rot_info = None
    if V > 1:
        for k in range(V):
            fea.append(f"@V{k} = [{' '.join(classes[k])}];")
        for k in range(1, V):          # ss01.. = "write everything with variant k+1"
            fea.append(f"feature ss{k:02d} {{ sub @V0 by @V{k}; }} ss{k:02d};")
    if opts.rotate and V > 1:
        tables = design_rotation(V)
        rot_info = {"period": tables["period"], "context": tables["k"], "preview_sequence": tables["seq"][:30]}
        fea.append(rotation_fea(V, classes, tables))
        calt = ["lookup HW_ROTATE;"]
        if sc_targets:
            rate = float(np.clip(opts.scribble_rate, 0.002, 0.1))
            sfea, sstat = scribble_fea(tables, sc_targets, rate, opts.seed)
            if sfea:
                fea.append(sfea)
                calt.append("lookup HW_SCRIBBLE;")
                sc_info.update({"on": True, "rate": rate, **sstat})
        fea.append("feature calt { " + " ".join(calt) + " } calt;")
    kern_pairs = []
    n_obs_pairs = 0
    if opts.kerning:
        kern_pairs = compute_kerning(glyphs, pad, opts)
        obs = (prof or {}).get("pair_gaps") or {}
        if obs:
            km = {(a, b): v for a, b, v in kern_pairs}
            for pair, (g, n) in obs.items():
                a, b = pair[0], pair[1]
                if a not in glyphs or b not in glyphs or n < 2:
                    continue
                target = g * XH - 2 * pad
                km[(a, b)] = int(round(np.clip(0.5 * km.get((a, b), 0) + 0.5 * target, -0.22 * UPM, 120)))
                n_obs_pairs += 1
            kern_pairs = [(a, b, v) for (a, b), v in km.items() if abs(v) >= 6]
        used = sorted({c for a, b, _ in kern_pairs for c in (a, b)})
        for c in used:
            base = glyph_name(c)
            fea.append(f"@K_{base} = [{' '.join(vname(base, k) for k in range(V))}];")
        fea.append("feature kern {")
        for a, b, v in kern_pairs:
            fea.append(f"  pos @K_{glyph_name(a)} @K_{glyph_name(b)} {v};")
        fea.append("} kern;")
    addOpenTypeFeaturesFromString(font, "\n".join(fea))

    import os
    os.makedirs(out_dir, exist_ok=True)
    ttf = os.path.join(out_dir, basename + ".ttf")
    font.save(ttf)
    errs = qa.check_font(ttf, present)
    if errs:
        os.remove(ttf)
        raise qa.FontQAError("Generated font failed the quality check: " + "; ".join(errs))
    woff2 = os.path.join(out_dir, basename + ".woff2")
    f2 = TTFont(ttf)
    f2.flavor = "woff2"
    f2.save(woff2)

    missing = [c for c in CHARS if c not in glyphs]
    report = {
        "family": fam, "variants": V, "glyph_count": len(order),
        "characters": len(present), "missing": missing,
        "per_char": {c: stats[c] for c in present},
        "real_total": sum(stats[c]["real"] for c in present),
        "synthetic_total": sum(stats[c]["synthetic"] for c in present),
        "kern_pairs": len(kern_pairs), "rotation": rot_info,
        "qa": {"replaced_variants": qa_replaced, "warnings": qa_warnings},
        "scribble": sc_info,
        "applied": {"profile": bool(prof), "pad": round(pad, 1), "space": int(space_adv),
                    "variation": round(used_variation, 2), "size_adjusted_chars": len(size_adj),
                    "observed_pairs": n_obs_pairs},
        "files": {"ttf": ttf, "woff2": woff2},
        "sizes": {"ttf": os.path.getsize(ttf), "woff2": os.path.getsize(woff2)},
    }
    return report
