"""Printable sample sheets with ArUco corner markers, and the parser that
turns a photo/scan of a filled sheet back into per-character samples."""
from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .charset import CHARS
from .samples import GlyphSample

# ---- canonical page geometry (A4 @ 300 dpi) -------------------------------
W, H = 2480, 3508
COLS, ROWS = 10, 12
GRID_X0, GRID_Y0 = 215, 330
CELL_W, CELL_H = 205, 247
MARK = 108              # marker side in px
CORNER_RECTS = {        # corner index -> (x0, y0)
    0: (92, 92), 1: (2280, 92), 2: (2280, 3318), 3: (92, 3318),
}
META_RECT = (1186, 92)  # meta marker (id meta_base + variants)
CELLS_PER_PAGE = COLS * ROWS


@dataclass(frozen=True)
class Style:
    """Per-version cell layout and print style. The meta marker tells the parser
    which version a photographed sheet is, so sheets printed earlier keep working."""
    version: int
    meta_base: int          # meta marker id = meta_base + variants
    label_h: int            # top strip of each cell holding the printed label; never parsed
    base_y: int             # baseline, measured from the cell top
    xh: int                 # x-height guide above the baseline
    cap: int                # cap-height guide above the baseline
    ref_floor: float        # darkest value the reference page may divide out


STYLES = {
    # v1: small light-grey label in a 34px strip
    1: Style(1, 40, 34, 172, 62, 108, 0.5),
    # v2: large dark label in a 50px tinted strip; sentence prompts larger and darker,
    #     removed again with the known prompt mask
    2: Style(2, 44, 50, 180, 58, 102, 0.35),
}
CURRENT = 2
LABEL_H = STYLES[CURRENT].label_h
BASE_Y = STYLES[CURRENT].base_y
XH_Y = BASE_Y - STYLES[CURRENT].xh
CAP_Y = BASE_Y - STYLES[CURRENT].cap

PUNCT_NAMES = {
    ".": "period", ",": "comma", "!": "exclamation", "?": "question", "'": "apostrophe",
    '"': "quote", "-": "hyphen", ":": "colon", ";": "semicolon", "(": "left paren",
    ")": "right paren", "&": "and", "@": "at", "#": "hash", "$": "dollar", "%": "percent",
    "+": "plus", "=": "equals", "/": "slash", "*": "star", "_": "underscore",
}


def decode_meta(marker_id: int) -> tuple[int, int]:
    """Meta marker id -> (style version, variants per character)."""
    if marker_id > STYLES[2].meta_base:
        return 2, marker_id - STYLES[2].meta_base
    return 1, marker_id - STYLES[1].meta_base

# ---- sentence pages (connected writing on ruled lines) -----------------------
SENT_LINES = 14
SENT_Y0, SENT_PITCH = 330, 205
SENT_X0, SENT_X1 = 215, 2265
SENT_BASE = 165          # writing baseline, from the top of a line block
SENT_BAND = (44, 245)    # rows of a block that may contain handwriting

_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def _font(size: int):
    for name in ("DejaVuSans.ttf", "Arial.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _bold(size: int):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return _font(size)


@dataclass
class Cell:
    char: str
    vidx: int
    page: int
    x0: int
    y0: int
    mistake: str = ""       # practice cell: this word is written and then crossed out
    how: str = ""           # "scribble" (scribbled over) or "strike" (struck through)


# Optional practice row (v2): short words, crossed out on purpose. Writers who never make
# a mistake on the sheet still get their own crossed-out attempts for the font effect.
# Kept to one or two letters: the font places a mark in front of a single letter.
MISTAKES = [("a", "scribble"), ("to", "strike"), ("e", "scribble"), ("in", "strike"),
            ("s", "scribble"), ("of", "strike"), ("n", "scribble"), ("it", "strike"),
            ("r", "scribble"), ("on", "strike")]


def layout(variants: int, version: int = CURRENT) -> tuple[list[Cell], int]:
    cells: list[Cell] = []
    k = 0

    def place(**kw):
        nonlocal k
        page, idx = divmod(k, CELLS_PER_PAGE)
        row, col = divmod(idx, COLS)
        cells.append(Cell(page=page, x0=GRID_X0 + col * CELL_W, y0=GRID_Y0 + row * CELL_H, **kw))
        k += 1

    for ch in CHARS:
        for v in range(variants):
            place(char=ch, vidx=v)
    if version >= 2:
        k = -(-k // COLS) * COLS                     # practice row starts on a fresh row
        for i, (word, how) in enumerate(MISTAKES):
            place(char="", vidx=i, mistake=word, how=how)
    pages = (k + CELLS_PER_PAGE - 1) // CELLS_PER_PAGE
    return cells, pages


def _marker(img: np.ndarray, marker_id: int, x0: int, y0: int):
    m = cv2.aruco.generateImageMarker(_DICT, marker_id, MARK)
    img[y0:y0 + MARK, x0:x0 + MARK] = m


def grid_pages(variants: int, version: int = CURRENT) -> int:
    return layout(variants, version)[1]


def sentence_lines(s: int, version: int = CURRENT) -> list[str]:
    from .charset import SENTENCE_PAGES, SENTENCE_PAGES_V1
    pages = SENTENCE_PAGES_V1 if version == 1 else SENTENCE_PAGES
    return pages[s][:SENT_LINES] if s < len(pages) else []


def _sentence_prompt(d, k: int, text: str, version: int):
    top = SENT_Y0 + k * SENT_PITCH
    if version == 1:
        d.text((SENT_X0, top + 4), text, fill=(150, 150, 150), font=_font(33))
    else:
        d.text((SENT_X0, top + 2), text, fill=(105, 105, 105), font=_font(42))


def render_sentence_page(s: int, variants: int, title: str = "Handwriting font template",
                         version: int = CURRENT) -> Image.Image:
    gp = grid_pages(variants, version)
    page = gp + s
    gray = np.full((H, W), 255, np.uint8)
    for c, (x0, y0) in CORNER_RECTS.items():
        _marker(gray, page * 4 + c, x0, y0)
    _marker(gray, STYLES[version].meta_base + variants, *META_RECT)
    img = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(img)
    f_big, f_small = _font(46), _font(28)
    d.text((232, 92), f"Sentence page {s + 1}", fill=(60, 60, 60), font=f_big)
    d.text((232, 158), "Copy each grey sentence on the line below it,", fill=(90, 90, 90), font=f_small)
    d.text((232, 196), "in your everyday handwriting. Joined-up is fine.", fill=(90, 90, 90), font=f_small)
    d.text((232, 234), "Running out of room? Write a little smaller.", fill=(90, 90, 90), font=f_small)
    d.text((1300, 96), "Photo: flat, bright light, all 4 corner", fill=(90, 90, 90), font=f_small)
    d.text((1300, 132), "markers visible. No shadows.", fill=(90, 90, 90), font=f_small)
    guide, guide2 = (205, 215, 235), (224, 230, 243)
    lines = sentence_lines(s, version)
    for k in range(SENT_LINES):
        top = SENT_Y0 + k * SENT_PITCH
        if k < len(lines):
            _sentence_prompt(d, k, lines[k], version)
        by = top + SENT_BASE
        d.line([SENT_X0, by, SENT_X1, by], fill=guide, width=3)
        for xx in range(SENT_X0, SENT_X1, 20):
            d.line([xx, by - 54, xx + 8, by - 54], fill=guide2, width=2)
        d.text((SENT_X0 - 70, by - 30), f"{k + 1}", fill=(185, 185, 185), font=f_small)
    return img


def _cell_label(d, c: Cell, st: Style):
    x0, y0 = c.x0, c.y0
    if st.version == 1:
        d.text((x0 + 8, y0 + 3), f"{c.char}  {c.vidx + 1}", fill=(196, 196, 196), font=_font(26))
        return
    # tinted strip with a rule under it, so it reads as "label, not for writing"
    tint = (246, 232, 226) if c.mistake else (238, 238, 238)
    d.rectangle([x0 + 2, y0 + 2, x0 + CELL_W - 2, y0 + st.label_h], fill=tint)
    d.line([x0 + 2, y0 + st.label_h, x0 + CELL_W - 2, y0 + st.label_h], fill=(190, 190, 190), width=2)
    f_ch = _bold(38)
    if c.mistake:
        d.text((x0 + 12, y0 + 36), c.mistake, fill=(45, 45, 45), font=f_ch, anchor="ls")
        nx = x0 + 12 + int(d.textlength(c.mistake, font=f_ch)) + 10
        how = "scribble over" if c.how == "scribble" else "strike out"
        size = 22
        while size > 15 and d.textlength(how, font=_font(size)) > x0 + CELL_W - 10 - nx:
            size -= 1
        d.text((nx, y0 + 34), how, fill=(150, 60, 40), font=_font(size), anchor="ls")
        return
    d.text((x0 + 12, y0 + 36), c.char, fill=(45, 45, 45), font=f_ch, anchor="ls")
    name = PUNCT_NAMES.get(c.char)
    if name:
        nx = x0 + 12 + int(d.textlength(c.char, font=f_ch)) + 10
        size = 22
        while size > 15 and d.textlength(name, font=_font(size)) > x0 + CELL_W - 36 - nx:
            size -= 1
        d.text((nx, y0 + 34), name, fill=(110, 110, 110), font=_font(size), anchor="ls")
    d.text((x0 + CELL_W - 12, y0 + 34), str(c.vidx + 1), fill=(150, 150, 150), font=_font(22), anchor="rs")


def render_page(page: int, variants: int = 3, title: str = "Handwriting font template",
                version: int = CURRENT) -> Image.Image:
    cells, pages = layout(variants, version)
    if page >= pages:
        return render_sentence_page(page - pages, variants, title, version)
    st = STYLES[version]
    gray = np.full((H, W), 255, np.uint8)
    for c, (x0, y0) in CORNER_RECTS.items():
        _marker(gray, page * 4 + c, x0, y0)
    _marker(gray, st.meta_base + variants, *META_RECT)
    img = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(img)

    f_big, f_small = _font(46), _font(28)
    d.text((232, 96), f"{title}  -  page {page + 1}/{pages}", fill=(60, 60, 60), font=f_big)
    first = ("Write each character inside its box, sitting on the solid line." if version == 1 else
             "Write each character below its grey label, sitting on the solid line.")
    d.text((232, 160), first, fill=(90, 90, 90), font=f_small)
    d.text((232, 200), "Use a dark pen. Keep inside the box. Each repeat: write naturally, not identically.",
           fill=(90, 90, 90), font=f_small)
    if any(c.mistake and c.page == page for c in cells):
        d.text((232, 240), "Pink row (optional): write the word, then cross it out as labelled - "
               "for a rare, real-looking correction in your font.", fill=(150, 60, 40), font=f_small)
    d.text((1300, 96), "Photo: flat, bright light, all 4 corner", fill=(90, 90, 90), font=f_small)
    d.text((1300, 132), "markers visible. No shadows.", fill=(90, 90, 90), font=f_small)

    guide = (205, 215, 235)
    guide2 = (222, 228, 242)
    border = (214, 214, 214)
    by, xy, cy = st.base_y, st.base_y - st.xh, st.base_y - st.cap
    for c in cells:
        if c.page != page:
            continue
        x0, y0 = c.x0, c.y0
        d.rectangle([x0, y0, x0 + CELL_W, y0 + CELL_H], outline=border, width=2)
        d.line([x0 + 6, y0 + by, x0 + CELL_W - 6, y0 + by], fill=guide, width=3)
        for xx in range(x0 + 8, x0 + CELL_W - 8, 16):      # dashed x-height line
            d.line([xx, y0 + xy, xx + 8, y0 + xy], fill=guide2, width=2)
        for xx in range(x0 + 8, x0 + CELL_W - 8, 10):      # dotted cap line
            d.line([xx, y0 + cy, xx + 3, y0 + cy], fill=guide2, width=2)
        _cell_label(d, c, st)
    return img


def render_pdf(variants: int = 3, sentences: int = 1) -> bytes:
    _, pages = layout(variants)
    imgs = [render_page(p, variants) for p in range(pages)]
    imgs += [render_sentence_page(k, variants) for k in range(max(0, min(2, sentences)))]
    buf = io.BytesIO()
    imgs[0].save(buf, format="PDF", save_all=True, append_images=imgs[1:], resolution=300.0)
    return buf.getvalue()


# ---- parsing ----------------------------------------------------------------

class TemplateError(Exception):
    pass


def _detect(gray: np.ndarray):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(_DICT, params)
    scale = 1.0
    work = gray
    long_side = max(gray.shape)
    if long_side > 4200:
        scale = 4200 / long_side
        work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for attempt in (work, cv2.createCLAHE(3.0, (8, 8)).apply(work)):
        corners, ids, _ = det.detectMarkers(attempt)
        if ids is not None and len(ids) >= 3:
            return [c.reshape(4, 2) / scale for c in corners], ids.flatten().tolist()
    return [], []


def flatten_page(img_bgr: np.ndarray):
    """Detect markers, return (warped gray page, page_index, meta_marker_id_or_None)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids = _detect(gray)
    src, dst = [], []
    pages, meta = [], None
    for c, i in zip(corners, ids):
        if i >= 40:
            meta = i
            x0, y0 = META_RECT
        else:
            pages.append(i // 4)
            x0, y0 = CORNER_RECTS[i % 4]
        quad = [(x0, y0), (x0 + MARK, y0), (x0 + MARK, y0 + MARK), (x0, y0 + MARK)]
        src.extend(c.tolist())
        dst.extend(quad)
    if len(pages) < 3 and not (len(pages) >= 2 and meta is not None):
        raise TemplateError("Could not find the 4 corner markers. Make sure all four corners "
                            "of the printed sheet are visible, flat and well lit.")
    page = max(set(pages), key=pages.count)
    # drop markers belonging to another page id (misdetections)
    keep_src, keep_dst = [], []
    n = 0
    for c, i in zip(corners, ids):
        ok = (i >= 40) or (i // 4 == page)
        for _ in range(4):
            if ok:
                keep_src.append(src[n]); keep_dst.append(dst[n])
            n += 1
    Hm, _ = cv2.findHomography(np.float32(keep_src), np.float32(keep_dst), 0)
    if Hm is None:
        raise TemplateError("Could not align the sheet.")
    warped = cv2.warpPerspective(gray, Hm, (W, H), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, page, meta


def ink_alpha(gray: np.ndarray, thr: float | None = None, soft: float = 0.17,
              ref: np.ndarray | None = None, region=None, cap: float = 0.85) -> np.ndarray:
    """Flat-field normalise and return a soft ink mask in 0..1.

    ref    optional canonical blank page (0..1): printed guides are divided out.
    thr    iso-level in normalised intensity; None = adapt to how dark this
           page's ink is (so pale pencil works as well as a black marker).
    """
    g = gray.astype(np.float32)
    bg = cv2.dilate(g, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
    bg = cv2.GaussianBlur(bg, (0, 0), 14)
    norm = np.clip(g / np.maximum(bg, 40), 0, 1.2)
    if ref is not None:
        norm = np.clip(norm / ref, 0, 1.2)
    if thr is None:
        sub = norm if region is None else norm[region]
        ink_p = float(np.percentile(sub, 0.3))
        thr = float(np.clip(0.5 * (1 + ink_p), 0.62, cap))
    return np.clip((thr + soft - norm) / (2 * soft), 0, 1)


_REF_CACHE: dict = {}


def reference(page: int, variants: int, version: int = CURRENT) -> np.ndarray:
    """Blank printed page as a divisor: darkest value in a 7x7 neighbourhood, so a
    small misalignment of the scan does not leave ghost guide lines."""
    key = (page, variants, version)
    if key not in _REF_CACHE:
        g = np.array(render_page(page, variants, version=version).convert("L"), np.float32) / 255.0
        g = cv2.erode(g, np.ones((7, 7), np.uint8))
        _REF_CACHE[key] = np.clip(g, STYLES[version].ref_floor, 1.0)
    return _REF_CACHE[key]


def prompt_mask(s: int, version: int) -> np.ndarray:
    """Where the printed sentence prompts of a sentence page are, grown by a few px."""
    key = ("prompt", s, version)
    if key not in _REF_CACHE:
        im = Image.new("RGB", (W, H), (255, 255, 255))
        d = ImageDraw.Draw(im)
        for k, text in enumerate(sentence_lines(s, version)):
            _sentence_prompt(d, k, text, version)
        m = np.array(im.convert("L")) < 250
        _REF_CACHE[key] = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    return _REF_CACHE[key]


def drop_printed(alpha: np.ndarray, printed: np.ndarray, frac: float = 0.75) -> np.ndarray:
    """Remove ink blobs that lie (almost) entirely on printed text: what is left of a
    prompt when the print came out darker than the reference. Handwriting that crosses
    the print reaches outside it and is kept whole."""
    binm = (alpha > 0.35).astype(np.uint8)
    n, lab = cv2.connectedComponents(binm, connectivity=8)
    if n <= 1:
        return alpha
    total = np.bincount(lab.ravel(), minlength=n)
    inside = np.bincount(lab[printed], minlength=n)
    drop = inside >= frac * np.maximum(total, 1)
    drop[0] = False
    out = alpha.copy()
    out[drop[lab]] = 0
    # faint fringe below the blob threshold that sits on the print
    out[printed & (lab == 0)] = 0
    return out


def _clean_cell(alpha: np.ndarray):
    """Remove specks and border-touching leftovers; return cleaned alpha."""
    binm = (alpha > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binm, connectivity=8)
    if n <= 1:
        return alpha, False, 0
    h, w = binm.shape
    areas = stats[1:, cv2.CC_STAT_AREA]
    amax = areas.max()
    keep = np.zeros(n, bool)
    clipped = False
    for i in range(1, n):
        x, y, bw, bh, a = stats[i]
        touches = x <= 0 or y <= 0 or x + bw >= w or y + bh >= h
        if a < 14:
            continue
        if touches and a < 0.25 * amax:
            continue
        keep[i] = True
        clipped |= touches
    out = alpha * keep[lab]
    return out, clipped, int(keep.sum())


def parse_sentence_page(warped: np.ndarray, s: int, variants: int, version: int = CURRENT):
    """Handwriting of one sentence page -> (samples, records, info)."""
    from .freeform import FreeformError, extract_lines, page_components
    lines = sentence_lines(s, version)
    if not lines:
        return [], [], {}
    pg = grid_pages(variants, version) + s
    region = (slice(SENT_Y0, SENT_Y0 + SENT_LINES * SENT_PITCH), slice(SENT_X0, SENT_X1))
    alpha = ink_alpha(warped, ref=reference(pg, variants, version), region=region)
    if version >= 2:
        alpha = drop_printed(alpha, prompt_mask(s, version))
    keep = np.zeros_like(alpha)
    bands = []
    for k in range(SENT_LINES):
        top = SENT_Y0 + k * SENT_PITCH
        y0, y1 = top + SENT_BAND[0], top + SENT_BAND[1]
        keep[y0:y1, SENT_X0 - 20:SENT_X1 + 20] = 1
        bands.append((y0, y1))
    alpha = alpha * keep
    try:
        _, lab, blobs, med_h, mw = page_components(alpha)
    except FreeformError:
        return [], [], {}
    sm, rec, info = extract_lines(alpha, lab, blobs, bands, lines, med_h, mw, f"sent:{s}")
    from .analysis import page_xheights
    xh = page_xheights(rec).get(f"sent:{s}")
    for x in sm:
        x.xh_hint = xh or 0.0
    return sm, rec, info


def parse_template_pages(images: list[np.ndarray], variants: int | None = None):
    """Returns (samples, report). Each image is a BGR photo/scan of one sheet."""
    samples: list[GlyphSample] = []
    report = {"pages_found": [], "errors": [], "records": [], "sentence_pages": []}
    layouts: dict[tuple, tuple[list[Cell], int]] = {}
    for idx, img in enumerate(images):
        try:
            warped, page, meta = flatten_page(img)
        except TemplateError as e:
            report["errors"].append(f"image {idx + 1}: {e}")
            continue
        version, v = decode_meta(meta) if meta is not None else (CURRENT, 0)
        v = v or variants or 3
        st = STYLES[version]
        crop_top = st.label_h + (2 if version >= 2 else 0)   # v2: skip the rule under the label
        if (v, version) not in layouts:
            layouts[v, version] = layout(v, version)
        cells, gp = layouts[v, version]
        report["pages_found"].append(page + 1)
        if page >= gp:
            sm, rec, info = parse_sentence_page(warped, page - gp, v, version)
            samples.extend(sm)
            report["records"].extend(rec)
            report["sentence_pages"].append({"page": page - gp, **{k: x for k, x in info.items() if k != "records"}})
            continue
        region = (slice(GRID_Y0, GRID_Y0 + ROWS * CELL_H), slice(GRID_X0, GRID_X0 + COLS * CELL_W))
        alpha_page = ink_alpha(warped, ref=reference(page, v, version), region=region)
        for c in cells:
            if c.page != page:
                continue
            x0, y0 = c.x0 + 9, c.y0 + crop_top
            x1, y1 = c.x0 + CELL_W - 9, c.y0 + CELL_H - 7
            a = alpha_page[y0:y1, x0:x1]
            a, clipped, ncomp = _clean_cell(a)
            ys, xs = np.where(a > 0.5)
            if len(xs) < 30:
                continue
            top, bot, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            pad = 3
            ty0, ty1 = max(0, top - pad), min(a.shape[0], bot + pad)
            tx0, tx1 = max(0, left - pad), min(a.shape[1], right + pad)
            m = (a[ty0:ty1, tx0:tx1] * 255).astype(np.uint8)
            baseline = (st.base_y - crop_top) - ty0
            row = (c.y0 - GRID_Y0) // CELL_H
            if c.mistake:
                # crossed out on purpose: a scribble sample for the optional font effect, never
                # a glyph; user_set keeps the automatic mistake checks from overruling it
                sid = f"t{page}_m{c.vidx}"
                samples.append(GlyphSample(
                    sid=sid, key=sid, char="", source="template", mask=m, baseline=float(baseline),
                    clipped=bool(clipped), row=row, scribble=True, user_set=True))
                continue
            samples.append(GlyphSample(
                sid=f"t{page}_{c.vidx}_{ord(c.char)}", key=f"t{page}_{c.vidx}_{ord(c.char)}", char=c.char, source="template", mask=m,
                baseline=float(baseline), clipped=bool(clipped), row=row,
            ))
    return samples, report
