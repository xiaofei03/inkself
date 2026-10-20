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
LABEL_H = 34            # top strip of each cell reserved for the printed label
BASE_Y = 172            # baseline, measured from the cell top
XH_Y = BASE_Y - 62
CAP_Y = BASE_Y - 108
MARK = 108              # marker side in px
CORNER_RECTS = {        # corner index -> (x0, y0)
    0: (92, 92), 1: (2280, 92), 2: (2280, 3318), 3: (92, 3318),
}
META_RECT = (1186, 92)  # meta marker (id 40 + variants)
CELLS_PER_PAGE = COLS * ROWS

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


@dataclass
class Cell:
    char: str
    vidx: int
    page: int
    x0: int
    y0: int


def layout(variants: int) -> tuple[list[Cell], int]:
    cells: list[Cell] = []
    k = 0
    for ch in CHARS:
        for v in range(variants):
            page, idx = divmod(k, CELLS_PER_PAGE)
            row, col = divmod(idx, COLS)
            cells.append(Cell(ch, v, page, GRID_X0 + col * CELL_W, GRID_Y0 + row * CELL_H))
            k += 1
    pages = (k + CELLS_PER_PAGE - 1) // CELLS_PER_PAGE
    return cells, pages


def _marker(img: np.ndarray, marker_id: int, x0: int, y0: int):
    m = cv2.aruco.generateImageMarker(_DICT, marker_id, MARK)
    img[y0:y0 + MARK, x0:x0 + MARK] = m


def grid_pages(variants: int) -> int:
    return layout(variants)[1]


def render_sentence_page(s: int, variants: int, title: str = "Handwriting font template") -> Image.Image:
    from .charset import SENTENCE_PAGES
    gp = grid_pages(variants)
    page = gp + s
    gray = np.full((H, W), 255, np.uint8)
    for c, (x0, y0) in CORNER_RECTS.items():
        _marker(gray, page * 4 + c, x0, y0)
    _marker(gray, 40 + variants, *META_RECT)
    img = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(img)
    f_big, f_small, f_prompt = _font(46), _font(28), _font(33)
    d.text((232, 92), f"Sentence page {s + 1}", fill=(60, 60, 60), font=f_big)
    d.text((232, 158), "Copy each grey sentence on the line below it,", fill=(90, 90, 90), font=f_small)
    d.text((232, 196), "in your everyday handwriting. Joined-up is fine.", fill=(90, 90, 90), font=f_small)
    d.text((232, 234), "Running out of room? Write a little smaller.", fill=(90, 90, 90), font=f_small)
    d.text((1300, 96), "Photo: flat, bright light, all 4 corner", fill=(90, 90, 90), font=f_small)
    d.text((1300, 132), "markers visible. No shadows.", fill=(90, 90, 90), font=f_small)
    guide, guide2 = (205, 215, 235), (224, 230, 243)
    lines = SENTENCE_PAGES[s] if s < len(SENTENCE_PAGES) else []
    for k in range(SENT_LINES):
        top = SENT_Y0 + k * SENT_PITCH
        if k < len(lines):
            d.text((SENT_X0, top + 4), lines[k], fill=(150, 150, 150), font=f_prompt)
        by = top + SENT_BASE
        d.line([SENT_X0, by, SENT_X1, by], fill=guide, width=3)
        for xx in range(SENT_X0, SENT_X1, 20):
            d.line([xx, by - 54, xx + 8, by - 54], fill=guide2, width=2)
        d.text((SENT_X0 - 70, by - 30), f"{k + 1}", fill=(185, 185, 185), font=f_small)
    return img


def render_page(page: int, variants: int = 3, title: str = "Handwriting font template") -> Image.Image:
    cells, pages = layout(variants)
    if page >= pages:
        return render_sentence_page(page - pages, variants, title)
    gray = np.full((H, W), 255, np.uint8)
    for c, (x0, y0) in CORNER_RECTS.items():
        _marker(gray, page * 4 + c, x0, y0)
    _marker(gray, 40 + variants, *META_RECT)
    img = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(img)

    f_big, f_small, f_lab = _font(46), _font(28), _font(26)
    d.text((232, 96), f"{title}  -  page {page + 1}/{pages}", fill=(60, 60, 60), font=f_big)
    d.text((232, 160), "Write each character inside its box, sitting on the solid line.",
           fill=(90, 90, 90), font=f_small)
    d.text((232, 200), "Use a dark pen. Keep inside the box. Each repeat: write naturally, not identically.",
           fill=(90, 90, 90), font=f_small)
    d.text((1300, 96), "Photo: flat, bright light, all 4 corner", fill=(90, 90, 90), font=f_small)
    d.text((1300, 132), "markers visible. No shadows.", fill=(90, 90, 90), font=f_small)

    guide = (205, 215, 235)
    guide2 = (222, 228, 242)
    border = (214, 214, 214)
    label = (196, 196, 196)
    for c in cells:
        if c.page != page:
            continue
        x0, y0 = c.x0, c.y0
        d.rectangle([x0, y0, x0 + CELL_W, y0 + CELL_H], outline=border, width=2)
        d.line([x0 + 6, y0 + BASE_Y, x0 + CELL_W - 6, y0 + BASE_Y], fill=guide, width=3)
        for xx in range(x0 + 8, x0 + CELL_W - 8, 16):      # dashed x-height line
            d.line([xx, y0 + XH_Y, xx + 8, y0 + XH_Y], fill=guide2, width=2)
        for xx in range(x0 + 8, x0 + CELL_W - 8, 10):      # dotted cap line
            d.line([xx, y0 + CAP_Y, xx + 3, y0 + CAP_Y], fill=guide2, width=2)
        d.text((x0 + 8, y0 + 3), f"{c.char}  {c.vidx + 1}", fill=label, font=f_lab)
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
    """Detect markers, return (warped gray page, page_index, variants_or_None)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    corners, ids = _detect(gray)
    src, dst = [], []
    pages, meta = [], None
    for c, i in zip(corners, ids):
        if i >= 40:
            meta = i - 40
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


def reference(page: int, variants: int) -> np.ndarray:
    """Blank printed page as a divisor: darkest value in a 7x7 neighbourhood, so a
    small misalignment of the scan does not leave ghost guide lines."""
    key = (page, variants)
    if key not in _REF_CACHE:
        g = np.array(render_page(page, variants).convert("L"), np.float32) / 255.0
        g = cv2.erode(g, np.ones((7, 7), np.uint8))
        _REF_CACHE[key] = np.clip(g, 0.5, 1.0)
    return _REF_CACHE[key]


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


def parse_sentence_page(warped: np.ndarray, s: int, variants: int):
    """Handwriting of one sentence page -> (samples, records, info)."""
    from .charset import SENTENCE_PAGES
    from .freeform import FreeformError, extract_lines, page_components
    if s >= len(SENTENCE_PAGES):
        return [], [], {}
    pg = grid_pages(variants) + s
    region = (slice(SENT_Y0, SENT_Y0 + SENT_LINES * SENT_PITCH), slice(SENT_X0, SENT_X1))
    alpha = ink_alpha(warped, ref=reference(pg, variants), region=region)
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
    sm, rec, info = extract_lines(alpha, lab, blobs, bands, SENTENCE_PAGES[s][:SENT_LINES], med_h, mw, f"sent:{s}")
    from .analysis import page_xheights
    xh = page_xheights(rec).get(f"sent:{s}")
    for x in sm:
        x.xh_hint = xh or 0.0
    return sm, rec, info


def parse_template_pages(images: list[np.ndarray], variants: int | None = None):
    """Returns (samples, report). Each image is a BGR photo/scan of one sheet."""
    samples: list[GlyphSample] = []
    report = {"pages_found": [], "errors": [], "records": [], "sentence_pages": []}
    cells_by_variants: dict[int, list[Cell]] = {}
    for idx, img in enumerate(images):
        try:
            warped, page, meta = flatten_page(img)
        except TemplateError as e:
            report["errors"].append(f"image {idx + 1}: {e}")
            continue
        v = meta or variants or 3
        if v not in cells_by_variants:
            cells_by_variants[v] = layout(v)[0]
        report["pages_found"].append(page + 1)
        if page >= layout(v)[1]:
            sm, rec, info = parse_sentence_page(warped, page - layout(v)[1], v)
            samples.extend(sm)
            report["records"].extend(rec)
            report["sentence_pages"].append({"page": page - layout(v)[1], **{k: x for k, x in info.items() if k != "records"}})
            continue
        region = (slice(GRID_Y0, GRID_Y0 + ROWS * CELL_H), slice(GRID_X0, GRID_X0 + COLS * CELL_W))
        alpha_page = ink_alpha(warped, ref=reference(page, v), region=region)
        for c in cells_by_variants[v]:
            if c.page != page:
                continue
            x0, y0 = c.x0 + 9, c.y0 + LABEL_H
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
            baseline = (BASE_Y - LABEL_H) - ty0
            samples.append(GlyphSample(
                sid=f"t{page}_{c.vidx}_{ord(c.char)}", key=f"t{page}_{c.vidx}_{ord(c.char)}", char=c.char, source="template", mask=m,
                baseline=float(baseline), clipped=bool(clipped), row=(c.y0 - GRID_Y0) // CELL_H,
            ))
    return samples, report
