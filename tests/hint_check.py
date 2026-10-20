"""Check that the printed labels and sentence prompts never end up as ink.

For each template style and several print/photo conditions it photographs
  * blank sheets: nothing may be extracted,
  * filled sheets: each extracted glyph must be as tall as the ink actually written
    (a label leaking into the crop makes it taller), and sentence pages must still align.

usage: python tests/hint_check.py FONTS_DIR
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np
import make_synthetic as M
from engine import template as T

FONTS = sys.argv[1]
PEN = os.path.join(FONTS, "PatrickHand-Regular.ttf")
V = 2
_render = T.render_page

# name: (print gamma (>1 = printer/camera renders greys darker), photo long side, blur)
CONDITIONS = {
    "normal":       (1.0, 4500, 1.1),
    "dark_print":   (1.8, 4500, 1.1),
    "very_dark":    (2.6, 4500, 1.1),
    "phone_1600px": (1.0, 1600, 0.8),
    "dark_lowres":  (1.8, 2200, 1.4),
}


def use_style(version, gamma):
    st = T.STYLES[version]
    T.LABEL_H, T.BASE_Y = st.label_h, st.base_y

    def render(page, variants=3, title="Handwriting font template", **kw):
        im = _render(page, variants, title, version=version)
        if gamma != 1.0:
            a = (np.asarray(im, np.float32) / 255) ** gamma
            from PIL import Image
            im = Image.fromarray((a * 255).astype(np.uint8))
        return im
    T.render_page = render


def restore():
    T.render_page = _render
    T.LABEL_H, T.BASE_Y = T.STYLES[T.CURRENT].label_h, T.STYLES[T.CURRENT].base_y
    T._REF_CACHE.clear()


def shoot(img_bgr, rng, long_side, blur):
    return M.photo(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), rng, big=(int(long_side * .73), long_side), blur=blur)


def sentence_residue(photo_bgr):
    """Ink pixels left inside the writing bands of a blank sentence page."""
    warped, page, meta = T.flatten_page(photo_bgr)
    version, v = T.decode_meta(meta)
    s = page - T.grid_pages(v, version)
    region = (slice(T.SENT_Y0, T.SENT_Y0 + T.SENT_LINES * T.SENT_PITCH), slice(T.SENT_X0, T.SENT_X1))
    alpha = T.ink_alpha(warped, ref=T.reference(page, v, version), region=region)
    if version >= 2:
        alpha = T.drop_printed(alpha, T.prompt_mask(s, version))
    keep = np.zeros_like(alpha)
    for k in range(T.SENT_LINES):
        top = T.SENT_Y0 + k * T.SENT_PITCH
        keep[top + T.SENT_BAND[0]:top + T.SENT_BAND[1], T.SENT_X0 - 20:T.SENT_X1 + 20] = 1
    return int(((alpha * keep) > 0.5).sum())


def run(version, cond):
    gamma, long_side, blur = CONDITIONS[cond]
    rng = np.random.default_rng(11)
    _, gp = T.layout(V, version)
    use_style(version, gamma)
    blanks, filled, truth, sents = [], [], {}, []
    for p in range(gp):
        blanks.append(shoot(M.filled_template(p, V, PEN, seed=p, empty_frac=1.0, version=version), rng, long_side, blur))
        im, ink = M.filled_template(p, V, PEN, seed=p, return_ink=True, version=version)
        filled.append(shoot(im, rng, long_side, blur))
        truth[p] = ink
    blank_sent = shoot(cv2.cvtColor(np.asarray(T.render_page(gp, V)), cv2.COLOR_RGB2BGR), rng, long_side, blur)
    sents.append(shoot(M.filled_sentence_page(0, V, PEN, seed=50, version=version), rng, long_side, blur))
    crop_top = T.STYLES[version].label_h + (2 if version >= 2 else 0)
    restore()

    s_blank, _ = T.parse_template_pages(blanks)
    residue = sentence_residue(blank_sent)
    s_fill, rep = T.parse_template_pages(filled + sents)

    cells = {(c.page, c.vidx, c.char): c for c in T.layout(V, version)[0]}
    bad, n = 0, 0
    for sm in s_fill:
        if sm.source != "template" or sm.scribble:
            continue
        p, vi, o = sm.key[1:].split("_")
        c = cells[(int(p), int(vi), chr(int(o)))]
        a = truth[c.page][c.y0 + crop_top:c.y0 + T.CELL_H - 7, c.x0 + 9:c.x0 + T.CELL_W - 9]
        ys = np.where(a.max(axis=1) > 0.5)[0]
        if not len(ys):
            continue
        n += 1
        h_true = ys.max() - ys.min() + 1
        h_got = sm.mask.shape[0] - 6
        bad += abs(h_got - h_true) > 8
    sp = rep["sentence_pages"][0] if rep["sentence_pages"] else {}
    grid = sum(1 for x in s_fill if x.source == "template")
    practice = sum(1 for x in s_fill if x.scribble)
    return dict(blank_glyphs=len(s_blank), practice=practice, blank_sentence_px=residue, glyphs=grid, checked=n, taller=bad,
                sent_matched=sp.get("matched"), errors=rep["errors"])


if __name__ == "__main__":
    versions = [int(x) for x in os.environ.get("STYLES", "1,2").split(",")]
    for ver in versions:
        for cond in CONDITIONS:
            r = run(ver, cond)
            print(f"v{ver} {cond:13s} " + " ".join(f"{k}={v}" for k, v in r.items()), flush=True)
