"""Build synthetic 'photos' of filled-in sheets, for testing without real handwriting.
Uses a handwriting-style font only as stand-in ink; nothing here ships with the product."""
import sys, os, math, random
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import template as T
from engine.charset import PROMPT_LINES

INK = (120, 40, 20)      # BGR-ish dark blue pen


def font_for(path, xh_target):
    f = ImageFont.truetype(path, 100)
    b = f.getbbox("x", anchor="ls")
    xh = -b[1]
    return ImageFont.truetype(path, max(8, int(100 * xh_target / xh)))


def wobble(layer, rng, amp=1.6, sigma=18):
    h, w = layer.shape[:2]
    nx = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    ny = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), sigma)
    nx *= amp / (nx.std() + 1e-6); ny *= amp / (ny.std() + 1e-6)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(layer, gx + nx, gy + ny, cv2.INTER_LINEAR)


def draw_char(ch, font, size_jit, rot_deg, rng):
    """Render one character on a transparent tile; baseline at tile row `by`."""
    tile_w, tile_h, bx, by = 360, 360, 80, 220
    im = Image.new("L", (tile_w, tile_h), 0)
    d = ImageDraw.Draw(im)
    d.text((bx, by), ch, font=font, fill=255, anchor="ls")
    a = np.array(im, np.float32) / 255
    M = cv2.getRotationMatrix2D((bx, by), rot_deg, size_jit)
    a = cv2.warpAffine(a, M, (tile_w, tile_h), flags=cv2.INTER_CUBIC)
    a = wobble(a, rng, 1.2, 14)
    if rng.random() < 0.5:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))
    return a, bx, by


def photo(img_rgb, rng, big=(3300, 4500), persp=0.035, rot=4.0, blur=1.1, noise=4.0):
    """Simulate a hand-held phone photo of a flat sheet."""
    h, w = img_rgb.shape[:2]
    W, H = big
    bg = np.full((H, W, 3), (rng.integers(70, 140), rng.integers(90, 150), rng.integers(110, 170)), np.uint8)
    sc = 0.86 * min(W / w, H / h)
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]) * sc
    corners += np.float32([(W - w * sc) / 2, (H - h * sc) / 2])
    ctr = corners.mean(axis=0)
    a = math.radians(rng.uniform(-rot, rot))
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    corners = (corners - ctr) @ R.T + ctr
    corners += rng.uniform(-persp, persp, corners.shape).astype(np.float32) * np.float32([w * sc, h * sc])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    Hm = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    warped = cv2.warpPerspective(img_rgb, Hm, (W, H), flags=cv2.INTER_CUBIC, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), Hm, (W, H))
    out = np.where(mask[..., None] > 0, warped, bg).astype(np.float32)
    # lighting gradient + soft shadow
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ang = rng.uniform(0, 2 * math.pi)
    grad = 0.86 + 0.14 * ((xx * math.cos(ang) + yy * math.sin(ang)) / max(W, H) + 0.5)
    sh = 1 - 0.18 * np.exp(-(((xx - rng.uniform(0.2, 0.8) * W) / (0.25 * W)) ** 2))
    out *= (grad * sh)[..., None]
    out = cv2.GaussianBlur(out, (0, 0), blur)
    out += rng.normal(0, noise, out.shape).astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def cross_out(a, how, rng):
    """Scribble over / strike through the ink on a tile, the way people fix a mistake."""
    ys, xs = np.where(a > 0.5)
    if not len(xs):
        return a
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pen = max(2, int(round(2 * a.sum() / max(1, (a > 0.5).sum()) + 2)))
    out = (a * 255).astype(np.uint8)
    if how == "strike":
        ym = int((y0 + y1) / 2 + rng.normal(0, 3))
        pts = np.array([(x0 - 8, ym + rng.integers(-3, 4)), (x1 + 8, ym + rng.integers(-3, 4))], np.int32)
    else:
        n = 9 + int(rng.integers(0, 4))
        pts = np.array([(x0 - 4 + (x1 - x0 + 8) * k / (n - 1) + rng.normal(0, 3),
                         y0 + (y1 - y0) * (0.1 + 0.8 * (k % 2)) + rng.normal(0, 3)) for k in range(n)], np.int32)
    cv2.polylines(out, [pts], False, 255, pen, cv2.LINE_AA)
    return out.astype(np.float32) / 255


def filled_template(page, variants, font_path, seed=0, empty_frac=0.0, return_ink=False, version=None):
    rng = np.random.default_rng(seed)
    base = np.array(T.render_page(page, variants).convert("RGB"), np.uint8)   # RGB
    xh_t = 54
    font = font_for(font_path, xh_t)
    cells, _ = T.layout(variants, version or T.CURRENT)
    ink = np.zeros(base.shape[:2], np.float32)
    for c in cells:
        if c.page != page or rng.random() < empty_frac:
            continue
        a, bx, by = draw_char(c.mistake or c.char, font, rng.normal(1.0, 0.045), rng.normal(0, 2.2), rng)
        if c.mistake:
            a = cross_out(a, c.how, rng)
        # place so that the baseline lands near the printed baseline (+- jitter), x jittered inside the cell
        dx = int(rng.integers(-6, 14)); dy = int(rng.normal(0, 4))
        px = c.x0 + 28 + dx - bx
        py = c.y0 + T.BASE_Y + dy - by
        h, w = a.shape
        x0, y0 = max(px, c.x0 + 8), max(py, c.y0 + T.LABEL_H)
        x1, y1 = min(px + w, c.x0 + T.CELL_W - 8), min(py + h, c.y0 + T.CELL_H - 6)
        if x1 <= x0 or y1 <= y0:
            continue
        ink[y0:y1, x0:x1] = np.maximum(ink[y0:y1, x0:x1], a[y0 - py:y1 - py, x0 - px:x1 - px])
    col = np.array([30, 35, 120], np.float32)    # RGB blue pen
    out = base.astype(np.float32) * (1 - ink[..., None]) + col * ink[..., None]
    out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    return (out, ink) if return_ink else out


def filled_sentence_page(s, variants, font_path, seed=0, tracking=1.0, word_space=42, xh_target=54, version=None):
    """A filled-in sentence page in canonical page coordinates (before the 'photo' step)."""
    rng = np.random.default_rng(seed)
    gp = T.grid_pages(variants, version or T.CURRENT)
    base = np.array(T.render_page(gp + s, variants).convert("RGB"), np.uint8)
    font = font_for(font_path, xh_target)
    ink = np.zeros(base.shape[:2], np.float32)
    for k, line in enumerate(T.sentence_lines(s, version or T.CURRENT)):
        top = T.SENT_Y0 + k * T.SENT_PITCH
        x = T.SENT_X0 + 12 + rng.integers(0, 14)
        slope = rng.uniform(-0.004, 0.004)
        for ch in line:
            if ch == " ":
                x += word_space * rng.normal(1.0, 0.08)
                continue
            a, bx, by = draw_char(ch, font, rng.normal(1.0, 0.045), rng.normal(0, 2.0), rng)
            yy = int(top + T.SENT_BASE + slope * (x - T.SENT_X0) + rng.normal(0, 3))
            px, py = int(x) - bx, yy - by
            h, w = a.shape
            y0, x0 = max(py, 0), max(px, 0)
            y1, x1 = min(py + h, ink.shape[0]), min(px + w, ink.shape[1])
            ink[y0:y1, x0:x1] = np.maximum(ink[y0:y1, x0:x1], a[y0 - py:y1 - py, x0 - px:x1 - px])
            x += font.getlength(ch) * tracking + rng.normal(0, 2)
    col = np.array([30, 35, 120], np.float32)
    out = base.astype(np.float32) * (1 - ink[..., None]) + col * ink[..., None]
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def freeform_page(lines, font_path, seed=0, ruled=True, spacing=1.22):
    rng = np.random.default_rng(seed)
    W, H = 3000, 3100
    img = np.full((H, W, 3), (236, 244, 250), np.uint8)       # warm paper (BGR)
    line_gap = 190
    top = 260
    if ruled:
        for y in range(top, H - 100, 110):
            cv2.line(img, (0, y), (W, y), (225, 205, 170), 3)
        cv2.line(img, (180, 0), (180, H), (150, 150, 235), 3)
    font = font_for(font_path, 52)
    ink = np.zeros((H, W), np.float32)
    for li, line in enumerate(lines):
        x = 260 + rng.integers(0, 20)
        base_y = top + li * line_gap + 120
        slope = rng.uniform(-0.006, 0.006)
        for ch in line:
            if ch == " ":
                x += 40
                continue
            a, bx, by = draw_char(ch, font, rng.normal(1.0, 0.04), rng.normal(0, 2.0), rng)
            adv = font.getlength(ch)
            yy = int(base_y + slope * (x - 260) + rng.normal(0, 2.5))
            px, py = int(x) - bx, yy - by
            h, w = a.shape
            if px < 0 or py < 0 or px + w > W or py + h > H:
                x += adv * spacing; continue
            ink[py:py + h, px:px + w] = np.maximum(ink[py:py + h, px:px + w], a)
            x += adv * spacing + rng.normal(0, 2)
    col = np.array([130, 40, 20], np.float32)
    out = img.astype(np.float32) * (1 - ink[..., None]) + col * ink[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    outdir = sys.argv[1]
    fonts = sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(5)
    V = 3
    _, pages = T.layout(V)
    for p in range(pages):
        im = filled_template(p, V, os.path.join(fonts, "PatrickHand-Regular.ttf"), seed=p)
        cv2.imwrite(os.path.join(outdir, f"template_p{p + 1}.jpg"), photo(im, rng))
    track = float(os.environ.get("SYN_TRACKING", "1.0")); wsp = float(os.environ.get("SYN_WORDSPACE", "42"))
    for k in range(2):
        im = filled_sentence_page(k, V, os.path.join(fonts, "PatrickHand-Regular.ttf"), seed=50 + k, tracking=track, word_space=wsp)
        cv2.imwrite(os.path.join(outdir, f"sent_p{k + 1}.jpg"), photo(im, rng))
    ff = freeform_page(PROMPT_LINES, os.path.join(fonts, "Kalam-Regular.ttf"), seed=3)
    cv2.imwrite(os.path.join(outdir, "freeform.jpg"), photo(ff, rng, big=(3000, 3900), persp=0.02, rot=3.0))
    print("done", outdir)
