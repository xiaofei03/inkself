import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np
import make_synthetic as M
from engine import template as T
from engine.template import parse_template_pages
from engine.build import build_font, BuildOptions
from engine.charset import CHARS
from engine import preview

SP, FONTS = sys.argv[1], sys.argv[2]
os.makedirs(SP, exist_ok=True)
scenarios = {
  # name: (variants_on_sheet, thin_px, long_side, contrast, empty_frac, blur)
  "thin_pen_hires":   (2, 3, 4500, 1.0, 0.0, 1.0),
  "phone_1600px":     (2, 1, 1600, 1.0, 0.0, 0.8),
  "low_contrast":     (2, 1, 3300, 0.45, 0.0, 1.4),
  "one_variant_gaps": (1, 1, 3300, 1.0, 0.15, 1.0),
}
for name, (V, thin, long_side, contrast, empty, blur) in scenarios.items():
    rng = np.random.default_rng(7)
    _, pages = T.layout(V)
    imgs = []
    for p in range(pages):
        im = M.filled_template(p, V, os.path.join(FONTS, "PatrickHand-Regular.ttf"), seed=p, empty_frac=empty)
        if thin > 1:
            im = cv2.dilate(im, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin, thin)))
        ph = M.photo(im, rng, big=(int(long_side * .73), long_side), blur=blur)
        if contrast < 1:
            ph = np.clip(255 - (255 - ph.astype(np.float32)) * contrast, 0, 255).astype(np.uint8)
        imgs.append(ph)
    s, rep = parse_template_pages(imgs)
    have = {x.char for x in s}
    missing = "".join(c for c in CHARS if c not in have)
    out = os.path.join(SP, name)
    r = build_font(s, BuildOptions(variants=4), out, "f")
    cv2.imwrite(os.path.join(out, "prev.png"), preview.render(os.path.join(out, "f.ttf"),
        "The quick brown fox jumps over the lazy dog.\nHello, World! Ball little 0123456789", px=90, width=1500))
    print(f"{name:18s} samples={len(s):3d} pages={rep['pages_found']} missing='{missing}' real={r['real_total']} synth={r['synthetic_total']} errs={rep['errors']}")
