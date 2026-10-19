import sys, os, time, glob, json
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine.template import parse_template_pages
from engine.freeform import parse_freeform
from engine.charset import CHARS, PROMPT_LINES
from engine.build import build_font, BuildOptions
from engine import preview

synth, out = sys.argv[1], sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "template"
os.makedirs(out, exist_ok=True)
t0 = time.time()
samples = []
if mode in ("template", "both"):
    imgs = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(synth, "template_p*.jpg")) + glob.glob(os.path.join(synth, "sent_p*.jpg")))]
    s, rep = parse_template_pages(imgs)
    print("template:", len(s), "samples", rep)
    samples += s
if mode in ("freeform", "both"):
    s, rep = parse_freeform(cv2.imread(os.path.join(synth, "freeform.jpg")), "\n".join(PROMPT_LINES), "freeform:1")
    print("freeform:", len(s), "samples", rep)
    samples += s
print(f"parse {time.time() - t0:.1f}s")
have = {s.char for s in samples}
print("missing chars:", "".join(c for c in CHARS if c not in have))
t0 = time.time()
rep = build_font(samples, BuildOptions(family="Test Hand", variants=4), out, f"test_{mode}")
print(f"build {time.time() - t0:.1f}s")
print(json.dumps({k: v for k, v in rep.items() if k not in ("per_char",)}, indent=1)[:1500])
