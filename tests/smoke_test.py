"""End-to-end smoke test: synthetic photos -> font -> sanity checks.
Run:  python tests/make_synthetic.py <outdir> <fontsdir>  then  python tests/smoke_test.py <outdir>"""
import glob, os, sys, tempfile
import cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fontTools.ttLib import TTFont
from engine import preview
from engine.build import BuildOptions, build_font
from engine.charset import CHARS
from engine.template import parse_template_pages

synth = sys.argv[1]
imgs = [cv2.imread(p) for p in sorted(glob.glob(os.path.join(synth, "template_p*.jpg")))]
samples, rep = parse_template_pages(imgs)
assert not rep["errors"], rep
assert {s.char for s in samples if not s.scribble} == set(CHARS), "some characters were not found"
out = tempfile.mkdtemp()
r = build_font(samples, BuildOptions(variants=4), out, "t")
f = TTFont(r["files"]["ttf"])
assert set(map(ord, CHARS)) <= set(f.getBestCmap()), "cmap incomplete"
assert "calt" in {x.FeatureTag for x in f["GSUB"].table.FeatureList.FeatureRecord}
assert "kern" in {x.FeatureTag for x in f["GPOS"].table.FeatureList.FeatureRecord}
names, _, _ = preview.shape(r["files"]["ttf"], "aaaaaaaaaa")
assert len(set(names)) > 1, "calt did not rotate variants"
from PIL import ImageFont
ImageFont.truetype(r["files"]["ttf"], 40).getbbox("Hello")   # FreeType can open it
print("OK:", r["characters"], "chars,", r["glyph_count"], "glyphs,", r["sizes"])
