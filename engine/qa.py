"""Quality gate for generated fonts.

Two levels:
  * glyph checks run on every variant before the font is assembled; a variant that fails
    is replaced (see build.py), so a mis-cut sample never reaches the user's font;
  * font checks run on the finished TTF and raise if the file itself is malformed for
    office apps (names, OS/2 code pages, style bits, cmap, clipping).
"""
from __future__ import annotations

from fontTools.ttLib import TTFont

from .charset import BASELINE_SITTERS, CHARS
from .samples import max_width_xh

XH = 500
DESCENDS = set("gjpqy")          # must reach clearly below the baseline
LOW_PUNCT = set(",;")            # tail sits on / below the baseline, never floats


def glyph_problems(ch: str, ink_w: float, top: float, bot: float) -> list[str]:
    """Problems of one outlined variant (font units, baseline at y=0, x-height XH)."""
    out = []
    if ink_w > 1.25 * max_width_xh(ch) * XH:
        out.append("too_wide")
    if ch in DESCENDS and bot > -0.12 * XH:
        out.append("no_descender")
    if ch in LOW_PUNCT and bot > 0.15 * XH:
        out.append("floats_above_baseline")
    if ch in BASELINE_SITTERS and abs(bot) > 0.35 * XH:
        out.append("off_baseline")
    if top > 2.4 * XH or bot < -1.6 * XH:
        out.append("too_tall")
    return out


class FontQAError(ValueError):
    pass


def check_font(path: str, expect_chars=CHARS) -> list[str]:
    """Return a list of font-level errors (empty when the file is fine)."""
    f = TTFont(path)
    errs = []
    name = f["name"]
    for nid in (1, 2, 4, 6):
        for plat, enc, lang in ((3, 1, 0x409), (1, 0, 0)):
            r = name.getName(nid, plat, enc, lang)
            if r is None or not r.toUnicode().strip():
                errs.append(f"name id {nid} missing for platform {plat}")
    ps = name.getDebugName(6) or ""
    if len(ps) > 63 or any(c in ps for c in " []{}()<>/%") or not ps.isascii():
        errs.append(f"bad PostScript name {ps!r}")
    os2 = f["OS/2"]
    if os2.fsType != 0:
        errs.append(f"fsType {os2.fsType} restricts embedding")
    if not (os2.ulCodePageRange1 & 1):
        errs.append("OS/2 code page range lacks Latin 1 (Office apps may hide or refuse the font)")
    if not (os2.ulUnicodeRange1 & 1):
        errs.append("OS/2 unicode range lacks Basic Latin")
    if not (os2.fsSelection & 0x40) or (os2.fsSelection & 0x21):
        errs.append(f"fsSelection {os2.fsSelection:#x} is not a plain Regular")
    if f["head"].macStyle != 0:
        errs.append("head.macStyle should be 0 for Regular")
    cmap = f.getBestCmap() or {}
    missing = [c for c in expect_chars if ord(c) not in cmap]
    if missing:
        errs.append("cmap lacks " + "".join(missing))
    if not any(t.platformID == 3 and t.platEncID == 1 for t in f["cmap"].tables):
        errs.append("no Windows Unicode cmap")
    glyf = f["glyf"]
    ymax = max((glyf[g].yMax for g in f.getGlyphOrder() if glyf[g].numberOfContours), default=0)
    ymin = min((glyf[g].yMin for g in f.getGlyphOrder() if glyf[g].numberOfContours), default=0)
    if ymax > os2.usWinAscent or -ymin > os2.usWinDescent:
        errs.append("glyphs exceed usWinAscent/usWinDescent (clipped on Windows)")
    try:
        from PIL import ImageFont
        ImageFont.truetype(path, 40).getbbox("Hag")
    except Exception as e:                       # noqa: BLE001
        errs.append(f"FreeType cannot render the font: {e}")
    return errs
