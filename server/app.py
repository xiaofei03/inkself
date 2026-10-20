"""HandFont web API.  Run:  uvicorn server.app:app --port 8000"""
from __future__ import annotations

import io
import os
import pickle
import shutil
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from engine import analysis, preview
from engine.build import BuildOptions, build_font
from engine.charset import CHARS, PROMPT_LINES
from engine.freeform import FreeformError, parse_freeform
from engine.samples import GlyphSample, compute_xheights, verify_samples
from engine.template import TemplateError, grid_pages, layout, parse_template_pages, render_page, render_pdf

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("HANDFONT_DATA", ROOT / "data"))
DATA.mkdir(parents=True, exist_ok=True)
TTL_SECONDS = int(os.environ.get("HANDFONT_TTL", 6 * 3600))
MAX_UPLOAD = 30 * 1024 * 1024

app = FastAPI(title="HandFont")
_locks: dict[str, threading.Lock] = {}
_cache: dict[str, dict] = {}


# ------------------------------------------------------------------ storage

def _dir(job: str) -> Path:
    if not job.isalnum() or len(job) > 40:
        raise HTTPException(404, "unknown job")
    return DATA / job


def _lock(job: str) -> threading.Lock:
    return _locks.setdefault(job, threading.Lock())


def load(job: str) -> dict:
    if job in _cache:
        return _cache[job]
    f = _dir(job) / "state.pkl"
    if not f.exists():
        raise HTTPException(404, "unknown or expired job")
    st = pickle.loads(f.read_bytes())
    if not st.get("scribble_checked") and st.get("samples"):
        _refresh(st)                    # jobs from before mistakes were set aside: re-check once
    st["scribble_checked"] = True
    _cache[job] = st
    return st


def save(job: str, st: dict):
    d = _dir(job)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "state.pkl.tmp"
    tmp.write_bytes(pickle.dumps(st))
    tmp.replace(d / "state.pkl")
    _cache[job] = st


def cleanup():
    now = time.time()
    for d in DATA.iterdir():
        try:
            if d.is_dir() and now - d.stat().st_mtime > TTL_SECONDS:
                shutil.rmtree(d, ignore_errors=True)
                _cache.pop(d.name, None)
        except OSError:
            pass


def _pil_to_bgr(im) -> np.ndarray:
    from PIL import ImageOps
    im = ImageOps.exif_transpose(im).convert("RGB")
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


def _decode(data: bytes, name: str) -> list[np.ndarray]:
    """Decode an upload into one or more BGR images (PDF scans give one per page)."""
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large (max 30 MB).")
    if data[:4] == b"%PDF":
        try:
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(data)
            n = len(pdf)
            if n > 12:
                raise HTTPException(413, "PDF has too many pages (max 12).")
            pages = []
            for i in range(n):
                page = pdf[i]
                scale = min(3500 / max(page.get_size()), 4.5)      # ~ 300+ dpi for A4
                pages.append(_pil_to_bgr(page.render(scale=scale).to_pil()))
            return pages
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(415, f"Could not read the PDF '{name}'.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        try:                                    # HEIC/HEIF (iPhone) and anything else Pillow knows
            import io
            import pillow_heif
            pillow_heif.register_heif_opener()
            from PIL import Image
            return [_pil_to_bgr(Image.open(io.BytesIO(data)))]
        except Exception:
            raise HTTPException(415, f"Could not read '{name}' as an image (JPG, PNG, WebP, HEIC or PDF).")
    return [img]


# ------------------------------------------------------------------ views

def _usable(s: GlyphSample) -> bool:
    return s.enabled and not s.suspect and not s.weak and not s.scribble


def summary(st: dict) -> dict:
    samples: list[GlyphSample] = st["samples"]
    per: dict[str, dict] = {c: {"count": 0, "enabled": 0, "thumb": None} for c in CHARS}
    best: dict[str, tuple] = {}
    for s in samples:
        if s.scribble:
            continue
        e = per.setdefault(s.char, {"count": 0, "enabled": 0, "thumb": None})
        e["count"] += 1
        if _usable(s):
            e["enabled"] += 1
            rank = (0 if s.source == "template" else 1, s.cost)      # cleanest, single-letter first
            if s.char not in best or rank < best[s.char][0]:
                best[s.char] = (rank, s.sid)
    for c, (_, sid) in best.items():
        per[c]["thumb"] = sid
    have = [c for c in CHARS if per[c]["enabled"] > 0]
    prof = st.get("profile")
    srcs = {}
    for s in samples:
        if s.source == "template":
            continue
        d = srcs.setdefault(s.source, {"source": s.source, "glyphs": 0, "suspect": 0, "weak": False})
        d["glyphs"] += 1
        d["suspect"] += int(s.suspect)
        d["weak"] = d["weak"] or s.weak
    return {
        "id": st["id"],
        "rev": st.get("rev", 0),
        "total": len(samples),
        "enabled": sum(1 for s in samples if _usable(s)),
        "suspect": sum(1 for s in samples if s.suspect and not s.scribble),
        "scribbles": [{"sid": s.sid, "char": s.char, "source": s.source, "user_set": s.user_set}
                      for s in samples if s.scribble],
        "covered": len(have),
        "wanted": len(CHARS),
        "missing": [c for c in CHARS if c not in have],
        "per_char": per,
        "sources": st["sources"],
        "text_sources": list(srcs.values()),
        "profile": analysis.describe(prof),
        "profile_ready": bool(prof and prof.get("letter_gap") is not None),
        "word_gap_ready": bool(prof and prof.get("word_gap") is not None),
        "built": st.get("report"),
        "built_at": st.get("built_at"),
        "chars": CHARS,
    }


def _refresh(st: dict):
    """After any change of the sample set: verify running-text glyphs, re-measure the writer."""
    verify_samples(st["samples"])
    st["profile"] = analysis.analyse(st.get("records", []), st["samples"])
    st["rev"] = st.get("rev", 0) + 1
    st.pop("report", None)


# ------------------------------------------------------------------ routes

@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/template.pdf")
def template_pdf(variants: int = 2, sentences: int = 1):
    variants = max(1, min(3, variants))
    sentences = max(0, min(2, sentences))
    pdf = render_pdf(variants, sentences)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="handwriting-template-x{variants}-s{sentences}.pdf"'})


@app.get("/api/template/info")
def template_info(variants: int = 2, sentences: int = 1):
    variants = max(1, min(3, variants)); sentences = max(0, min(2, sentences))
    gp = grid_pages(variants)
    pages = [{"kind": "grid", "index": i} for i in range(gp)] + [{"kind": "sentences", "index": gp + k} for k in range(sentences)]
    return {"pages": pages, "grid_pages": gp, "total": len(pages)}


@app.get("/api/template/page.png")
def template_page_png(page: int = 0, variants: int = 2, width: int = 760):
    variants = max(1, min(3, variants))
    gp = grid_pages(variants)
    if not 0 <= page < gp + 2:
        raise HTTPException(404, "no such page")
    im = render_page(page, variants).convert("L")
    width = max(240, min(1400, width))
    im = im.resize((width, int(im.height * width / im.width)))
    buf = io.BytesIO(); im.save(buf, format="PNG", optimize=True)
    return Response(buf.getvalue(), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/prompt")
def prompt():
    return {"lines": PROMPT_LINES}


@app.post("/api/jobs")
def create_job():
    cleanup()
    job = uuid.uuid4().hex[:16]
    st = {"id": job, "samples": [], "sources": [], "created": time.time()}
    save(job, st)
    return summary(st)


@app.get("/api/jobs/{job}")
def get_job(job: str):
    return summary(load(job))


@app.delete("/api/jobs/{job}")
def delete_job(job: str):
    d = _dir(job)
    shutil.rmtree(d, ignore_errors=True)
    _cache.pop(job, None)
    return {"deleted": True}


def _merge(st: dict, new: list[GlyphSample], replace_sources: set | None = None, records: list | None = None):
    keys = {s.key for s in new if s.key}
    rs = replace_sources or set()
    kept = [s for s in st["samples"] if not (s.key and s.key in keys) and not (s.cell and s.cell in keys)
            and s.source not in rs]
    st["samples"] = kept + new
    if records is not None:
        st["records"] = [r for r in st.get("records", []) if r["source"] not in rs] + records
    _refresh(st)


@app.post("/api/jobs/{job}/template")
async def upload_template(job: str, files: list[UploadFile] = File(...)):
    imgs = []
    for f in files:
        imgs.extend(_decode(await f.read(), f.filename or "image"))
    if len(imgs) > 20:
        raise HTTPException(413, "Too many pages in one upload (max 20).")
    with _lock(job):
        st = load(job)
        try:
            new, rep = parse_template_pages(imgs)
        except TemplateError as e:
            raise HTTPException(422, str(e))
        if not new:
            msg = "; ".join(rep["errors"]) or "No handwriting found in the template boxes."
            raise HTTPException(422, msg)
        sent_sources = {x.source for x in new if x.source.startswith("sent:")} | \
                       {f"sent:{p['page']}" for p in rep.get("sentence_pages", [])}
        _merge(st, new, sent_sources, rep.get("records", []))
        st["sources"].append({"kind": "template", "pages": rep["pages_found"], "glyphs": len(new),
                              "errors": rep["errors"], "sentence_pages": rep.get("sentence_pages", [])})
        save(job, st)
    out = summary(st)
    out["last"] = {"glyphs": len(new), "pages_found": rep["pages_found"], "errors": rep["errors"],
                   "sentence_pages": rep.get("sentence_pages", [])}
    return out


@app.post("/api/jobs/{job}/freeform")
async def upload_freeform(job: str, file: UploadFile = File(...), transcript: str = Form(...)):
    img = _decode(await file.read(), file.filename or "image")[0]
    with _lock(job):
        st = load(job)
        n = sum(1 for s in st["sources"] if s["kind"] == "freeform") + 1
        try:
            new, rep = parse_freeform(img, transcript, f"freeform:{n}")
        except FreeformError as e:
            raise HTTPException(422, str(e))
        _merge(st, new, None, rep.get("records", []))
        st["sources"].append({"kind": "freeform", "n": n, "glyphs": len(new), "lines": rep["lines"],
                              "skipped_joined": rep["skipped_joined"], "ignored": rep["ignored_chars"]})
        save(job, st)
    out = summary(st)
    out["last"] = {"glyphs": len(new), "lines": rep["lines"], "matched": rep["matched"],
                   "skipped_joined": rep["skipped_joined"], "ignored_chars": rep["ignored_chars"]}
    return out


@app.get("/api/jobs/{job}/glyphs/{char_code}")
def glyph_list(job: str, char_code: int):
    st = load(job)
    ch = chr(char_code)
    res = [{"sid": s.sid, "enabled": s.enabled, "clipped": s.clipped, "source": s.source,
            "suspect": s.suspect, "weak": s.weak, "cost": round(s.cost, 2), "scribble": s.scribble}
           for s in st["samples"] if s.char == ch]
    return {"char": ch, "glyphs": res}


@app.get("/api/jobs/{job}/glyph/{sid}.png")
def glyph_png(job: str, sid: str, cell: int = 0, ink: str = "dark"):
    """Glyph as a transparent PNG. cell=1: placed on a square canvas, baseline and x-height
    fixed, so that glyphs from different pages line up like letters in a copybook."""
    st = load(job)
    for s in st["samples"]:
        if s.sid != sid:
            continue
        a = s.mask
        col = (40, 30, 20) if ink == "dark" else (240, 232, 225)        # BGR
        if not cell:
            rgba = np.zeros((*a.shape, 4), np.uint8)
            rgba[..., 0], rgba[..., 1], rgba[..., 2] = col
            rgba[..., 3] = a
        else:
            N, base_y, xh_t = 160, 112, 38.0
            xh = max(s.xh_px, 8.0)
            k = xh_t / xh
            h, w = a.shape
            m = cv2.resize(a, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((N, N), np.uint8)
            x0 = (N - m.shape[1]) // 2
            y0 = int(round(base_y - s.baseline * k))
            sx0, sy0 = max(0, -x0), max(0, -y0)
            dx0, dy0 = max(0, x0), max(0, y0)
            ww = min(m.shape[1] - sx0, N - dx0); hh = min(m.shape[0] - sy0, N - dy0)
            if ww > 0 and hh > 0:
                canvas[dy0:dy0 + hh, dx0:dx0 + ww] = m[sy0:sy0 + hh, sx0:sx0 + ww]
            rgba = np.zeros((N, N, 4), np.uint8)
            rgba[..., 0], rgba[..., 1], rgba[..., 2] = col
            rgba[..., 3] = canvas
        ok, enc = cv2.imencode(".png", rgba)
        return Response(enc.tobytes(), media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
    raise HTTPException(404, "no such glyph")


@app.post("/api/jobs/{job}/toggle")
def toggle(job: str, body: dict):
    with _lock(job):
        st = load(job)
        sid, en = body.get("sid"), bool(body.get("enabled"))
        hit = False
        for s in st["samples"]:
            if s.sid == sid:
                s.enabled = en; hit = True
        if not hit:
            raise HTTPException(404, "no such glyph")
        st.pop("report", None)
        save(job, st)
    return summary(st)


@app.post("/api/jobs/{job}/scribble")
def mark_scribble(job: str, body: dict):
    """The user overrides the automatic decision: a set-aside part is really the letter
    (scribble=false), or a glyph is really a crossed-out mistake (scribble=true)."""
    with _lock(job):
        st = load(job)
        sid, val = body.get("sid"), bool(body.get("scribble"))
        hit = [s for s in st["samples"] if s.sid == sid]
        if not hit:
            raise HTTPException(404, "no such glyph")
        for s in hit:
            s.scribble = val; s.user_set = True
            if not val and s.cell:
                # the restored part replaces the attempt that was kept for that cell
                for o in st["samples"]:
                    if o is not s and (o.cell == s.cell) and not o.scribble:
                        o.scribble = True; o.user_set = True
        _refresh(st)
        save(job, st)
    return summary(st)


@app.post("/api/jobs/{job}/build")
def build(job: str, body: dict):
    with _lock(job):
        st = load(job)
        opts = BuildOptions(
            family=str(body.get("family") or "My Handwriting")[:40],
            variants=int(body.get("variants", 4)),
            weight=float(np.clip(body.get("weight", 0.0), -1, 1)),
            spacing=float(np.clip(body.get("spacing", 1.0), 0.5, 2.0)),
            baseline_snap=float(np.clip(body.get("baseline_snap", 0.6), 0, 1)),
            kerning=bool(body.get("kerning", True)),
            rotate=bool(body.get("rotate", True)),
            seed=int(body.get("seed", 1)),
            variation=None if body.get("variation") in (None, "auto") else float(np.clip(body["variation"], 0, 1.5)),
            profile=st.get("profile"), use_profile=bool(body.get("use_profile", True)),
            scribble=bool(body.get("scribble", False)),
            scribble_rate=float(np.clip(body.get("scribble_rate", 0.015), 0.002, 0.1)),
        )
        if not any(_usable(s) for s in st["samples"]):
            raise HTTPException(422, "Upload some handwriting first.")
        d = _dir(job) / "font"
        for old in d.glob("*") if d.exists() else []:
            old.unlink()
        try:
            rep = build_font(st["samples"], opts, str(d), "font")
        except ValueError as e:
            raise HTTPException(422, str(e))
        rep["files"] = {"ttf": "font.ttf", "woff2": "font.woff2"}
        st["report"] = rep
        st["built_at"] = time.time()
        save(job, st)
    return summary(st)


@app.get("/api/jobs/{job}/font.{ext}")
def font_file(job: str, ext: str, v: int = 0):
    if ext not in ("ttf", "woff2"):
        raise HTTPException(404)
    st = load(job)
    f = _dir(job) / "font" / f"font.{ext}"
    if not f.exists():
        raise HTTPException(404, "Build the font first.")
    fam = "".join(ch for ch in st["report"]["family"] if ch.isalnum()) or "MyHandwriting"
    mt = "font/ttf" if ext == "ttf" else "font/woff2"
    return FileResponse(f, media_type=mt, filename=f"{fam}.{ext}",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job}/preview.png")
def preview_png(job: str, text: str = "The quick brown fox jumps over the lazy dog.", px: int = 90,
                calt: bool = True):
    load(job)
    f = _dir(job) / "font" / "font.ttf"
    if not f.exists():
        raise HTTPException(404, "Build the font first.")
    img = preview.render(str(f), text[:600], px=max(24, min(200, px)), width=1500,
                         features={"calt": calt, "kern": True})
    ok, enc = cv2.imencode(".png", img)
    return Response(enc.tobytes(), media_type="image/png")


web_dir = ROOT / "web"
if web_dir.exists():
    app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")
