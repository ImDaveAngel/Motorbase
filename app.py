"""
Motorbike Photo Database  (local app)

Reads photos straight from a folder on your PC, shows them in the browser, and
edits them with Pillow / OpenCV / DDColor.  Original files are NEVER changed:
every edit is written to the 'edits' folder next to this script.

Usage:   python app.py                      (uses the default folder below)
         python app.py "D:\\Other\\Folder"
"""
import io, os, shutil, subprocess, sys, threading, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_file, send_from_directory
from PIL import Image, ImageOps
from werkzeug.exceptions import HTTPException

from PIL import ImageFile
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True      # old scans are often slightly damaged: show what's there

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = r"C:\Users\Admin\Desktop\BW Motorbikes"
SETTINGS_FILE = HERE / "settings.json"


def load_settings():
    try:
        import json
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(d):
    try:
        import json
        SETTINGS_FILE.write_text(json.dumps(d, indent=2), encoding="utf-8")
    except Exception as e:
        print("Could not save settings:", e)


_settings = load_settings()
# precedence: folder given on the command line > BIKEBASE_DIR > the folder you last chose in the app > default
PHOTO_DIR = Path(sys.argv[1] if len(sys.argv) > 1
                 else os.environ.get("BIKEBASE_DIR") or _settings.get("folder") or DEFAULT_DIR)
EDIT_DIR = HERE / "edits"
IS_WINDOWS = (os.name == "nt")
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
COLOURISE_MAX_SIDE = 4000

app = Flask(__name__, static_folder=None)
lock = threading.RLock()


# --------------------------------------------------------------------------- #
#  Image loading helpers
# --------------------------------------------------------------------------- #
def load_pil(path, draft=None):
    """Open any common photo format as an 8-bit RGB or L PIL image."""
    im = Image.open(path)
    if draft and im.format == "JPEG":
        im.draft("RGB", draft)          # fast partial decode for big JPEGs
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):   # 16-bit scans
        a = np.array(im).astype(np.float32)
        mx = float(a.max()) or 1.0
        if mx > 255:
            a *= 255.0 / mx
        im = Image.fromarray(a.clip(0, 255).astype(np.uint8), "L")
    elif im.mode not in ("RGB", "L"):
        im = im.convert("RGB")
    return im


def load_bgr(path):
    rgb = np.array(load_pil(path).convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def write_png(path, bgr):
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Could not encode edited image")
    Path(path).write_bytes(buf.tobytes())


def detect_bw(path):
    """True if the photo has (almost) no colour. Tolerates sepia / blue toning."""
    im = load_pil(path, draft=(256, 256)).convert("RGB")
    im.thumbnail((96, 96))
    lab = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2LAB).astype(np.float32)
    a, b = lab[:, :, 1] - 128, lab[:, :, 2] - 128
    chroma = np.hypot(a, b)
    mean_chroma = float(chroma.mean())
    strong = float((chroma > 40).mean())
    if mean_chroma < 5:                      # neutral grey
        return True
    # Toned monochrome (sepia, cyanotype, selenium...): weak colour, but ALL one hue.
    m = chroma > 6
    if m.sum() < 20:
        return True
    hue_concentration = abs(np.exp(1j * np.arctan2(b[m], a[m])).mean())   # 1.0 = single hue
    return bool(hue_concentration > 0.9 and strong < 0.03 and mean_chroma < 30)


# --------------------------------------------------------------------------- #
#  The edits
# --------------------------------------------------------------------------- #
def op_flip_h(bgr):
    return cv2.flip(bgr, 1), "Flipped horizontally."


def op_flip_v(bgr):
    return cv2.flip(bgr, 0), "Flipped vertically."


def op_enhance(bgr):
    """Subtle: gentle auto-levels, then low-strength local contrast (CLAHE) on
    lightness only, so colours/toning are untouched and shadows and highlights
    are balanced without looking processed."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    lo, hi = np.percentile(L, (0.5, 99.5))
    if hi - lo > 30:
        stretched = np.clip((L - lo) * (255.0 / (hi - lo)), 0, 255)
        L = L + 0.5 * (stretched - L)                      # only half of a full stretch
    L8 = np.clip(L, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    L2 = clahe.apply(L8).astype(np.float32)
    L = L8.astype(np.float32) + 0.35 * (L2 - L8.astype(np.float32))   # 35% local contrast
    lab[:, :, 0] = np.clip(L, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), "Enhanced: contrast and light/dark balance gently improved."


UPSCALE_FACTOR = 2                    # each run doubles the width and height
UPSCALE_MAX_OUT_SIDE = 16000          # refuse to go beyond this many pixels on the long side
UPSCALE_MAX_OUT_PIXELS = 120_000_000
UPSCALE_CPU_MAX_PIXELS = 4_000_000    # on a PC without a graphics card, AI upscaling bigger photos takes far too long
UPSCALE_TILE, UPSCALE_PAD = 192, 16
UPSCALE_TILE_GPU, UPSCALE_PAD_GPU = 448, 24      # a graphics card is far quicker with big tiles
UPSCALE_WEIGHTS_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
UPSCALE_WEIGHTS = HERE / "models" / "RealESRGAN_x4plus.pth"

_upscaler = None
_upscaler_lock = threading.Lock()


def get_upscaler():
    """Load Real-ESRGAN (x4plus) through 'spandrel'. Raises Unavailable if the AI parts aren't installed."""
    global _upscaler
    with _upscaler_lock:
        if _upscaler is None:
            try:
                import torch
                from spandrel import ImageModelDescriptor, ModelLoader
            except Exception as e:
                raise Unavailable(f"AI upscaler not installed ({type(e).__name__}: {e})")
            if not UPSCALE_WEIGHTS.exists() or UPSCALE_WEIGHTS.stat().st_size < 10_000_000:
                import urllib.request
                UPSCALE_WEIGHTS.parent.mkdir(exist_ok=True)
                tmp = UPSCALE_WEIGHTS.with_suffix(".part")
                try:
                    urllib.request.urlretrieve(UPSCALE_WEIGHTS_URL, tmp)
                    tmp.replace(UPSCALE_WEIGHTS)
                except Exception as e:
                    tmp.unlink(missing_ok=True)
                    raise Unavailable(f"Couldn't download the upscaler model ({type(e).__name__}: {e})")
            model = ModelLoader().load_from_file(str(UPSCALE_WEIGHTS))
            if not isinstance(model, ImageModelDescriptor):
                raise Unavailable("The upscaler model file isn't an image model.")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda":                       # a card the installed torch can't drive (e.g. a new RTX with an old build) errors here
                try:
                    model.to(device).eval()
                    with torch.inference_mode():
                        model(torch.zeros(1, 3, 16, 16, device=device))
                except Exception as e:
                    print(f"[upscale] GPU not usable with this torch build ({e}); using the processor. Run install-gpu.bat.")
                    device = "cpu"
            model.to(device).eval()
            _upscaler = (model, torch, device)
        return _upscaler


def _tiled_apply(img, run, scale_in, scale_out, tile=UPSCALE_TILE, pad=UPSCALE_PAD):
    """Run `run` (which enlarges a float32 BGR tile by `scale_in`) over a big image in overlapping tiles,
    resizing each result to `scale_out` and stitching them together, so memory stays small."""
    h, w = img.shape[:2]
    out = np.zeros((h * scale_out, w * scale_out, img.shape[2]), np.float32)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
            ya, xa = max(y0 - pad, 0), max(x0 - pad, 0)
            yb, xb = min(y1 + pad, h), min(x1 + pad, w)
            big = run(img[ya:yb, xa:xb])
            small = cv2.resize(big, ((xb - xa) * scale_out, (yb - ya) * scale_out), interpolation=cv2.INTER_AREA) \
                if scale_in != scale_out else big
            out[y0 * scale_out:y1 * scale_out, x0 * scale_out:x1 * scale_out] = \
                small[(y0 - ya) * scale_out:(y1 - ya) * scale_out, (x0 - xa) * scale_out:(x1 - xa) * scale_out]
    return out


def _lightness_chroma_merge(orig_bgr, big_bgr_f32, lanczos_bgr):
    """Take the AI result's LIGHTNESS (the detail) but keep the photo's own colour / toning exactly,
    so the upscaler can never introduce a colour cast."""
    ai = cv2.cvtColor(np.clip(big_bgr_f32, 0, 255).astype(np.uint8), cv2.COLOR_BGR2LAB)
    base = cv2.cvtColor(lanczos_bgr, cv2.COLOR_BGR2LAB)
    base[:, :, 0] = ai[:, :, 0]
    return cv2.cvtColor(base, cv2.COLOR_LAB2BGR)


def _classic_upscale(bgr):
    """No-AI fallback: Lanczos-4 enlargement plus a gentle, halo-limited crispening of the lightness."""
    h, w = bgr.shape[:2]
    up = cv2.resize(bgr, (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR), interpolation=cv2.INTER_LANCZOS4)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    sharp = L + 0.6 * (L - cv2.GaussianBlur(L, (0, 0), 1.2))
    k = np.ones((5, 5), np.uint8)
    sharp = np.clip(sharp, cv2.erode(L, k) - 3, cv2.dilate(L, k) + 3)     # no white halos
    lab[:, :, 0] = np.clip(sharp + 0.5, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def op_upscale(bgr):
    """Double the photo's size (2x). Uses Real-ESRGAN when installed, otherwise a high-quality classic resize."""
    h, w = bgr.shape[:2]
    oh, ow = h * UPSCALE_FACTOR, w * UPSCALE_FACTOR
    if max(oh, ow) > UPSCALE_MAX_OUT_SIDE or oh * ow > UPSCALE_MAX_OUT_PIXELS:
        raise RuntimeError(f"This photo is already very large ({w} x {h}); doubling it again would be "
                           f"{ow} x {oh}, which is more than this app will make. Use Undo if you've upscaled it already.")
    why = ""
    try:
        model, torch, device = get_upscaler()
        if device == "cpu" and h * w > UPSCALE_CPU_MAX_PIXELS:
            why = (f"This photo is large ({w} x {h}) and this PC has no graphics card to speed up the AI upscaler, "
                   f"so the standard method was used.")
        else:
            import time
            t_start = time.time()
            use_half = [device == "cuda"]                  # half precision is ~2x faster on an NVIDIA card; falls back if it misbehaves

            def run(tile_bgr):
                rgb = np.ascontiguousarray(tile_bgr[:, :, ::-1]).astype(np.float32) / 255.0
                t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
                try:
                    with torch.inference_mode():
                        if use_half[0]:
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                o = model(t)
                            if not bool(torch.isfinite(o).all()):
                                use_half[0] = False        # half precision broke this picture: redo in full precision from here on
                                o = model(t)
                        else:
                            o = model(t)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and min(tile_bgr.shape[:2]) > 96:
                        torch.cuda.empty_cache()           # card too small for this tile: do it in four smaller pieces
                        return _tiled_apply(tile_bgr, run, model.scale, model.scale,
                                            tile=max(64, max(tile_bgr.shape[:2]) // 2), pad=8)
                    raise
                o = o.float().squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255.0
                return np.ascontiguousarray(o[:, :, ::-1])
            tile, pad = (UPSCALE_TILE_GPU, UPSCALE_PAD_GPU) if device == "cuda" else (UPSCALE_TILE, UPSCALE_PAD)
            big = _tiled_apply(bgr, run, model.scale, UPSCALE_FACTOR, tile=tile, pad=pad)
            lanczos = cv2.resize(bgr, (ow, oh), interpolation=cv2.INTER_LANCZOS4)
            out = _lightness_chroma_merge(bgr, big, lanczos)
            where = ("on your graphics card" if device == "cuda" else
                     "on the processor (slow - double-click install-gpu.bat to use your NVIDIA graphics card)")
            secs = time.time() - t_start
            print(f"[upscale] {w}x{h} -> {ow}x{oh} on {device} in {secs:.1f}s")
            return out, f"Upscaled 2x with AI (Real-ESRGAN) {where}: {w} x {h} -> {ow} x {oh}, took {secs:.0f} s."
    except Unavailable as e:
        why = ("The AI upscaler (Real-ESRGAN) isn't installed on this PC yet, so the standard method was used. "
               "Close the app and double-click install-upscale.bat to add it."
               if "not installed" in str(e) else str(e))
    return _classic_upscale(bgr), f"Upscaled 2x: {w} x {h} -> {ow} x {oh} (standard high-quality method). {why}".strip()


# --------------------------------------------------------------------------- #
#  Gentle dust & scratch removal - gets a little more thorough on every run,
#  and "jiggles" its settings randomly each time, so repeat runs find NEW marks
#  instead of re-treating the same ones.
# --------------------------------------------------------------------------- #
# pass -> (how far a mark must stand out from the local noise (z), min contrast in grey levels,
#          max speck size in kernel-widths, min scratch length (fraction of the short side if a float, else px),
#          max neighbouring marks allowed nearby)
DUST_LEVELS = {1: (8.0, 30, 1.8, 0.15, 1), 2: (6.5, 26, 2.0, 60, 1), 3: (5.5, 22, 2.2, 45, 2),
               4: (4.8, 19, 2.4, 36, 2), 5: (4.2, 17, 2.4, 30, 2)}
DUST_MAX_LEVEL = max(DUST_LEVELS)
DUST_KEEP_PROB = 0.85           # each candidate mark is only treated with this probability: part of the "jiggle"
DUST_MAX_COVERAGE = 0.004       # never repair more than 0.4% of the picture in one pass


def _neighbour_counts(pts, r):
    """For each point, how many OTHER points lie within radius r (grid-hashed)."""
    from collections import defaultdict
    cell = max(1, int(r))
    grid = defaultdict(list)
    for i, (x, y) in enumerate(pts):
        grid[(int(x) // cell, int(y) // cell)].append(i)
    counts = np.zeros(len(pts), dtype=int)
    r2 = r * r
    for i, (x, y) in enumerate(pts):
        cx, cy = int(x) // cell, int(y) // cell
        c = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in grid.get((cx + dx, cy + dy), ()):
                    if j != i and (pts[j][0] - x) ** 2 + (pts[j][1] - y) ** 2 <= r2:
                        c += 1
        counts[i] = c
    return counts


def _stands_out(g, labels, i, x0, y0, bw, bh, k, need, line=False):
    """True if the mark is a real outlier compared with the ring of picture around it - dust on a road or sky is,
    a bright or dark patch inside brickwork, foliage or clothing is not (similar tones sit right next to it).
    For a line (scratch) the picture must also look the same on BOTH sides of it: a real scratch cuts across
    one surface, whereas a kerb, a rail or a roof edge has different tones on its two sides."""
    H, W = g.shape
    m = 2 * k
    X0, Y0, X1, Y1 = max(x0 - m, 0), max(y0 - m, 0), min(x0 + bw + m, W), min(y0 + bh + m, H)
    cm = (labels[Y0:Y1, X0:X1] == i).astype(np.uint8)
    inner = cv2.dilate(cm, np.ones((3, 3), np.uint8))
    outer = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    rmask = (outer > 0) & (inner == 0)
    ring = g[Y0:Y1, X0:X1][rmask]
    if ring.size < 8:
        return True
    comp = g[Y0:Y1, X0:X1][cm > 0]
    if line:
        cy, cx = np.nonzero(cm)
        ry, rx = np.nonzero(rmask)
        pts = np.column_stack([cx, cy]).astype(np.float32)
        mu = pts.mean(0)
        _, vecs = np.linalg.eigh(np.cov((pts - mu).T) if len(pts) > 2 else np.eye(2))
        normal = vecs[:, 0]                                   # the direction ACROSS the line
        side = (np.column_stack([rx, ry]) - mu) @ normal
        a, b = ring[side < 0], ring[side >= 0]
        if a.size < 4 or b.size < 4:
            return False
        contrast = abs(float(comp.mean()) - float(np.median(ring)))
        if abs(float(np.median(a)) - float(np.median(b))) > 0.5 * max(contrast, 1.0):
            return False
    if comp.mean() > np.median(ring):
        return float(comp.max() - np.percentile(ring, 95)) >= need
    return float(np.percentile(ring, 5) - comp.min()) >= need


def _find_defects(gray, level, rng, zmul=1.0):
    """Return (mask, specks, scratches) - or (None, 0, 0) if the picture is too busy to judge safely."""
    h, w = gray.shape
    Zt, Tmin, smax, minlen, maxnear = DUST_LEVELS[min(level, DUST_MAX_LEVEL)]
    # --- the jiggle: every run starts from slightly different settings ---
    Zt *= zmul * rng.uniform(0.88, 1.12)
    Tmin *= rng.uniform(0.88, 1.12)
    smax *= rng.uniform(0.92, 1.1)
    if isinstance(minlen, float):
        minlen *= min(h, w)
    k0 = max(5, int(round(min(h, w) / 300)) | 1)
    k = max(5, k0 + 2 * rng.choice([-1, 0, 0, 1]))
    k2 = 2 * k + rng.choice([-1, -1, 1])           # second, larger kernel (never much smaller: that lets fine lettering through)

    g = gray.astype(np.float32)
    diff = np.zeros_like(g)
    for kk in (k, k2):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kk, kk))
        diff = np.maximum(diff, np.maximum(g - cv2.morphologyEx(g, cv2.MORPH_OPEN, ker),
                                           cv2.morphologyEx(g, cv2.MORPH_CLOSE, ker) - g))
    # busy areas (grain, brickwork, foliage) have lots of local "diff" already: marks must stand out from THAT
    act = cv2.blur(np.minimum(diff, 12.0), (41, 41))
    z = diff / (act + 2.0)

    sig, n, labels, stats, cents = [], 0, None, None, None
    for _ in range(5):
        seed = ((z > Zt) & (diff > Tmin)).astype(np.uint8)
        grown = ((cv2.dilate(seed, np.ones((5, 5), np.uint8)) > 0) & (diff > 0.4 * Tmin)).astype(np.uint8)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(seed | grown, connectivity=8)
        sig = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 3]
        if len(sig) <= 6000:
            break
        Zt *= 1.25
    else:
        return None, 0, 0
    if not sig:
        return np.zeros((h, w), np.uint8), 0, 0

    near = dict(zip(sig, _neighbour_counts(cents[sig], 8 * k)))
    keep = np.zeros(n, bool)
    specks = scratches = 0
    for i in sig:
        x0, y0, bw, bh, area = stats[i]
        if x0 <= 2 or y0 <= 2 or x0 + bw >= w - 2 or y0 + bh >= h - 2:
            continue                                                     # film edges / borders: leave alone
        big = max(bw, bh)
        if big <= smax * k and near[i] <= maxnear:                       # a small, isolated, solid blob = dust speck
            sub = (labels[y0:y0 + bh, x0:x0 + bw] == i)
            cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(np.vstack(cnts))) if cnts else 0
            if area / max(hull, 1.0) >= 0.6 and rng.random() < DUST_KEEP_PROB \
                    and _stands_out(g, labels, i, x0, y0, bw, bh, k, max(6.0, 0.4 * Tmin)):
                keep[i] = True
                specks += 1
        elif big >= minlen:                                              # long, thin and straight = scratch
            sub = (labels[y0:y0 + bh, x0:x0 + bw] == i)
            ys, xs = np.nonzero(sub)
            (_, _), (rw, rh), _ = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))
            ls, ss = max(rw, rh), max(min(rw, rh), 1.0)
            if ls / ss >= 10 and ss <= 0.9 * k and near[i] <= maxnear + 2 and rng.random() < DUST_KEEP_PROB \
                    and _stands_out(g, labels, i, x0, y0, bw, bh, k, max(6.0, 0.4 * Tmin), line=True):
                keep[i] = True
                scratches += 1
    return keep[labels].astype(np.uint8) * 255, specks, scratches


def op_dust(bgr, level=1):
    """GENTLE dust & scratch removal, a little more thorough on each repeat (level = which pass this is),
    and randomly 'jiggled' each time. Deliberately cautious: it would rather leave a mark than touch
    lettering, badges, spokes or other real detail. Returns the SAME array object if nothing was changed."""
    import random
    rng = random.Random(int.from_bytes(os.urandom(8), "little"))
    level = max(1, int(level))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mask, specks, scratches = None, 0, 0
    for zmul in (1.0, 1.3, 1.7):                         # too much flagged = a busy picture: get stricter
        mask, specks, scratches = _find_defects(gray, level, rng, zmul)
        if mask is not None and (mask > 0).sum() <= DUST_MAX_COVERAGE * h * w:
            break
        mask = None
    if mask is None:
        return bgr, f"Pass {level}: left unchanged - this photo has too much fine detail to clean safely."
    if not mask.any():
        return bgr, (f"Pass {level}: no more dust or scratches found - it's as clean as it can safely get."
                     if level > 1 else "No obvious dust or scratches found - left unchanged.")
    d = rng.choice([3, 3, 3, 5])                         # inpainting is jiggled too: reach, radius and method
    mask = cv2.dilate(mask, np.ones((d, d), np.uint8), iterations=1)
    method = cv2.INPAINT_NS if rng.random() < 0.3 else cv2.INPAINT_TELEA
    out = cv2.inpaint(bgr, mask, rng.choice([2, 3, 3, 4]), method)
    return out, f"Pass {level}: gently repaired {specks} specks and {scratches} scratches."


SPOT_MAX_RADIUS = 40


def op_spot(bgr, cx, cy, r):
    """Spot remover: fill a small circle at (cx, cy) from the pixels around it, so it blends in.
    Works like 'nearest neighbour' healing: each pixel inside the circle is filled from the closest pixels
    on its edge (fast-marching inpainting), then the surrounding film grain is put back so the patch isn't
    smooth. Returns (new image, (x0, y0, the original pixels that were replaced)) - the last part is for Undo."""
    H, W = bgr.shape[:2]
    r = float(min(max(r, 2.0), SPOT_MAX_RADIUS))
    m = int(r * 3) + 8
    x0, y0 = max(int(cx) - m, 0), max(int(cy) - m, 0)
    x1, y1 = min(int(cx) + m + 1, W), min(int(cy) + m + 1, H)
    roi = bgr[y0:y1, x0:x1]
    before = roi.copy()
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.circle(mask, (int(round(cx)) - x0, int(round(cy)) - y0), int(np.ceil(r)), 255, -1)
    filled = cv2.inpaint(roi, mask, 3, cv2.INPAINT_TELEA).astype(np.float32)
    # put the film grain back: measure it on a ring just outside the circle
    ring = (cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 9, 2 * int(r) + 9))) > 0) \
        & (cv2.dilate(mask, np.ones((5, 5), np.uint8)) == 0)
    if ring.sum() >= 12:
        hp = roi.astype(np.float32) - cv2.GaussianBlur(roi.astype(np.float32), (0, 0), 1.5)
        sd = np.array([hp[:, :, c][ring].std() for c in range(3)], np.float32)
        rng = np.random.default_rng()
        n1 = cv2.GaussianBlur(rng.normal(0, 1, roi.shape[:2]).astype(np.float32), (0, 0), 0.6)
        noise = n1[:, :, None] * sd * 1.3                    # the SAME grain in every channel: no coloured speckle
        feather = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.0)[:, :, None]
        filled = filled + noise * feather
    # soft edge so the patch melts into its surroundings
    a = np.clip(cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 0.8) * 1.4, 0, 1)[:, :, None]
    blended = np.clip(roi.astype(np.float32) * (1 - a) + filled * a + 0.5, 0, 255).astype(np.uint8)
    out = bgr.copy()
    out[y0:y1, x0:x1] = blended
    return out, (x0, y0, before)


class Unavailable(Exception):
    pass


_pipe = None
_pipe_lock = threading.Lock()


def get_colouriser():
    global _pipe
    with _pipe_lock:
        if _pipe is None:
            try:
                from modelscope.pipelines import pipeline
                from modelscope.utils.constant import Tasks
            except Exception as e:
                raise Unavailable(
                    "The AI colouriser isn't installed yet. Close this app, double-click "
                    f"install-colourise.bat once, then start again. ({type(e).__name__}: {e})")
            _pipe = pipeline(Tasks.image_colorization, model="damo/cv_ddcolor_image-colorization")
        return _pipe


def op_colourise_ddcolor(bgr):
    """Local colouriser: DDColor (ICCV 2023). Used when Gemini is switched off or no key is configured."""
    pipe = get_colouriser()                      # raises Unavailable with a friendly message if not installed
    from modelscope.outputs import OutputKeys
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = min(1.0, COLOURISE_MAX_SIDE / max(h, w))
    if s < 1.0:
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    out = pipe(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))[OutputKeys.OUTPUT_IMG]
    return np.ascontiguousarray(out), "Colourised with DDColor (local fallback)."


# ---------------------------------------------------------------------------
#  Gemini colourisation workflow
# ---------------------------------------------------------------------------
GEMINI_PROMPT = """You are restoring an archive photograph. First study the photo and work out for yourself its subject, the key materials and objects in it, and its environment, then apply what you find to every section below.

[1. SCENE CONTEXT] High-fidelity, historically authentic colorisation of a 1950s/1960s vintage black-and-white photograph depicting old motorbikes (racing machines, sidecar outfits, road bikes) and their riders, as seen in the photo.
[2. FILM STOCK & COLOR GRADE] Rendered with the color science and dynamic range of 35mm Kodachrome 64 film. Rich, natural saturation, warm highlight tones, neutral shadow tones, and subtle analog film warmth.
[3. SPECIFIC MATERIAL PALETTE]
* Skin/People: Natural skin tones with subsurface warmth, realistic lip/cheek flush, and clear eyes.
* Materials/Objects: polished vintage chrome, painted metal fairings, tanks and mudguards, rich leather, wool and cotton clothing, rubber tyres - choose historically plausible colours for what is actually visible.
* Environment: grass, foliage, sky, asphalt, stone and brickwork under soft natural daylight, as visible in the photo.
[4. RESTORATION CONSTRAINTS] Zero color bleeding. Preserve original film grain, contrast gradients, and tack-sharp focus. No digital oversaturation, no artificial HDR look, and no chromatic aberration.

Return the SAME photograph: identical framing, composition and crop, with nothing added, removed or moved. Keep all lettering, race numbers and signs exactly as they are. Only the colour changes."""

GEMINI_ENDPOINT = os.environ.get("GEMINI_ENDPOINT", "https://generativelanguage.googleapis.com/v1beta/interactions")
GEMINI_SEND_MAX_SIDE = 2048


def _read_setting(env_name, file_name, default=None):
    v = os.environ.get(env_name)
    if v:
        return v.strip()
    f = HERE / file_name
    if f.is_file():
        t = f.read_text(encoding="utf-8").strip()
        if t:
            return t
    return default


def gemini_key():
    return _read_setting("GEMINI_API_KEY", "gemini_key.txt")


def ai_on():
    """The 'Use Gemini AI' tick box in the page header. Off = nothing is ever sent to Gemini and the AI tools are refused."""
    return bool(_settings.get("ai", True))


def ai_key():
    return gemini_key() if ai_on() else ""


AI_OFF_MSG = "AI is switched off. Tick \"Use Gemini AI\" at the top of the page to use this."


def gemini_model():
    return _read_setting("GEMINI_MODEL", "gemini_model.txt", "gemini-nano-banana-2.1")


def gemini_prompt():
    """Edit gemini_prompt.txt (next to app.py) to change the wording without touching code."""
    f = HERE / "gemini_prompt.txt"
    if f.is_file() and f.read_text(encoding="utf-8").strip():
        return f.read_text(encoding="utf-8").strip()
    return GEMINI_PROMPT


def _find_image_b64(node):
    """Search a Gemini JSON response for the first base64 image payload."""
    import base64
    if isinstance(node, dict):
        mime = str(node.get("mime_type") or node.get("mimeType") or "")
        data = node.get("data")
        if isinstance(data, str) and len(data) > 200 and (mime.startswith("image/") or node.get("type") == "image"):
            return base64.b64decode(data)
        for v in node.values():
            r = _find_image_b64(v)
            if r:
                return r
    elif isinstance(node, list):
        for v in node:
            r = _find_image_b64(v)
            if r:
                return r
    return None


def call_gemini(jpeg_bytes, prompt=None):
    import base64, json, urllib.request, urllib.error
    key = gemini_key()
    body = {
        "model": gemini_model(),
        "input": [
            {"type": "text", "text": prompt or gemini_prompt()},
            {"type": "image", "mime_type": "image/png" if jpeg_bytes[:4] == b"\x89PNG" else "image/jpeg",
             "data": base64.b64encode(jpeg_bytes).decode()},
        ],
        "response_format": {"type": "image", "mime_type": "image/jpeg", "image_size": "2K"},
    }
    req = urllib.request.Request(GEMINI_ENDPOINT, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            resp = json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:400]
        if e.code in (400, 403) and "API key" in detail:
            raise RuntimeError("Gemini rejected the API key. Check gemini_key.txt.")
        if e.code == 404:
            raise RuntimeError(f"Gemini doesn't know the model '{gemini_model()}'. Put a current image model name "
                               "in gemini_model.txt (see ai.google.dev/gemini-api/docs/image-generation).")
        if e.code == 429:
            try:
                why = json.loads(detail).get("error", {}).get("message", "")
            except Exception:
                why = detail
            raise RuntimeError("Gemini says you've hit a usage limit. Wait a minute and try again. If it keeps "
                               "happening, your Google key may be on a free plan that doesn't include image "
                               "models - turn on billing for it in Google AI Studio. Google said: " + why[:260])
        raise RuntimeError(f"Gemini returned HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Couldn't reach Gemini (no internet?): {e.reason}")
    img = _find_image_b64(resp)
    if not img:
        txt = json.dumps(resp)[:300]
        raise RuntimeError("Gemini didn't return a picture (it may have declined the request). Reply began: " + txt)
    arr = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise RuntimeError("Gemini's reply wasn't a readable image.")
    return arr


def _align_to(ref_gray, moving_bgr, mask=None):
    """Resize Gemini's picture to the original's size and nudge it into register
    (small shifts/scale are common). Returns BGR at the original's size, or raises.
    With `mask` (True where the picture is NOT supposed to have changed) only those pixels are used to
    register and to judge the match, so a big deliberate edit elsewhere can't make it look like a bad match."""
    h, w = ref_gray.shape
    mh, mw = moving_bgr.shape[:2]
    if abs((mw / mh) / (w / h) - 1) > 0.04:
        raise RuntimeError("Gemini changed the picture's framing, so its colours can't be matched to your photo safely. "
                           "Try again (results vary), or use a different model in gemini_model.txt.")
    mov = cv2.resize(moving_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    sc = 512.0 / max(h, w)
    small = lambda a: cv2.resize(a, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    ref_s = small(ref_gray).astype(np.float32)
    mov_s = small(cv2.cvtColor(mov, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), 1.5)
    ref_b, mov_b = blur(ref_s), blur(mov_s)
    warp = np.eye(2, 3, dtype=np.float32)
    msk = None
    if mask is not None:
        msk = cv2.resize(mask.astype(np.uint8), (ref_s.shape[1], ref_s.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if msk.mean() < 0.04:
            return mov                          # almost the whole picture was meant to change: nothing to judge against
    try:
        _, warp = cv2.findTransformECC(ref_b, mov_b, warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
                                       None if msk is None else msk.astype(np.uint8), 5)
        warp[:, 2] /= sc                       # translation back to full-size pixels
        mov = cv2.warpAffine(mov, warp, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
        mov_s = small(cv2.cvtColor(mov, cv2.COLOR_BGR2GRAY)).astype(np.float32)
    except cv2.error:
        pass                                    # keep the plain resize
    if msk is not None:
        ref_s, mov_s = ref_s[msk], mov_s[msk]
    a, b = ref_s - ref_s.mean(), mov_s - mov_s.mean()
    corr = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
    if corr < 0.75:
        raise RuntimeError("Gemini's version doesn't line up with your photo (it redrew too much), so I haven't used it. "
                           "Please try again - results vary from run to run.")
    return mov


def _guided_filter(guide, src, r, eps):
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REPLICATE)
    mg, ms = box(guide), box(src)
    cov = box(guide * src) - mg * ms
    var = box(guide * guide) - mg * mg
    a = cov / (var + eps)
    b = ms - a * mg
    return box(a) * guide + box(b)


def transfer_colour(original_bgr, gemini_bgr):
    """Keep the ORIGINAL's lightness (every grain, edge, number untouched) and take only the
    colour (CIELAB a/b) from Gemini's picture. Colour is edge-aware smoothed so it cannot bleed
    across edges."""
    h, w = original_bgr.shape[:2]
    ref_gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY)
    mov = _align_to(ref_gray, gemini_bgr)
    olab = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2LAB)
    glab = cv2.cvtColor(mov, cv2.COLOR_BGR2LAB)
    L = olab[:, :, 0]
    ab = glab[:, :, 1:3].astype(np.float32)
    # Edge-aware smoothing of the colour, GUIDED BY THE ORIGINAL PHOTO (guided filter, He et al.):
    # colour is only allowed to vary where the original has an edge, so it cannot bleed across one.
    guide = L.astype(np.float32) / 255.0
    r = max(4, int(round(max(h, w) / 160)))
    ab = np.dstack([_guided_filter(guide, ab[:, :, i], r, 4e-3) for i in range(2)])
    out = np.dstack([L, np.clip(ab[:, :, 0], 0, 255), np.clip(ab[:, :, 1], 0, 255)]).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def op_colourise(bgr):
    """Gemini when 'Use Gemini AI' is ticked and a key is set; otherwise the local DDColor colouriser."""
    if not ai_key():
        try:
            out, _ = op_colourise_ddcolor(bgr)
        except Unavailable:
            raise Unavailable("The local colouriser isn't installed on this PC yet. Close this app, double-click "
                              "install-colourise.bat once, then start again. (Or tick \"Use Gemini AI\" to use Gemini.)")
        why = "Gemini AI is switched off" if not ai_on() else "no Gemini key is set"
        return out, f"Colourised on this PC with DDColor ({why}, so nothing was sent to Gemini)."
    h, w = bgr.shape[:2]
    send = bgr
    s = GEMINI_SEND_MAX_SIDE / max(h, w)
    if s < 1.0:
        send = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", send, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("Couldn't prepare the photo for Gemini.")
    g = call_gemini(buf.tobytes())
    return transfer_colour(bgr, g), "Colourised with Gemini (Kodachrome workflow); your photo's original detail and grain kept."


GEMINI_FILL_PROMPT = """This is an archive photograph that has been rotated slightly. The areas filled with solid magenta (#FF00FF) are blank gaps created by the rotation.

Fill ONLY the magenta areas, by naturally continuing the scene into them (road, ground, sky, walls, foliage, whatever is next to each gap), so the join is invisible. Match the photograph's film grain, tone, contrast, sharpness and perspective.

Do NOT change, move, crop, recolour, sharpen or resize anything that is not magenta. Return the SAME photograph with identical framing and dimensions. Add no people, lettering, vehicles or other new objects."""


def gemini_fill_prompt():
    """Edit gemini_fill_prompt.txt (next to app.py) to change the wording for filling rotation gaps."""
    f = HERE / "gemini_fill_prompt.txt"
    if f.is_file() and f.read_text(encoding="utf-8").strip():
        return f.read_text(encoding="utf-8").strip()
    return GEMINI_FILL_PROMPT


def _ai_fill_gaps(warped, valid, mirror):
    """Ask Gemini to fill the blank gaps; keep every original pixel, use its picture only inside the gaps,
    matched to the photo's tone and grain. Raises RuntimeError if Gemini's answer can't be trusted."""
    h, w = warped.shape[:2]
    send = warped.copy()
    send[~valid] = (255, 0, 255)                                  # magenta = "fill me"
    s = GEMINI_SEND_MAX_SIDE / max(h, w)
    if s < 1.0:
        send = cv2.resize(send, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", send)
    if not ok:
        raise RuntimeError("Couldn't prepare the photo for Gemini.")
    g = call_gemini(buf.tobytes(), prompt=gemini_fill_prompt())
    g = _align_to(cv2.cvtColor(mirror, cv2.COLOR_BGR2GRAY), g).astype(np.float32)

    gap = (~valid).astype(np.uint8)
    band = (cv2.dilate(gap, np.ones((25, 25), np.uint8)) > 0) & valid & (cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    wf = warped.astype(np.float32)
    if band.sum() > 200:                                          # match Gemini's tone to the real picture beside the gap
        for c in range(3):
            mo, so = wf[:, :, c][band].mean(), wf[:, :, c][band].std() + 1e-3
            mg, sg = g[:, :, c][band].mean(), g[:, :, c][band].std() + 1e-3
            g[:, :, c] = (g[:, :, c] - mg) * float(np.clip(so / sg, 0.6, 1.6)) + mo
        # film grain: Gemini's picture is cleaner than a scan, so add the photo's own grain level
        hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 1.5)
        so_hp = np.array([hp(wf[:, :, c])[band].std() for c in range(3)], np.float32)
        sg_hp = np.array([hp(g[:, :, c])[band].std() for c in range(3)], np.float32)
        extra = np.sqrt(np.maximum(so_hp ** 2 - sg_hp ** 2, 0))
        n1 = cv2.GaussianBlur(np.random.default_rng().normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.6)
        g = g + n1[:, :, None] * extra
    if (np.abs(wf[:, :, 0] - wf[:, :, 1]).mean() < 1.0) and (np.abs(wf[:, :, 1] - wf[:, :, 2]).mean() < 1.0):
        g[:] = g.mean(axis=2, keepdims=True)                      # a black & white photo stays black & white
    alpha = np.clip(cv2.GaussianBlur(cv2.dilate(gap, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.5) * 1.3, 0, 1)
    alpha = np.maximum(alpha, gap.astype(np.float32))
    return np.clip(wf * (1 - alpha[:, :, None]) + g * alpha[:, :, None] + 0.5, 0, 255).astype(np.uint8)


def op_rotate(bgr, cx, cy, angle):
    """Rotate about the point (cx, cy) by `angle` degrees CLOCKWISE, keeping the canvas size.
    The blank gaps this opens up are filled in by Gemini (AI) when a key is set, else by mirroring the edges."""
    h, w = bgr.shape[:2]
    if abs(angle) < 0.005:
        return bgr, "Angle is 0 - nothing to rotate."
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), -float(angle), 1.0)      # OpenCV counts anticlockwise
    warped = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    inside = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = inside >= 250
    gap_px = int((~valid).sum())
    what = f"Rotated {abs(angle):g} degrees {'clockwise' if angle > 0 else 'anticlockwise'}"
    if gap_px == 0:
        return warped, what + " (no gaps to fill)."
    mirror = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT_101)
    plain = np.where(valid[:, :, None], warped, mirror)                           # the no-AI result, also the fallback
    why = ""
    if ai_key() and gap_px >= 30:
        try:
            return _ai_fill_gaps(warped, valid, plain), what + f"; the {100 * gap_px / (h * w):.1f}% of blank gaps filled in by Gemini."
        except RuntimeError as e:
            why = f" (AI fill wasn't used: {e})"
    elif not ai_on():
        why = " (AI is switched off, so nothing was sent to Gemini.)"
    elif not gemini_key():
        why = " Add a Gemini key (gemini_key.txt) so the gaps are filled by AI instead."
    return plain, what + "; blank gaps filled by mirroring the edges." + why


CUSTOM_PROMPT_WRAP = """You are editing an archive photograph for its owner. Make ONLY the change they ask for below.

THE OWNER'S REQUEST:
{request}

Everything the request does not mention must stay exactly as it is: the same framing, composition and crop, the same people, vehicles, lettering and race numbers, and the same film grain, tonality and sharpness. Return the edited photograph as a single image."""


def op_custom(bgr, request_text):
    """'Tell me what you want...': the owner's own instruction, carried out by Gemini. Returns the new picture."""
    if not gemini_key():
        raise Unavailable("This needs a Gemini API key. Put your key in a file called gemini_key.txt next to app.py "
                          "(see README.txt), then try again.")
    h, w = bgr.shape[:2]
    send = bgr
    s = GEMINI_SEND_MAX_SIDE / max(h, w)
    if s < 1.0:
        send = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", send)
    if not ok:
        raise RuntimeError("Couldn't prepare the photo for Gemini.")
    out = call_gemini(buf.tobytes(), prompt=CUSTOM_PROMPT_WRAP.format(request=request_text.strip()))
    oh, ow = out.shape[:2]
    note = ""
    if abs((ow / oh) / (w / h) - 1) > 0.03:
        note = " (The AI changed the shape of the picture a little, so it won't line up exactly with your original.)"
    return np.ascontiguousarray(out), f"Done - the AI's version is {ow} x {oh}.{note}"


AREA_PROMPT_WRAP = """You are editing a piece of an archive photograph for its owner. A thin MAGENTA RECTANGLE OUTLINE marks the area to change. Make ONLY the change they ask for below, and only INSIDE the magenta rectangle.

THE OWNER'S REQUEST:
{request}

Everything outside the rectangle must stay exactly as it is. Inside it, change only what the request asks for, keeping the same lighting, perspective, film grain, tonality and sharpness as the rest of the photograph. Do NOT draw the magenta outline in your answer. Return the same piece of photograph with identical framing, composition and proportions, as a single image."""

_AREA_RATIOS = (1.0, 4 / 3, 3 / 4, 3 / 2, 2 / 3, 16 / 9, 9 / 16, 5 / 4, 4 / 5)


def _area_context_box(W, H, x0, y0, x1, y1):
    """The selection plus surrounding context, widened to a shape Gemini returns faithfully
    (it only draws a few fixed proportions). Returns (cx0, cy0, cx1, cy1) inside the picture."""
    sw, sh = x1 - x0, y1 - y0
    pad = int(0.5 * max(sw, sh)) + 48
    cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    mid = min(256, W, H)
    if cx1 - cx0 < mid:
        c = (cx0 + cx1) / 2; cx0 = int(max(0, min(W - mid, c - mid / 2))); cx1 = cx0 + mid
    if cy1 - cy0 < mid:
        c = (cy0 + cy1) / 2; cy0 = int(max(0, min(H - mid, c - mid / 2))); cy1 = cy0 + mid
    cw, ch = cx1 - cx0, cy1 - cy0
    best = None
    for r in _AREA_RATIOS:
        nw, nh = max(cw, int(round(ch * r))), max(ch, int(round(cw / r)))
        if nw <= W and nh <= H and (best is None or nw * nh < best[0] * best[1]):
            best = (nw, nh)
    if best:
        nw, nh = best
        ccx, ccy = (cx0 + cx1) / 2, (cy0 + cy1) / 2
        cx0 = int(round(max(0, min(W - nw, ccx - nw / 2)))); cy0 = int(round(max(0, min(H - nh, ccy - nh / 2))))
        cx1, cy1 = cx0 + nw, cy0 + nh
    return cx0, cy0, cx1, cy1


def op_custom_area(bgr, request_text, box):
    """'Tell me what you want...' limited to a marked rectangle. box = (x0, y0, x1, y1) as fractions of the picture.
    Gemini is shown the area plus some surroundings; only the marked rectangle (softly feathered at its edge)
    is taken from its answer. Every pixel outside the rectangle is the original's, untouched."""
    if not gemini_key():
        raise Unavailable("This needs a Gemini API key. Put your key in a file called gemini_key.txt next to app.py "
                          "(see README.txt), then try again.")
    H, W = bgr.shape[:2]
    fx0, fy0, fx1, fy1 = box
    x0, x1 = int(round(max(0.0, min(fx0, fx1)) * W)), int(round(min(1.0, max(fx0, fx1)) * W))
    y0, y1 = int(round(max(0.0, min(fy0, fy1)) * H)), int(round(min(1.0, max(fy0, fy1)) * H))
    sw, sh = x1 - x0, y1 - y0
    if sw < 24 or sh < 24:
        raise RuntimeError("That area is too small. Draw a slightly bigger box around the part you want changed.")
    cx0, cy0, cx1, cy1 = _area_context_box(W, H, x0, y0, x1, y1)
    crop = bgr[cy0:cy1, cx0:cx1]
    ch, cw = crop.shape[:2]
    # what Gemini is sent: the context crop (<= 2048) with a magenta outline round the selection
    s = min(1.0, GEMINI_SEND_MAX_SIDE / max(cw, ch))
    send = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1.0 else crop.copy()
    th = max(2, int(round(max(send.shape[:2]) / 400)))
    p0 = (int(round((x0 - cx0) * s)), int(round((y0 - cy0) * s)))
    p1 = (int(round((x1 - cx0) * s)) - 1, int(round((y1 - cy0) * s)) - 1)
    cv2.rectangle(send, p0, p1, (255, 0, 255), th)
    ok, buf = cv2.imencode(".png", send)
    if not ok:
        raise RuntimeError("Couldn't prepare the photo for Gemini.")
    g = call_gemini(buf.tobytes(), prompt=AREA_PROMPT_WRAP.format(request=request_text.strip()))
    sel = np.zeros((ch, cw), np.uint8)
    sel[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = 1
    g = _align_to(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), g, mask=(sel == 0)).astype(np.float32)   # same size as the crop, in register
    ring = (cv2.dilate(sel, np.ones((61, 61), np.uint8)) > 0) & (sel == 0)            # untouched picture just outside the box
    if ring.sum() < 400:
        ring = sel == 0
    cf = crop.astype(np.float32)
    if ring.sum() > 400:                                                              # match Gemini's tone and grain to the real picture
        for c in range(3):
            mo, so = cf[:, :, c][ring].mean(), cf[:, :, c][ring].std() + 1e-3
            mg, sg = g[:, :, c][ring].mean(), g[:, :, c][ring].std() + 1e-3
            g[:, :, c] = (g[:, :, c] - mg) * float(np.clip(so / sg, 0.6, 1.6)) + mo
        hp = lambda a: a - cv2.GaussianBlur(a, (0, 0), 1.5)
        so_hp = np.array([hp(cf[:, :, c])[ring].std() for c in range(3)], np.float32)
        sg_hp = np.array([hp(g[:, :, c])[ring].std() for c in range(3)], np.float32)
        extra = np.sqrt(np.maximum(so_hp ** 2 - sg_hp ** 2, 0))
        n1 = cv2.GaussianBlur(np.random.default_rng().normal(0, 1, (ch, cw)).astype(np.float32), (0, 0), 0.6)
        g = g + n1[:, :, None] * extra
    if (np.abs(cf[:, :, 0] - cf[:, :, 1]).mean() < 1.0) and (np.abs(cf[:, :, 1] - cf[:, :, 2]).mean() < 1.0):
        g[:] = g.mean(axis=2, keepdims=True)                                          # a black & white photo stays black & white

    inset = max(2, int(round(th / s)) + 1)                                            # keeps Gemini's outline (if any) out
    feather = float(np.clip(min(sw, sh) * 0.03, 1.5, 8.0))
    m = np.zeros((ch, cw), np.float32)
    ix0, iy0, ix1, iy1 = x0 - cx0 + inset, y0 - cy0 + inset, x1 - cx0 - inset, y1 - cy0 - inset
    if ix1 <= ix0 or iy1 <= iy0:
        raise RuntimeError("That area is too small. Draw a slightly bigger box around the part you want changed.")
    m[iy0:iy1, ix0:ix1] = 1.0
    m = cv2.GaussianBlur(m, (0, 0), feather)
    m = np.minimum(m, sel.astype(np.float32))                                         # never leaks outside the box
    comp = cf * (1 - m[:, :, None]) + g * m[:, :, None]
    out = bgr.copy()
    out[cy0:cy1, cx0:cx1] = np.clip(comp + 0.5, 0, 255).astype(np.uint8)
    return out, (f"Changed just the marked area ({sw} x {sh} px); everything outside it is exactly your original pixels.")


ACTIONS = {"fh": op_flip_h, "fv": op_flip_v, "enhance": op_enhance, "upscale": op_upscale,
           "dust": op_dust, "colourise": op_colourise}


# --------------------------------------------------------------------------- #
#  Identify...  (vehicle, race number, rider / driver, passenger, event)
#  Uses a FREE OpenRouter vision model when openrouter_key.txt is present (works even with
#  "Use Gemini AI" unticked), otherwise Gemini when it's ticked. Results go into
#  "Motorbase info.json" in the photo folder and into the _Edited copy's file details.
# --------------------------------------------------------------------------- #
ID_FIELDS = [("vehicle_type", "Vehicle type"), ("make", "Make"), ("model", "Model"), ("engine", "Engine size"),
             ("year_built", "Approx. year built"), ("race_number", "Race number"), ("rider", "Rider / driver"),
             ("passenger", "Passenger"), ("event", "Event"), ("event_year", "Year of event"), ("location", "Location")]
ID_KEYS = [k for k, _ in ID_FIELDS]
INFO_FILE_NAME = "Motorbase info.json"
REPLACED_KEY = "_set_aside (photos later replaced by a different one with the same name)"
ID_SEND_MAX_SIDE = 1600

IDENTIFY_PROMPT = """Study this photograph and identify the vehicle (motorcycle, sidecar outfit or car). Give the make, model, engine size and approximate year of manufacture.

If it is prepared for racing or competition, read the race number. Using the number together with the vehicle, livery, location, signage and any other clues, identify the rider or driver, any passenger, the event and its year.

For every item, give a confidence of high, medium or low and a one-line reason. If you cannot tell, answer "unknown". Never guess a person's name without real evidence.

Extra clues you may use (they may be wrong or meaningless): {hints}
{known}
Reply with ONLY a JSON object, no other text, in exactly this shape:
{{"summary": "one short sentence describing the photo",
 "vehicle_type": {{"value": "...", "confidence": "high|medium|low", "reason": "..."}},
 "make": {{...}}, "model": {{...}}, "engine": {{...}}, "year_built": {{...}}, "race_number": {{...}},
 "rider": {{...}}, "passenger": {{...}}, "event": {{...}}, "event_year": {{...}}, "location": {{...}}}}
Use "unknown" as the value (confidence "low") for anything you cannot tell, and "none" for race_number or passenger when there clearly isn't one."""

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"


def openrouter_key():
    return _read_setting("OPENROUTER_API_KEY", "openrouter_key.txt")


def openrouter_models():
    """Edit openrouter_models.txt (one model id per line, tried in order) to choose free vision models.
    The default 'openrouter/free' picks a free model that can read images by itself."""
    f = HERE / "openrouter_models.txt"
    if f.exists():
        ms = [l.strip() for l in f.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        if ms:
            return ms[:3]
    return ["openrouter/free"]


def gemini_identify_model():
    return _read_setting("GEMINI_IDENTIFY_MODEL", "gemini_identify_model.txt", "gemini-flash-latest")


def _http_json(url, body, headers, who, timeout=180):
    import json, urllib.request, urllib.error
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        if e.code in (401, 403):
            raise RuntimeError(f"{who} rejected the API key. Check the key file next to app.py.")
        if e.code == 429:
            raise RuntimeError(f"{who} says the free limit has been reached for now. Wait a minute (or until tomorrow) and try again.")
        if e.code == 402:
            raise RuntimeError(f"{who} says the account balance is below zero. Top it up a little on openrouter.ai.")
        raise RuntimeError(f"{who} returned HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Couldn't reach {who} (no internet?): {e.reason}")


def _ask_openrouter(jpeg, prompt):
    import base64
    body = {"models": openrouter_models(), "temperature": 0.2,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}]}]}
    j = _http_json(OPENROUTER_ENDPOINT, body, {"Authorization": "Bearer " + openrouter_key(),
                                               "X-Title": "Motorbase"}, "OpenRouter")
    if j.get("error"):
        raise RuntimeError("OpenRouter: " + str(j["error"].get("message", j["error"]))[:300])
    try:
        return j["choices"][0]["message"]["content"] or "", j.get("model", "OpenRouter")
    except Exception:
        raise RuntimeError("OpenRouter's reply was empty. Try again (a different free model may answer).")


def _ask_gemini_text(jpeg, prompt):
    import base64
    model = gemini_identify_model()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt},
                                    {"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode()}}]}],
            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}}
    j = _http_json(url, body, {"x-goog-api-key": gemini_key()}, "Gemini")
    try:
        return "".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"]), "Gemini " + model
    except Exception:
        raise RuntimeError("Gemini didn't return an answer (it may have declined). Try again.")


def _parse_id_reply(txt):
    import json, re
    t = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        raise RuntimeError("The AI's answer wasn't in the expected form. Try again. It began: " + txt[:150])
    try:
        d = json.loads(t[a:b + 1])
    except Exception:
        raise RuntimeError("The AI's answer couldn't be read. Try again. It began: " + txt[:150])
    out = {"summary": str(d.get("summary", "")).strip()[:300], "fields": {}}
    for k in ID_KEYS:
        v = d.get(k)
        if not isinstance(v, dict):
            v = {"value": v if v not in (None, "") else "unknown", "confidence": "low", "reason": ""}
        val = str(v.get("value", "unknown")).strip()[:200] or "unknown"
        conf = str(v.get("confidence", "low")).strip().lower()
        out["fields"][k] = {"value": val, "confidence": conf if conf in ("high", "medium", "low") else "low",
                            "reason": str(v.get("reason", "")).strip()[:300]}
    return out


def _photo_hints(p):
    hints = [f'file name "{p.path.name}"']
    try:
        rel = p.path.parent.relative_to(PHOTO_DIR)
        hints.append(f'folder "{PHOTO_DIR.name}' + (f'/{rel.as_posix()}' if str(rel) != "." else "") + '"')
    except Exception:
        pass
    try:
        ex = Image.open(p.path).getexif()
        dt = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        if dt:
            hints.append(f"date stored in the file {dt} (often the scan date, not the photo's)")
    except Exception:
        pass
    return "; ".join(hints)


def _known_facts(rec):
    """Items the owner has corrected or confirmed: given to the AI as facts, so it can rethink the rest."""
    if not rec:
        return ""
    lines = [f"- {label}: {(rec.get('fields') or {}).get(k, {}).get('value')}"
             for k, label in ID_FIELDS if ((rec.get("fields") or {}).get(k) or {}).get("checked")]
    if not lines:
        return ""
    return ("\nThe owner, who knows these photographs, has confirmed or corrected the following. Treat them as "
            "TRUE (use \"high\" confidence for them) and use them to rethink everything else, for example the "
            "rider, event and year that go with this vehicle and number:\n" + "\n".join(lines) + "\n")


def identify_photo(p, known=None):
    """Returns (result dict, which AI answered). Raises Unavailable / RuntimeError with friendly messages."""
    bgr = load_bgr(p.current)
    h, w = bgr.shape[:2]
    s = ID_SEND_MAX_SIDE / max(h, w)
    if s < 1.0:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError("Couldn't prepare the photo to send.")
    prompt = IDENTIFY_PROMPT.format(hints=_photo_hints(p), known=_known_facts(known))
    if openrouter_key():
        txt, who = _ask_openrouter(buf.tobytes(), prompt)
    elif ai_key():
        txt, who = _ask_gemini_text(buf.tobytes(), prompt)
    elif not ai_on() and gemini_key():
        raise Unavailable("Identify uses Gemini on this PC, and Gemini AI is switched off. Tick \"Use Gemini AI\" "
                          "at the top of the page, or put a free OpenRouter key in openrouter_key.txt next to app.py.")
    else:
        raise Unavailable("Identify needs an AI key. Get a free one at openrouter.ai/keys and put it in a file "
                          "called openrouter_key.txt next to app.py, then try again.")
    return _parse_id_reply(txt), who


# ---- where the information is kept --------------------------------------- #
_info_lock = threading.Lock()


def _info_file():
    return PHOTO_DIR / INFO_FILE_NAME


def _info_key(p):
    try:
        return p.path.relative_to(PHOTO_DIR).as_posix()
    except Exception:
        return p.path.name


def load_all_info():
    import json
    try:
        return json.loads(_info_file().read_text(encoding="utf-8"))
    except Exception:
        return {}


_fp_cache = {}


def file_fingerprint(path):
    """A quick fingerprint of a file (its size plus its first and last 64 KB), so a different photo
    that later arrives with the same file name is never mistaken for this one."""
    import hashlib
    st = Path(path).stat()
    key = (str(path), st.st_mtime_ns, st.st_size)
    if key in _fp_cache:
        return _fp_cache[key]
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(65536))
        if st.st_size > 131072:
            f.seek(-65536, 2)
            h.update(f.read(65536))
    fp = _fp_cache[key] = f"{st.st_size}-{h.hexdigest()[:20]}"
    return fp


def photo_fingerprint(p):
    return file_fingerprint(p.path)


_ids_cache = {"stamp": None, "fps": {}}


def _identified_fps():
    """name -> fingerprint for every photo with Identify... details (re-read only when the info file changes)."""
    try:
        st = _info_file().stat()
        stamp = (str(_info_file()), st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    if _ids_cache["stamp"] != stamp:
        _ids_cache["fps"] = {k: v.get("fp") for k, v in load_all_info().items()
                             if k != REPLACED_KEY and isinstance(v, dict)}
        _ids_cache["stamp"] = stamp
    return _ids_cache["fps"]


def _matches(p, fp):
    if not fp:                       # saved before fingerprints were added: trust it
        return True
    try:
        return fp == photo_fingerprint(p)
    except OSError:
        return False


def is_identified(p):
    fps = _identified_fps()
    k = _info_key(p)
    return k in fps and _matches(p, fps[k])


def get_info(p):
    rec = load_all_info().get(_info_key(p))
    return rec if isinstance(rec, dict) and _matches(p, rec.get("fp")) else None


def put_info(p, rec):
    import json, time
    with _info_lock:
        d = load_all_info()
        k = _info_key(p)
        old = d.get(k)
        if isinstance(old, dict) and not _matches(p, old.get("fp")):
            # a different photo used to have this name: keep its details, set aside, rather than lose them
            d.setdefault(REPLACED_KEY, []).append({**old, "name": k, "set_aside": time.strftime("%Y-%m-%d %H:%M")})
        if rec is None:
            d.pop(k, None)
        else:
            rec["fp"] = photo_fingerprint(p)
            d[k] = rec
        f = _info_file()
        tmp = f.with_name(f.name + ".saving")
        tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)


def _known(rec, k):
    v = (rec.get("fields", {}).get(k) or {}).get("value", "")
    return v if v and v.lower() not in ("unknown", "none", "n/a", "-") else ""


def info_exif_tags(rec):
    """The tags Windows shows in Properties > Details: Title, Subject, Tags and Comments."""
    if not rec:
        return {}
    kv = lambda k: _known(rec, k)
    title = " ".join(x for x in (kv("make"), kv("model")) if x)
    if kv("year_built"):
        title += f" ({kv('year_built')})" if title else kv("year_built")
    subject = " ".join(x for x in (kv("event"), kv("event_year")) if x)
    people = [x for x in (kv("rider"), kv("passenger")) if x]
    if kv("race_number"):
        people.append("No. " + kv("race_number"))
    keywords = [x for x in (kv("make"), kv("model"), kv("rider"), kv("passenger"), kv("event"), kv("event_year"),
                            kv("location"), ("No. " + kv("race_number")) if kv("race_number") else "") if x]
    lines = []
    for k, label in ID_FIELDS:
        f = rec.get("fields", {}).get(k) or {}
        if not f.get("value") or (not f.get("checked") and not _known(rec, k)):
            continue                                       # leave out the "unknown"s
        conf = "checked by hand" if f.get("checked") else f"{f.get('confidence', 'low')} confidence"
        lines.append(f"{label}: {f['value']} ({conf})" + (f" - {f['reason']}" if f.get("reason") and not f.get("checked") else ""))
    comment = (rec.get("summary", "") + "\n" if rec.get("summary") else "") + "\n".join(lines) + \
              f"\nIdentified by Motorbase ({rec.get('source', 'AI')})."
    desc = " - ".join(x for x in (title, ", ".join(people), subject) if x) or rec.get("summary", "")
    xp = lambda s: s.encode("utf-16le") + b"\x00\x00"
    tags = {0x9C9C: xp(comment[:20000])}
    if title:
        tags[0x9C9B] = xp(title)
    if subject:
        tags[0x9C9F] = xp(subject)
    if keywords:
        tags[0x9C9E] = xp(";".join(dict.fromkeys(keywords)))
    if desc:
        tags[270] = desc.encode("ascii", "replace").decode("ascii")
    return tags


def _jpeg_replace_exif(data, exif_bytes):
    """Swap the Exif block of a JPEG without touching (re-compressing) its picture."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG")
    i, segs = 2, []
    while i + 4 <= len(data) and data[i] == 0xFF:
        m = data[i + 1]
        if m == 0xDA or m == 0xD9:                       # start of the picture data: stop
            break
        ln = int.from_bytes(data[i + 2:i + 4], "big")
        segs.append((m, data[i:i + 2 + ln]))
        i += 2 + ln
    rest = data[i:]
    keep = [s for m, s in segs if not (m == 0xE1 and s[4:10] == b"Exif\x00\x00")]
    app1 = b"\xff\xe1" + (len(exif_bytes) + 2).to_bytes(2, "big") + exif_bytes
    pos = 1 if keep and keep[0][:2] == b"\xff\xe0" else 0  # after the JFIF header, if there is one
    keep.insert(pos, app1)
    return b"\xff\xd8" + b"".join(keep) + rest


def write_info_into_file(path, rec):
    """Put the identification into an image file's details. JPEGs: the picture itself is not re-saved.
    Returns True if written, False if this file type can't carry it (the info file still has it)."""
    ext = path.suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png"):
        return False
    with Image.open(path) as im:
        ex = im.getexif()
        for t in (0x9C9B, 0x9C9C, 0x9C9E, 0x9C9F, 270):
            ex.pop(t, None)
        for t, v in info_exif_tags(rec).items():
            ex[t] = v
        eb = ex.tobytes()
        if len(eb) > 65000:
            raise ValueError("too much information for one file")
        tmp = path.with_name(path.stem + ".saving" + path.suffix)
        if ext == ".png":
            im.load()
            kw = {k: im.info[k] for k in ("icc_profile", "dpi") if im.info.get(k)}
            im.save(tmp, "PNG", compress_level=6, exif=eb, **kw)
    if ext in (".jpg", ".jpeg"):
        tmp.write_bytes(_jpeg_replace_exif(path.read_bytes(), eb))
    try:
        with Image.open(tmp) as chk:                       # make sure the file still opens before replacing it
            chk.load()
        shutil.copystat(path, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return True


def store_info(p, rec):
    """Save to the info file, and into the _Edited copy (made as an exact copy of the original if there
    isn't one yet). The ORIGINAL is never changed. Returns a short message for the status line."""
    put_info(p, rec)
    dest = p.edited_path
    if p.saved is None or not p.saved.exists():
        if dest.exists() and str(dest) not in _created_files():
            return f"Saved in \"{INFO_FILE_NAME}\" (there's already a file called {dest.name} that isn't this photo's edited copy, so it was left alone)."
        if p.path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            return f"Saved in \"{INFO_FILE_NAME}\" ({p.path.suffix} files can't hold these details)."
        shutil.copy2(p.path, dest)                        # pixel-for-pixel copy of the original
        p.saved = dest
        _remember_created(dest, orig=p.path)
        p.ver += 1
    try:
        if write_info_into_file(p.saved, rec):
            return f"Saved into {p.saved.name} (Properties > Details) and \"{INFO_FILE_NAME}\"."
        return f"Saved in \"{INFO_FILE_NAME}\" ({p.saved.suffix} files can't hold these details)."
    except Exception as e:
        app.logger.exception("Could not write details into the file")
        return f"Saved in \"{INFO_FILE_NAME}\", but couldn't write it into {p.saved.name} ({type(e).__name__}: {e})."


# --------------------------------------------------------------------------- #
#  Photo catalogue
# --------------------------------------------------------------------------- #
class Photo:
    def __init__(self, pid, path):
        self.id, self.path = pid, path
        self.name = path.name
        self.is_bw = False
        self.edits = []        # stack of lossless working copies (PNG) - the undo history for this session
        self.saved = None      # the <name>_Edited.<ext> file beside the original, if one exists
        self.base_backup = None  # copy of an earlier session's _Edited file, so Undo can restore it exactly
        self.ver = 0
        self.dust_runs = 0     # how many times in a row 'remove dust' has been run (each run is a bit more thorough)
        self.kinds = []        # which action made each entry of self.edits
        self.spot_undo = {}    # edit file -> list of (x, y, original pixels) so spot removals can be undone one at a time

    def bw_status(self, path):
        """B&W or colour: the owner's own choice (menu: 'Treat as ...') if they made one, else the automatic guess."""
        forced = _settings.get("bw", {}).get(str(self.path))
        return bool(forced) if forced is not None else detect_bw(path)

    @property
    def current(self):
        """What is shown and what edits start from: latest session edit, else the saved edited copy, else the original."""
        if self.edits:
            return self.edits[-1]
        if self.base_backup is not None:
            return self.base_backup
        if self.saved is not None and self.saved.exists():
            return self.saved
        return self.path

    @property
    def edited_path(self):
        return self.path.with_name(self.path.stem + "_Edited" + self.path.suffix)

    def info(self):
        return {"id": self.id, "name": self.name, "isBW": self.is_bw,
                "edited": bool(self.edits) or self.saved is not None,
                "canUndo": bool(self.edits),
                "savedName": self.saved.name if self.saved else None, "ver": self.ver,
                "identified": is_identified(self)}


photos = []
GEN = str(int(__import__('time').time()))   # changes whenever the folder is (re)read; busts browser caches
class ByteLRU:
    """Thread-safe least-recently-used cache with a memory budget. put() returns the bytes it
    was given, and never evicts the item just added - so a lookup can't lose what it just built."""
    def __init__(self, max_bytes):
        from collections import OrderedDict
        self.d, self.max, self.size, self.lk = OrderedDict(), max_bytes, 0, threading.Lock()

    def get(self, key):
        with self.lk:
            v = self.d.get(key)
            if v is not None:
                self.d.move_to_end(key)
            return v

    def put(self, key, val):
        with self.lk:
            if key in self.d:
                self.size -= len(self.d.pop(key))
            self.d[key] = val
            self.size += len(val)
            while self.size > self.max and len(self.d) > 1:
                _, old = self.d.popitem(last=False)
                self.size -= len(old)
        return val

    def clear(self):
        with self.lk:
            self.d.clear()
            self.size = 0


THUMBS = ByteLRU(200 * 1024 * 1024)     # small previews for the grid
IMAGES = ByteLRU(400 * 1024 * 1024)     # large viewer pictures (display size and full resolution)


def _natkey(f):
    return [int(t) if t.isdigit() else t.lower()
            for t in __import__("re").split(r"(\d+)", str(f.relative_to(PHOTO_DIR)))]


def _cleanup_temp(p):
    for e in p.edits:
        e.unlink(missing_ok=True)
    if p.base_backup is not None:
        p.base_backup.unlink(missing_ok=True)


def _tidy_edit_dir(max_age_hours=1):
    """The 'edits' folder only holds working copies for Undo during one session. Anything left over
    from earlier sessions (or a crash) is no longer used by anything, so clear it out."""
    import time
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    for f in EDIT_DIR.iterdir():
        try:
            if f.is_file() and f.stat().st_mtime < cutoff:
                f.unlink()
                removed += 1
        except OSError:
            pass
    if removed:
        print(f"Tidied {removed} old working file(s) from the edits folder.")


def scan():
    global GEN
    with lock:
        GEN = str(int(__import__('time').time() * 1000))
        for p in photos:
            _cleanup_temp(p)
        photos.clear()
        THUMBS.clear()
        IMAGES.clear()
        EDIT_DIR.mkdir(exist_ok=True)
        _tidy_edit_dir()
        if not PHOTO_DIR.is_dir():
            return
        files = sorted((f for f in PHOTO_DIR.rglob("*") if f.suffix.lower() in EXTS and f.is_file()), key=_natkey)
        present = {str(f).lower(): f for f in files}
        created = _created_files()
        saved_for = {}                       # original path -> its _Edited copy (made by this app)
        hidden = set()
        for f in files:
            if f.stem.lower().endswith("_edited") and str(f) in created:
                orig = present.get(str(f.with_name(f.stem[:-7] + f.suffix)).lower())
                if orig is not None and orig != f:
                    was = _settings.get("created_fp", {}).get(str(f))
                    try:
                        same = (not was) or was == file_fingerprint(orig)
                    except OSError:
                        same = True
                    if not same:
                        # the original was replaced by a different photo with the same name: this edited copy
                        # belongs to the old one, so show it on its own and never overwrite it without asking
                        _remember_created(f, False)
                        continue
                    saved_for[orig] = f
                    hidden.add(f)            # shown through its original's card, not as a separate photo
        for f in files:
            if f in hidden:
                continue
            p = Photo(len(photos), f)
            p.saved = saved_for.get(f)
            photos.append(p)

        def work(p):
            try:
                p.is_bw = p.bw_status(p.current)
            except Exception as e:
                print("Could not read", p.path, "-", e)
        with ThreadPoolExecutor(4) as ex:
            list(ex.map(work, photos))


def get_photo(pid):
    if pid < 0 or pid >= len(photos):
        abort(404)
    return photos[pid]


def jpeg_bytes(im, q):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=q)
    return buf.getvalue()


# --------------------------------------------------------------------------- #
#  Web routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    # Never let the browser keep an old copy of the page, so a new feature shows up on the next restart/refresh.
    resp = send_from_directory(HERE, "index.html", max_age=0)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@app.get("/api/photos")
def api_photos():
    if request.args.get("refresh") == "1":
        scan()
    return jsonify({"folder": str(PHOTO_DIR), "folderExists": PHOTO_DIR.is_dir(), "gen": GEN,
                    "recent": [r for r in _settings.get("recent", []) if r != str(PHOTO_DIR)][:6],
                    "photos": [p.info() for p in photos]})


def _clean_path(raw):
    raw = (raw or "").strip().strip('"').strip("'").strip()
    return Path(os.path.expandvars(os.path.expanduser(raw)))


@app.post("/api/folder")
def set_folder():
    global PHOTO_DIR
    body = request.get_json(silent=True) or {}
    raw = body.get("path", "")
    if not raw.strip():
        return jsonify({"ok": False, "message": "Please enter a folder path."}), 400
    p = _clean_path(raw)
    if not p.is_dir():
        return jsonify({"ok": False, "message": f"I can't find a folder at: {p}"}), 400
    if body.get("check"):                       # validate only - don't switch yet
        return jsonify({"ok": True, "message": "Folder found."})
    with lock:
        old = str(PHOTO_DIR)
        PHOTO_DIR = p
        scan()
        rec = [str(p), old] + [r for r in _settings.get("recent", [])]
        rec = list(dict.fromkeys(rec))          # de-duplicate, keep order
        _settings["folder"], _settings["recent"] = str(p), rec[:8]
        save_settings(_settings)
    msg = f"Opened {p} - {len(photos)} photo{'s' if len(photos) != 1 else ''} found."
    if not photos:
        msg = f"Opened {p}, but it contains no photos (jpg, png, tif, bmp, webp, gif)."
    return jsonify({"ok": True, "message": msg, "count": len(photos)})


@app.post("/api/folder/browse")
def browse_folder():
    """Opens a normal Windows 'choose folder' window on THIS computer (the app runs locally).
    Uses the Windows folder picker via PowerShell, owned by an always-on-top window so it can't hide
    behind the browser. Falls back to tkinter if PowerShell isn't available."""
    import subprocess
    start = str(PHOTO_DIR if PHOTO_DIR.is_dir() else Path.home())
    path, err = None, None
    if IS_WINDOWS:
        ps = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
              "Add-Type -AssemblyName System.Windows.Forms;"
              "$o=New-Object System.Windows.Forms.Form -Property @{TopMost=$true;ShowInTaskbar=$false};"
              "$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
              "$d.Description='Choose your photo folder';$d.ShowNewFolderButton=$false;"
              "$d.SelectedPath=$env:MB_START;"
              "if($d.ShowDialog($o) -eq [System.Windows.Forms.DialogResult]::OK){[Console]::Out.Write($d.SelectedPath)};"
              "$o.Dispose()")
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-Command", ps],
                                 capture_output=True, timeout=600, env={**os.environ, "MB_START": start},
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if out.returncode == 0:
                path = out.stdout.decode("utf-8", "replace").strip()
            else:
                err = out.stderr.decode("utf-8", "replace").strip()[-300:]
        except Exception as e:
            err = str(e)
        if err:
            print("Folder picker (PowerShell) failed:", err)
    if path is None:
        code = ("import sys,tkinter as tk\nfrom tkinter import filedialog\n"
                "r=tk.Tk(); r.attributes('-topmost',True); r.geometry('1x1+200+200'); r.update(); r.lift(); r.focus_force()\n"
                "print(filedialog.askdirectory(initialdir=sys.argv[1], title='Choose your photo folder', parent=r) or '')")
        try:
            out = subprocess.run([sys.executable, "-c", code, start], capture_output=True, text=True, timeout=600)
        except Exception as e:
            return jsonify({"ok": False, "message": f"Couldn't open the folder window ({e}). Type or paste the path instead."}), 500
        if out.returncode != 0:
            print("Folder picker (tkinter) failed:", out.stderr.strip()[-300:])
            return jsonify({"ok": False, "message": "Couldn't open the folder window on this computer. "
                                                    "Type or paste the folder path instead."}), 500
        path = out.stdout.strip().splitlines()[-1].strip() if out.stdout.strip() else ""
    return jsonify({"ok": True, "path": str(Path(path)) if path else ""})


@app.post("/api/photos/<int:pid>/print")
def print_photo(pid):
    """Print the photo as it is now, through the standard Windows print dialog (printer choice, Preferences,
    copies...). The dialog opens on THIS computer. Anywhere else, the page falls back to the browser's print."""
    import subprocess
    p = get_photo(pid)
    d = request.get_json(silent=True) or {}
    mono = bool(d.get("mono"))
    orient = d.get("orient") if d.get("orient") in ("auto", "portrait", "landscape") else "auto"
    ps = shutil.which("powershell")
    script = HERE / "print_image.ps1"
    if not IS_WINDOWS or not ps or not script.exists():
        return jsonify({"ok": True, "fallback": True})
    with lock:
        tmp = EDIT_DIR / f"{uuid.uuid4().hex}_print.png"
        pic = load_bgr(p.current)                            # exactly what's on screen, lossless
        write_png(tmp, cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY) if mono else pic)   # black & white = true greyscale, whatever the printer driver does
    try:
        proc = subprocess.Popen([ps, "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-File", str(script),
                                 str(tmp), p.saved.name if (p.saved and p.saved.exists()) else p.name,
                                 "-Orientation", orient] + (["-Mono"] if mono else []),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except Exception:
        tmp.unlink(missing_ok=True)
        return jsonify({"ok": True, "fallback": True})

    def cleanup():                                           # delete the temporary picture once the dialog is done
        try:
            proc.wait()
        finally:
            tmp.unlink(missing_ok=True)
    try:
        out, err = proc.communicate(timeout=4)               # still open after 4 s = the dialog is up (normal)
    except subprocess.TimeoutExpired:
        threading.Thread(target=cleanup, daemon=True).start()
        return jsonify({"ok": True, "message": "The Windows print window is open - choose your printer and settings there."})
    tmp.unlink(missing_ok=True)
    if proc.returncode == 0 and ("PRINTED" in out or "CANCELLED" in out):   # finished within 4 s (e.g. cancelled at once)
        return jsonify({"ok": True, "message": "Sent to the printer." if "PRINTED" in out else "Print cancelled."})
    app.logger.error("print_image.ps1 failed: %s %s", out, err)
    return jsonify({"ok": True, "fallback": True})


@app.get("/thumb/<int:pid>")
def thumb(pid):
    p = get_photo(pid)
    orig = request.args.get("orig") == "1"           # the untouched original, shown beside the edited copy
    key = (orig, p.id, p.ver)
    data = THUMBS.get(key)
    if data is None:
        im = load_pil(p.path if orig else p.current, draft=(960, 960))
        im.thumbnail((480, 480))
        data = THUMBS.put(key, jpeg_bytes(im, 85))
    return send_file(io.BytesIO(data), mimetype="image/jpeg", max_age=3600)


@app.get("/image/<int:pid>")
def image(pid):
    p = get_photo(pid)
    full = request.args.get("full") == "1"          # full-resolution, used when zoomed in
    orig = request.args.get("orig") == "1"
    key = (orig, full, p.id, p.ver)
    data = IMAGES.get(key)
    if data is None:
        im = load_pil(p.path if orig else p.current)
        if not full:
            im.thumbnail((2400, 2400))
        data = IMAGES.put(key, jpeg_bytes(im, 93 if full else 92))
    return send_file(io.BytesIO(data), mimetype="image/jpeg", max_age=3600)


def _created_files():
    return set(_settings.get("created", []))


def _remember_created(path, yes=True, orig=None):
    """Note that this app made the _Edited file at 'path' (and a fingerprint of the original it came from)."""
    c = _created_files()
    (c.add if yes else c.discard)(str(path))
    _settings["created"] = sorted(c)[-20000:]
    fps = _settings.setdefault("created_fp", {})
    if yes and orig is not None:
        try:
            fps[str(path)] = file_fingerprint(orig)
        except OSError:
            pass
    elif not yes:
        fps.pop(str(path), None)
    save_settings(_settings)


def save_edited_copy(p):
    """Write the photo's latest edited state to <name>_Edited.<ext> beside the original.
    Same file type as the original. The ORIGINAL file is never modified."""
    dest = p.edited_path
    ext = p.path.suffix.lower()
    src = Image.open(p.current).convert("RGB")           # latest lossless working copy
    arr = np.asarray(src)
    is_gray = bool((arr[:, :, 0] == arr[:, :, 1]).all() and (arr[:, :, 1] == arr[:, :, 2]).all())
    if is_gray:                                           # keep black & white scans as true greyscale (smaller, and faithful)
        src = src.convert("L")
    full = {}
    try:                                                  # carry over date/camera info, resolution and colour profile
        orig = Image.open(p.path)
        if orig.info.get("icc_profile") and not is_gray:  # an RGB profile doesn't belong on a grey file
            full["icc_profile"] = orig.info["icc_profile"]
        if orig.info.get("dpi"):
            full["dpi"] = orig.info["dpi"]
        # NB: not for TIFF - a TIFF's own tags describe its pixel layout, and copying them corrupts the new file
        if ext in (".jpg", ".jpeg", ".webp", ".png"):
            ex = orig.getexif()
            for t, v in info_exif_tags(get_info(p)).items():   # keep the Identify... details on every new edit
                ex[t] = v
            if ex:
                ex[274] = 1                               # pixels were already rotated upright when loaded
                full["exif"] = ex.tobytes()
    except Exception:
        pass

    def write(path, kw):
        if ext in (".jpg", ".jpeg"):
            src.save(path, "JPEG", quality=95, subsampling=0, optimize=True, **kw)
        elif ext == ".png":
            src.save(path, "PNG", compress_level=6, **kw)
        elif ext in (".tif", ".tiff"):
            src.save(path, "TIFF", compression="tiff_lzw", **kw)
        elif ext == ".webp":
            src.save(path, "WEBP", quality=95, method=4, **{k: v for k, v in kw.items() if k in ("icc_profile", "exif")})
        elif ext == ".bmp":
            src.save(path, "BMP")
        elif ext == ".gif":
            src.convert("P", palette=Image.ADAPTIVE, colors=256).save(path, "GIF")
        else:
            src.save(path, "PNG")

    tmp = dest.with_name(dest.stem + ".saving" + dest.suffix)
    try:
        last = None
        # try with all the original's metadata first; if the result can't be read back, retry with less
        for kw in (full, {k: v for k, v in full.items() if k == "dpi"}, {}):
            try:
                write(tmp, kw)
                with Image.open(tmp) as chk:               # verify the new file really opens before it replaces anything
                    chk.load()
                    if chk.size != src.size:
                        raise ValueError("saved image has the wrong size")
                last = None
                break
            except Exception as e:
                last = e
                tmp.unlink(missing_ok=True)
        if last is not None:
            raise last
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    p.saved = dest
    _remember_created(dest, orig=p.path)
    return dest


def remove_edited_copy(p):
    """Used by Undo-to-original and Revert: delete the _Edited file THIS APP made."""
    if p.saved and p.saved.exists() and str(p.saved) in _created_files():
        p.saved.unlink(missing_ok=True)
        _remember_created(p.saved, False)
    p.saved = None


def _backup_prior(p):
    if not p.edits and p.saved is not None and p.base_backup is None and p.saved.exists():
        # keep an exact copy of the earlier edited file, so Undo can put it back
        bk = EDIT_DIR / f"{uuid.uuid4().hex}_prev{p.saved.suffix}"
        shutil.copy2(p.saved, bk)
        p.base_backup = bk


def _foreign_file_conflict(p, overwrite):
    if p.saved is None and p.edited_path.exists() and str(p.edited_path) not in _created_files() and not overwrite:
        return jsonify({"ok": False, "needsConfirm": True,
                        "message": f"A file called {p.edited_path.name} already exists in this folder, but it isn't this "
                                   f"photo's edited copy (another app made it, or it belongs to an earlier photo with the "
                                   f"same name). Replace it with your edited version?"}), 409
    return None


@app.post("/api/photos/<int:pid>/spot")
def spot_remove(pid):
    """Spot remover: heal one small circle. Consecutive spots share ONE working file, so a hundred spots
    don't mean a hundred copies of the picture; each spot can still be undone separately."""
    p = get_photo(pid)
    d = request.get_json(silent=True) or {}
    try:
        fx, fy, fr = float(d["x"]), float(d["y"]), float(d["r"])      # position and radius as fractions of the picture
    except Exception:
        return jsonify({"ok": False, "message": "Bad spot request."}), 400
    if not (0 <= fx <= 1 and 0 <= fy <= 1):
        return jsonify({"ok": False, "message": "That click was outside the picture."}), 400
    with lock:
        try:
            clash = _foreign_file_conflict(p, request.args.get("overwrite") == "1")
            if clash:
                return clash
            src = load_bgr(p.current)
            H, W = src.shape[:2]
            out, undo = op_spot(src, fx * W, fy * H, fr * W)
            if p.edits and p.kinds and p.kinds[-1] == "spot":
                dest = p.edits[-1]
                write_png(dest, out)
                p.spot_undo.setdefault(dest, []).append(undo)
            else:
                _backup_prior(p)
                dest = EDIT_DIR / f"{uuid.uuid4().hex}_spot.png"
                write_png(dest, out)
                p.edits.append(dest)
                p.kinds.append("spot")
                p.spot_undo[dest] = [undo]
            p.dust_runs = 0
            p.ver += 1
            note = ""
            try:
                note = f" Saved as {save_edited_copy(p).name}."
            except Exception as e:
                app.logger.exception("Could not save edited copy")
                note = f" BUT I couldn't save the file ({type(e).__name__}: {e}). Check the folder isn't read-only."
            return jsonify({"ok": True, "message": "Spot removed." + note, "photo": p.info()})
        except Exception as e:
            app.logger.exception("Spot removal failed")
            return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500


@app.get("/api/ai")
def get_ai():
    return jsonify({"ai": ai_on()})


@app.post("/api/ai")
def set_ai():
    _settings["ai"] = bool((request.get_json(silent=True) or {}).get("ai", True))
    save_settings(_settings)
    return jsonify({"ai": ai_on()})


@app.get("/api/photos/<int:pid>/info")
def photo_info_get(pid):
    p = get_photo(pid)
    return jsonify({"ok": True, "info": get_info(p), "fields": ID_FIELDS})


@app.post("/api/photos/<int:pid>/identify")
def photo_identify(pid):
    """Identify... - ask the AI. Anything the owner has already checked by hand is kept as it is."""
    p = get_photo(pid)
    try:
        res, who = identify_photo(p, get_info(p))
    except Unavailable as e:
        return jsonify({"ok": False, "message": str(e)}), 501
    except RuntimeError as e:
        return jsonify({"ok": False, "message": str(e)}), 502
    except Exception as e:
        app.logger.exception("Identify failed")
        return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500
    import time
    with lock:
        old = get_info(p) or {}
        for k, f in (old.get("fields") or {}).items():
            if f.get("checked"):
                res["fields"][k] = f
        res["source"] = who
        res["when"] = time.strftime("%Y-%m-%d %H:%M")
        try:
            msg = store_info(p, res)
        except Exception as e:
            app.logger.exception("Could not save identification")
            return jsonify({"ok": False, "message": f"Identified, but couldn't save it ({type(e).__name__}: {e})."}), 500
        return jsonify({"ok": True, "info": res, "fields": ID_FIELDS, "message": msg, "photo": p.info()})


@app.post("/api/photos/<int:pid>/info")
def photo_info_save(pid):
    """The owner's corrections from the Identify panel. Changed or confirmed fields are marked 'checked'."""
    p = get_photo(pid)
    body = request.get_json(silent=True) or {}
    import time
    with lock:
        rec = get_info(p) or {"summary": "", "fields": {}, "source": "entered by hand"}
        rec.setdefault("fields", {})
        for k in ID_KEYS:
            f = (body.get("fields") or {}).get(k)
            if not isinstance(f, dict):
                continue
            val = str(f.get("value", "")).strip()[:200] or "unknown"
            cur = rec["fields"].get(k) or {"confidence": "low", "reason": ""}
            if f.get("checked") or val != cur.get("value"):
                cur = {**cur, "value": val, "checked": True}
            rec["fields"][k] = cur
        rec["edited_by_hand"] = time.strftime("%Y-%m-%d %H:%M")
        try:
            msg = store_info(p, rec)
        except Exception as e:
            app.logger.exception("Could not save identification")
            return jsonify({"ok": False, "message": f"Couldn't save ({type(e).__name__}: {e})."}), 500
        return jsonify({"ok": True, "info": rec, "message": msg, "photo": p.info()})


@app.post("/api/photos/<int:pid>/info/clear")
def photo_info_clear(pid):
    """'Clear all' in the Identify panel: forget this photo's details everywhere. If the edited copy was only
    an exact copy made to hold the details (no real edits), it is removed too. The original is never touched."""
    p = get_photo(pid)
    with lock:
        try:
            put_info(p, None)
            msg = "All the identification details for this photo have been cleared."
            if p.saved is not None and p.saved.exists() and str(p.saved) in _created_files():
                same = False
                try:
                    if p.edits:
                        raise ValueError("really edited")
                    a, b = load_bgr(p.path), load_bgr(p.saved)
                    same = a.shape == b.shape and bool((a == b).all())
                except Exception:
                    pass
                if same:                                  # just a copy made for the details: remove it
                    remove_edited_copy(p)
                    if p.base_backup is not None:
                        p.base_backup.unlink(missing_ok=True)
                        p.base_backup = None
                    p.ver += 1
                    msg += " The copy made to hold them has been removed."
                else:
                    try:
                        write_info_into_file(p.saved, None)
                        msg += f" They've also been removed from {p.saved.name}."
                    except Exception as e:
                        msg += f" (Couldn't remove them from {p.saved.name}: {type(e).__name__}: {e}.)"
            return jsonify({"ok": True, "message": msg, "photo": p.info()})
        except Exception as e:
            app.logger.exception("Clear failed")
            return jsonify({"ok": False, "message": f"Couldn't clear ({type(e).__name__}: {e})."}), 500


@app.get("/api/prompts")
def recent_prompts():
    return jsonify({"prompts": _settings.get("prompts", [])[:8]})


@app.post("/api/photos/<int:pid>/custom")
def custom_edit(pid):
    """'Tell me what you want...' - the owner's own prompt, done by AI; becomes a normal edit (so Undo and
    Show original / Show edited work)."""
    p = get_photo(pid)
    text = str((request.get_json(silent=True) or {}).get("prompt", "")).strip()
    if len(text) < 3:
        return jsonify({"ok": False, "message": "Please type what you'd like done to the photo."}), 400
    text = text[:2000]
    if not ai_on():
        return jsonify({"ok": False, "message": AI_OFF_MSG}), 400
    with lock:
        try:
            clash = _foreign_file_conflict(p, request.args.get("overwrite") == "1")
            if clash:
                return clash
            area = (request.get_json(silent=True) or {}).get("area")
            if area:
                try:
                    box = tuple(float(area[k]) for k in ("x0", "y0", "x1", "y1"))
                except Exception:
                    return jsonify({"ok": False, "message": "Bad area."}), 400
                out, msg = op_custom_area(load_bgr(p.current), text, box)
            else:
                out, msg = op_custom(load_bgr(p.current), text)
            _backup_prior(p)
            dest = EDIT_DIR / f"{uuid.uuid4().hex}_custom.png"
            write_png(dest, out)
            p.edits.append(dest)
            p.kinds.append("custom")
            p.dust_runs = 0
            p.ver += 1
            pr = [text] + [t for t in _settings.get("prompts", []) if t != text]      # remember it for next time
            _settings["prompts"] = pr[:8]
            save_settings(_settings)
            try:
                msg += f" Saved as {save_edited_copy(p).name}."
            except Exception as e:
                app.logger.exception("Could not save edited copy")
                msg += f" BUT I couldn't save the file ({type(e).__name__}: {e}). Check the folder isn't read-only."
            return jsonify({"ok": True, "message": msg, "photo": p.info()})
        except Unavailable as e:
            return jsonify({"ok": False, "message": str(e)}), 501
        except RuntimeError as e:
            return jsonify({"ok": False, "message": str(e)}), 502
        except Exception as e:
            app.logger.exception("Custom edit failed")
            return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500


@app.get("/api/photos/<int:pid>/size")
def photo_size(pid):
    """Pixel size of the picture as it is now (what a crop box is measured against)."""
    p = get_photo(pid)
    with lock:
        im = load_pil(p.current)
        return jsonify({"w": im.width, "h": im.height})


@app.post("/api/photos/<int:pid>/crop")
def crop_photo(pid):
    """Crop to a box given as fractions of the picture (x0, y0, x1, y1)."""
    p = get_photo(pid)
    d = request.get_json(silent=True) or {}
    try:
        fx0, fy0, fx1, fy1 = (float(d[k]) for k in ("x0", "y0", "x1", "y1"))
    except Exception:
        return jsonify({"ok": False, "message": "Bad crop request."}), 400
    with lock:
        try:
            clash = _foreign_file_conflict(p, request.args.get("overwrite") == "1")
            if clash:
                return clash
            src = load_bgr(p.current)
            H, W = src.shape[:2]
            x0, x1 = sorted((int(round(max(0.0, min(1.0, fx0)) * W)), int(round(max(0.0, min(1.0, fx1)) * W))))
            y0, y1 = sorted((int(round(max(0.0, min(1.0, fy0)) * H)), int(round(max(0.0, min(1.0, fy1)) * H))))
            if x1 - x0 < 8 or y1 - y0 < 8:
                return jsonify({"ok": False, "message": "That crop box is too small."}), 400
            if (x0, y0, x1, y1) == (0, 0, W, H):
                return jsonify({"ok": True, "message": "The box covers the whole picture - nothing to crop.", "photo": p.info()})
            out = np.ascontiguousarray(src[y0:y1, x0:x1])
            _backup_prior(p)
            dest = EDIT_DIR / f"{uuid.uuid4().hex}_crop.png"
            write_png(dest, out)
            p.edits.append(dest)
            p.kinds.append("crop")
            p.dust_runs = 0
            p.ver += 1
            msg = f"Cropped to {x1 - x0} x {y1 - y0} pixels (from {W} x {H})."
            try:
                msg += f" Saved as {save_edited_copy(p).name}."
            except Exception as e:
                app.logger.exception("Could not save edited copy")
                msg += f" BUT I couldn't save the file ({type(e).__name__}: {e}). Check the folder isn't read-only."
            return jsonify({"ok": True, "message": msg, "photo": p.info()})
        except Exception as e:
            app.logger.exception("Crop failed")
            return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500


@app.post("/api/photos/<int:pid>/rotate")
def rotate_photo(pid):
    """Rotate around a chosen pivot. Position is given as fractions of the picture (may lie outside it)."""
    p = get_photo(pid)
    d = request.get_json(silent=True) or {}
    try:
        fx, fy, ang = float(d["x"]), float(d["y"]), float(d["angle"])
    except Exception:
        return jsonify({"ok": False, "message": "Bad rotate request."}), 400
    if not (-3 <= fx <= 4 and -3 <= fy <= 4 and -360 <= ang <= 360):
        return jsonify({"ok": False, "message": "That rotation is out of range."}), 400
    with lock:
        try:
            clash = _foreign_file_conflict(p, request.args.get("overwrite") == "1")
            if clash:
                return clash
            src = load_bgr(p.current)
            H, W = src.shape[:2]
            out, msg = op_rotate(src, fx * W, fy * H, ang)
            if out is src:
                return jsonify({"ok": True, "message": msg, "photo": p.info()})
            _backup_prior(p)
            dest = EDIT_DIR / f"{uuid.uuid4().hex}_rotate.png"
            write_png(dest, out)
            p.edits.append(dest)
            p.kinds.append("rotate")
            p.dust_runs = 0
            p.ver += 1
            try:
                msg += f" Saved as {save_edited_copy(p).name}."
            except Exception as e:
                app.logger.exception("Could not save edited copy")
                msg += f" BUT I couldn't save the file ({type(e).__name__}: {e}). Check the folder isn't read-only."
            return jsonify({"ok": True, "message": msg, "photo": p.info()})
        except Unavailable as e:
            return jsonify({"ok": False, "message": str(e)}), 501
        except RuntimeError as e:
            return jsonify({"ok": False, "message": str(e)}), 502
        except Exception as e:
            app.logger.exception("Rotate failed")
            return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500


def op_saturation(bgr, factor):
    """Colour saturation: 1.0 = unchanged, 0 = black and white, 2 = twice as vivid. Same maths as the browser's
    live preview (a straight blend between each pixel and its grey), so what you saw is what you get."""
    f = float(factor)
    if abs(f - 1.0) < 0.005:
        return bgr
    b, g, r = (bgr[:, :, i].astype(np.float32) for i in range(3))
    grey = 0.2126 * r + 0.7152 * g + 0.0722 * b
    out = np.dstack([grey + f * (c - grey) for c in (b, g, r)])
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def op_adjust(bgr, brightness=0.0, contrast=0.0, saturation=100.0, red=0.0, green=0.0, blue=0.0):
    """Brightness / contrast / saturation from the viewer's Adjust panel. brightness and contrast run -100..+100
    (0 = unchanged), saturation is a percentage (100 = unchanged). Same maths and order as the browser's live
    preview (CSS brightness -> contrast -> saturate, clipped after each step), so what you saw is what you get."""
    bf = 1.0 + float(brightness) / 100.0
    cf = 1.0 + float(contrast) / 100.0
    sf = float(saturation) / 100.0
    gains = [1.0 + float(blue) / 100.0, 1.0 + float(green) / 100.0, 1.0 + float(red) / 100.0]  # B, G, R order
    rgb_on = any(abs(g - 1) >= 0.005 for g in gains)
    if abs(bf - 1) < 0.005 and abs(cf - 1) < 0.005 and abs(sf - 1) < 0.005 and not rgb_on:
        return bgr
    img = bgr.astype(np.float32)
    if abs(bf - 1) >= 0.005:
        img = np.clip(img * bf, 0, 255)
    if abs(cf - 1) >= 0.005:
        img = np.clip((img - 127.5) * cf + 127.5, 0, 255)
    out = np.clip(img + 0.5, 0, 255).astype(np.uint8)
    if abs(sf - 1) >= 0.005:
        out = op_saturation(out, sf)
    if rgb_on:  # colour balance: a gentle per-channel gain, applied last like the browser's url(#rgbf) filter
        out = np.clip(out.astype(np.float32) * np.array(gains, np.float32) + 0.5, 0, 255).astype(np.uint8)
    return out


@app.post("/api/photos/<int:pid>/adjust")
def adjust_photo(pid):
    p = get_photo(pid)
    try:
        body = request.get_json(silent=True) or {}
        br = float(body.get("brightness", 0))
        co = float(body.get("contrast", 0))
        sa = float(body.get("saturation", 100))
        rd = float(body.get("red", 0)); gr = float(body.get("green", 0)); bl = float(body.get("blue", 0))
    except Exception:
        return jsonify({"ok": False, "message": "Bad adjust request."}), 400
    if not (-100 <= br <= 100 and -100 <= co <= 100 and 0 <= sa <= 300 and all(-50 <= v <= 50 for v in (rd, gr, bl))):
        return jsonify({"ok": False, "message": "Brightness and contrast must be -100 to +100, saturation 0% to 300%, red/green/blue -50% to +50%."}), 400
    if p.is_bw:
        sa, rd, gr, bl = 100.0, 0.0, 0.0, 0.0  # no colour to adjust on a B&W photo
    with lock:
        try:
            clash = _foreign_file_conflict(p, request.args.get("overwrite") == "1")
            if clash:
                return clash
            src = load_bgr(p.current)
            out = op_adjust(src, br, co, sa, rd, gr, bl)
            if out is src:
                return jsonify({"ok": True, "message": "Nothing to change - all sliders were at zero.", "photo": p.info()})
            _backup_prior(p)
            dest = EDIT_DIR / f"{uuid.uuid4().hex}_adjust.png"
            write_png(dest, out)
            p.edits.append(dest)
            p.kinds.append("adjust")
            p.is_bw = p.bw_status(p.current)
            p.dust_runs = 0
            p.ver += 1
            parts = []
            if br: parts.append(f"brightness {br:+g}")
            if co: parts.append(f"contrast {co:+g}")
            if sa != 100: parts.append(f"saturation {sa:g}%")
            for nm, v in (("red", rd), ("green", gr), ("blue", bl)):
                if v: parts.append(f"{nm} {v:+g}%")
            msg = "Adjusted: " + ", ".join(parts) + "."
            try:
                msg += f" Saved as {save_edited_copy(p).name}."
            except Exception as e:
                app.logger.exception("Could not save edited copy")
                msg += f" BUT I couldn't save the file ({type(e).__name__}: {e}). Check the folder isn't read-only."
            return jsonify({"ok": True, "message": msg, "photo": p.info()})
        except Exception as e:
            app.logger.exception("Adjust failed")
            return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500


@app.post("/api/photos/<int:pid>/bwflag")
def bw_flag(pid):
    """Menu: 'Treat as Colour photo' / 'Treat as B&W photo'. Only changes how Bikebase labels the photo (and which
    tools are offered); the picture itself is not touched. Choosing it again for a photo that is now what the
    automatic check says clears the override."""
    p = get_photo(pid)
    want = not p.is_bw
    auto = detect_bw(p.current)
    d = _settings.setdefault("bw", {})
    if want == auto:
        d.pop(str(p.path), None)
    else:
        d[str(p.path)] = want
    save_settings(_settings)
    p.is_bw = want
    p.ver += 1
    return jsonify({"ok": True, "photo": p.info(),
                    "message": f"Now treated as a {'B&W' if want else 'colour'} photo."})


@app.post("/api/photos/<int:pid>/saturation")
def saturation_photo(pid):
    p = get_photo(pid)
    try:
        pct = float((request.get_json(silent=True) or {})["percent"])
    except Exception:
        return jsonify({"ok": False, "message": "Bad saturation request."}), 400
    if not (0 <= pct <= 300):
        return jsonify({"ok": False, "message": "Saturation must be between 0% and 300%."}), 400
    with lock:
        try:
            clash = _foreign_file_conflict(p, request.args.get("overwrite") == "1")
            if clash:
                return clash
            src = load_bgr(p.current)
            out = op_saturation(src, pct / 100.0)
            if out is src:
                return jsonify({"ok": True, "message": "Saturation left at 100% - nothing to change.", "photo": p.info()})
            _backup_prior(p)
            dest = EDIT_DIR / f"{uuid.uuid4().hex}_saturation.png"
            write_png(dest, out)
            p.edits.append(dest)
            p.kinds.append("saturation")
            p.is_bw = p.bw_status(p.current)
            p.dust_runs = 0
            p.ver += 1
            msg = f"Colour saturation set to {pct:g}%."
            try:
                msg += f" Saved as {save_edited_copy(p).name}."
            except Exception as e:
                app.logger.exception("Could not save edited copy")
                msg += f" BUT I couldn't save the file ({type(e).__name__}: {e}). Check the folder isn't read-only."
            return jsonify({"ok": True, "message": msg, "photo": p.info()})
        except Exception as e:
            app.logger.exception("Saturation failed")
            return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500


@app.post("/api/photos/<int:pid>/<action>")
def do_action(pid, action):
    p = get_photo(pid)
    overwrite = request.args.get("overwrite") == "1"
    with lock:
        try:
            is_edit = action in ACTIONS
            if is_edit and p.saved is None and p.edited_path.exists() \
                    and str(p.edited_path) not in _created_files() and not overwrite:
                # a file with that name is already there and this app didn't make it: ask first
                return jsonify({"ok": False, "needsConfirm": True,
                                "message": f"A file called {p.edited_path.name} already exists in this folder, but it isn't this "
                                           f"photo's edited copy (another app made it, or it belongs to an earlier photo with the "
                                           f"same name). Replace it with your edited version?"}), 409
            note = ""
            popped = False
            if action == "undo":
                partial = False
                if p.edits:
                    last = p.edits[-1]
                    stack = p.spot_undo.get(last)
                    if stack and len(stack) > 1:                 # several spots in this file: undo just the latest one
                        x0, y0, before = stack.pop()
                        img = load_bgr(last)
                        img[y0:y0 + before.shape[0], x0:x0 + before.shape[1]] = before
                        write_png(last, img)
                        partial = True
                    else:
                        p.edits.pop().unlink(missing_ok=True)
                        p.spot_undo.pop(last, None)
                        popped = True
                        if p.kinds and p.kinds.pop() == "dust":
                            p.dust_runs = max(0, p.dust_runs - 1)
                msg = "Undone." if popped else ("Undid the last spot." if partial else "Nothing to undo.")
            elif action == "revert":
                for e in p.edits:
                    e.unlink(missing_ok=True)
                p.edits.clear()
                p.kinds.clear()
                p.spot_undo.clear()
                p.dust_runs = 0
                if p.base_backup is not None:
                    p.base_backup.unlink(missing_ok=True)
                    p.base_backup = None
                msg = "Reverted to the original."
            elif is_edit:
                if action == "colourise" and not p.is_bw:
                    return jsonify({"ok": False, "message": "This photo is already in colour."}), 400
                src = load_bgr(p.current)
                if action == "dust":
                    out, msg = op_dust(src, level=p.dust_runs + 1)
                    p.dust_runs += 1                       # the next run will be a little more thorough
                else:
                    out, msg = ACTIONS[action](src)
                    p.dust_runs = 0
                if out is src:                             # nothing to change: don't save a pointless copy
                    return jsonify({"ok": True, "message": msg, "photo": p.info()})
                if not p.edits and p.saved is not None and p.base_backup is None and p.saved.exists():
                    # keep an exact copy of the earlier edited file, so Undo can put it back
                    bk = EDIT_DIR / f"{uuid.uuid4().hex}_prev{p.saved.suffix}"
                    shutil.copy2(p.saved, bk)
                    p.base_backup = bk
                dest = EDIT_DIR / f"{uuid.uuid4().hex}_{action}.png"
                write_png(dest, out)
                p.edits.append(dest)
                p.kinds.append(action)
                if action == "colourise":
                    p.is_bw = False
            else:
                abort(404)
            p.ver += 1
            if action in ("undo", "revert"):
                p.is_bw = p.bw_status(p.current)            # B&W status follows the current picture
            # keep the saved _Edited file in step with what's on screen
            try:
                if p.edits:
                    note = f" Saved as {save_edited_copy(p).name}."
                elif action == "revert":
                    if p.saved is not None:
                        gone = p.saved.name
                        remove_edited_copy(p)
                        note = f" Removed {gone}."
                elif popped:                                   # undid the last session edit
                    if p.base_backup is not None and p.base_backup.exists():
                        dest = p.saved or p.edited_path
                        shutil.copy2(p.base_backup, dest)      # put the earlier edited copy back exactly
                        p.saved = dest
                        p.base_backup.unlink(missing_ok=True)
                        p.base_backup = None
                        note = f" Restored {dest.name} as it was."
                    elif p.saved is not None:
                        gone = p.saved.name
                        remove_edited_copy(p)
                        note = f" Removed {gone}."
            except Exception as e:
                app.logger.exception("Could not save edited copy")
                note = f" BUT I couldn't save the file ({type(e).__name__}: {e}). Check the folder isn't read-only."
            return jsonify({"ok": True, "message": msg + note, "photo": p.info()})
        except HTTPException:
            raise
        except Unavailable as e:
            return jsonify({"ok": False, "message": str(e)}), 501
        except RuntimeError as e:
            return jsonify({"ok": False, "message": str(e)}), 502
        except Exception as e:
            app.logger.exception("Edit failed")
            return jsonify({"ok": False, "message": f"{type(e).__name__}: {e}"}), 500


@app.post("/api/photos/<int:pid>/delete")
def delete_photo(pid):
    """Move the EDITED copy to the Recycle Bin so the photo can be edited again from scratch.
    The original photo can never be deleted from here."""
    p = get_photo(pid)
    if not p.edits and p.saved is None:
        return jsonify({"ok": False, "message": "Only edited copies can be deleted here. Original photos are never deleted by this app."}), 400
    try:
        from send2trash import send2trash
    except Exception:
        return jsonify({"ok": False, "message": "Deleting needs the 'send2trash' add-on, which isn't installed yet. "
                                                "Close the app and double-click start.bat again (it installs it)."}), 501
    with lock:
        try:
            gone = None
            ed = p.saved
            if ed is not None and ed.exists() and ed != p.path and str(ed) in _created_files():
                send2trash(str(ed))                           # only a file this app made, and never the original
                _remember_created(ed, False)
                gone = ed.name
            elif ed is not None and ed.exists() and ed != p.path:
                return jsonify({"ok": False, "message": f"{ed.name} wasn't made by this app, so I've left it alone."}), 400
            _cleanup_temp(p)
            p.edits.clear()
            p.kinds.clear()
            p.spot_undo.clear()
            p.dust_runs = 0
            p.base_backup = None
            p.saved = None
            p.ver += 1
            try:
                p.is_bw = p.bw_status(p.path)
            except Exception:
                pass
            THUMBS.clear()
            IMAGES.clear()
            msg = (f"Moved {gone} to the Recycle Bin. " if gone else "Discarded the edits. ")
            return jsonify({"ok": True, "message": msg + f"{p.name} is back to the original - you can start again.", "photo": p.info()})
        except Exception as e:
            app.logger.exception("Delete failed")
            return jsonify({"ok": False, "message": f"Couldn't delete: {type(e).__name__}: {e}"}), 500


# --------------------------------------------------------------------------- #
#  Updates (see updater.py)
# --------------------------------------------------------------------------- #
import updater

BOOT_ID = uuid.uuid4().hex   # changes every time the app starts, so the page can tell when a restart has finished


@app.get("/api/update/check")
def update_check():
    info = dict(updater.check(force=request.args.get("force") == "1"))
    info["boot"] = BOOT_ID
    return jsonify(info)


def _restart_app():
    """Open a fresh start.bat window (it re-checks the add-ons, then starts the new code) and close this one.
    Exit code 3 tells the old start.bat window to close itself instead of waiting for a key press."""
    try:
        subprocess.Popen(f'start "Motorbase" "{HERE / "start.bat"}" restart', shell=True, cwd=str(HERE))
    finally:
        os._exit(3)


@app.post("/api/update/apply")
def update_apply():
    with lock:
        try:
            res = updater.apply()
        except Exception as e:
            app.logger.exception("Update failed")
            return jsonify({"ok": False, "message": f"Update failed ({type(e).__name__}: {e}). Nothing was lost - "
                                                     f"any replaced files are in the backups folder."}), 500
    if res.get("ok") and res.get("updated"):
        threading.Timer(1.5, _restart_app).start()
    res["boot"] = BOOT_ID
    return jsonify(res)


if __name__ == "__main__":
    print(f"Motorbase {updater.local_version()}")
    print(f"Photo folder: {PHOTO_DIR}")
    if not PHOTO_DIR.is_dir():
        print("  !! That folder doesn't exist. Pass the right path:  python app.py \"C:\\path\\to\\photos\"")
    scan()
    print(f"Found {len(photos)} photos.  Open http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, threaded=True)
