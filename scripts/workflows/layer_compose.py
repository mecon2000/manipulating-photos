#!/home/rong/openclaw-venv/bin/python3
"""Compose: rebuild a deconstructed technique on one of Ronnie's photos (plans/deconstruct.md).

A *piece* = one photo x one recipe, in shared/deconstruct/pieces/<photo>__<recipe>/:
  piece.json      the editable state (layers from the recipe + riffs, decisions, seeds)
  source.jpg      the (smart-cropped) photo        mask.png  subject mask (BiRefNet)
  final.jpg       latest render                    layers/   per-layer RGBA PNGs
  piece.psd       layered file                     history/  NNN.jpg + history.jsonl —
                                                   every render and every pick, for the
                                                   making-of reel later
  questions/      choice sets (A/B/C renders + sheet) for the review room

  layer_compose.py init  --photo P --recipe R [--wildness 0.5] [--crop N | --custom x1,y1,x2,y2]
                         [--disable id,id] [--set id.param=value ...] [--context "..."]
  layer_compose.py render PIECE [--full]
  layer_compose.py set    PIECE id.param=value ... [--note "why"]   (then renders)
  layer_compose.py options PIECE --question "..." --vary id.param=a,b,c
         vary keys: id.<param> | id.z | id.enabled | id.seed | base.<k> | background.<k>
  layer_compose.py pick   PIECE --question qN --choice B
  layer_compose.py variant PIECE <layer-id> [--count 3 | --seed N ...]  one layer, other seeds → layers/variants/
  layer_compose.py order  PIECE id,id,subject,id,...       bottom→top; left of subject = under
  layer_compose.py save   PIECE --name "..."               savepoint (piece.json + final.jpg)
  layer_compose.py restore PIECE --savepoint N             (savepoint 0 = start, always there)
  layer_compose.py fav    PIECE [--name "..."]             full-res + <photo>__<recipe>.psd →
                                                           shared/favorites + favorites.json
  set/order take --no-render (fast client edits; render later). Every render writes
  layers/manifest.json + one RGBA PNG per layer (disabled ones too, + paper and finish).

Cropping is smart-crop.py's job (choose with `smart-crop.py --source P --show-options`).
"""
import argparse, copy, json, math, os, re, subprocess, sys, time, zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from scipy.ndimage import gaussian_filter, distance_transform_edt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wall_layers as wl  # noqa: E402

ROOT = Path("~/.openclaw/workspace/shared/deconstruct").expanduser()
PIECES = ROOT / "pieces"
PREVIEW = 1600
# per-layer render cache on ext4 (studio/state is gitignored runtime state)
LAYER_CACHE = HERE.parent.parent / "studio" / "state" / "layer_cache"
LETTERS = "ABCDEFGH"


# ---------------------------------------------------------------- piece state
def load(piece):
    d = Path(piece)
    if not d.is_absolute() and not d.exists():
        d = PIECES / piece
    return d, json.loads((d / "piece.json").read_text())


def save(d, P):
    (d / "piece.json").write_text(json.dumps(P, indent=2, ensure_ascii=False))


def hist(d, P, event, **kw):
    """Append to history.jsonl; returns the history index for this event."""
    h = d / "history"
    h.mkdir(exist_ok=True)
    n = len(list(h.glob("*.jpg")))
    rec = {"i": n, "t": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **kw}
    with (h / "history.jsonl").open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return n


def parse_val(v):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def apply_set(P, key, val):
    """id.param=value  |  id.z / id.enabled / id.seed / id.region  |  base.k / background.k"""
    head, _, k = key.partition(".")
    if head == "finish" and k == "enabled":       # the grain & scratches pass
        P["base"]["finish"] = val
        return
    if head == "finish" and k == "grain":         # its amount (wins over the recipe's)
        P["base"]["finish_grain"] = val
        return
    if head in ("base", "background"):
        P[head][k] = val
        return
    if k in ("bbox", "params.bbox"):
        raise SystemExit("bbox only marks where the element sat in the REFERENCE photo — nothing "
                         "reads it. To keep a layer off/on part of the picture use "
                         f"{head}.exclude=x0,y0,x1,y1 or {head}.include=x0,y0,x1,y1 "
                         "(normalized, ';' between boxes; empty value clears).")
    if k.startswith("params."):       # id.params.x == id.x (it was stored as a dead "params.x" key)
        k = k[len("params."):]
    for L in P["layers"]:
        if L["id"] == head:
            if k == "kind" and val not in wl.GENERATORS and val not in ("subject_cut", "grain", "scratches"):
                raise SystemExit(f"unknown kind '{val}'. Kinds: {', '.join(sorted(wl.GENERATORS))}")
            if k in ("z", "enabled", "removed", "seed", "region", "kind"):
                L[k] = val
            else:
                L["params"][k] = val
            return
    raise SystemExit(f"no layer '{head}' (have: {', '.join(L['id'] for L in P['layers'])})")


# ---------------------------------------------------------------- init
def smart_crop(photo, d, crop=None, custom=None):
    if crop is None and custom is None:
        return photo
    cmd = [sys.executable, str(HERE / "smart-crop.py"), "--source", str(photo), "--local-output-dir", str(d)]
    cmd += ["--crop", str(crop)] if crop is not None else ["--custom", custom]
    out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "NOTIFY_DISABLE": "1"})
    m = re.search(r"→ (.+\.jpg)", out.stdout)
    if not m:
        raise SystemExit(f"smart-crop failed:\n{out.stdout[-800:]}{out.stderr[-800:]}")
    return Path(m.group(1).strip())


def photo_palettes(img, palettes):
    """Per-photo palettes: the photo's own dominant hues poured into the recipe's colour roles.
    Template = the recipe's first palette. Neutral roles (near-black / near-white) are kept;
    chromatic roles keep their lightness but take a photo hue, the most colourful role getting
    the photo's most present colourful hue. Chroma is lifted to at least the template's, so a
    muted skin/wall hue becomes a usable paint colour. Returns {"photo": …, "photo-opposite": …}
    (opposite = the same hues rotated 180°)."""
    import cv2
    if not palettes:
        return {}
    tmpl = next(iter(palettes.values()))
    a = np.asarray(img.convert("RGB").resize((160, int(160 * img.height / img.width))), np.uint8)
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    L, A, B = lab[:, 0] * 100 / 255, lab[:, 1] - 128, lab[:, 2] - 128
    C = np.hypot(A, B)
    sel = (C > 8) & (L > 12) & (L < 95)
    if sel.sum() < 200:          # black-and-white photo: no colours of its own to offer
        return {}
    ab = np.stack([A[sel], B[sel]], 1)
    k = int(min(5, max(1, len(ab) // 40)))
    _, lab_k, cent = cv2.kmeans(ab, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
                                3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lab_k.ravel(), minlength=k)
    hues = [float(np.arctan2(c[1], c[0])) for c in cent]
    weight = [counts[i] * (1 + np.hypot(*cent[i]) / 20) for i in range(k)]
    order = [hues[i] for i in np.argsort(weight)[::-1]]
    # spread: two hues closer than 25° count as one; fill with rotations so roles differ
    picked = []
    for h in order:
        if all(abs(np.angle(np.exp(1j * (h - q)))) > np.deg2rad(25) for q in picked):
            picked.append(h)
    while len(picked) < 4:
        picked.append(picked[0] + np.deg2rad(60 * len(picked)) if picked else 0.5)

    def to_lab(hx):
        rgb = np.array([[wl.hex_rgb(hx) * 255]], np.uint8)
        l = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
        return l[0] * 100 / 255, l[1] - 128, l[2] - 128

    def to_hex(Lv, Av, Bv):
        px = np.array([[[Lv * 255 / 100, Av + 128, Bv + 128]]], np.float32).clip(0, 255).astype(np.uint8)
        r, g, b = cv2.cvtColor(px, cv2.COLOR_LAB2RGB)[0, 0]
        return f"#{r:02x}{g:02x}{b:02x}"

    roles = [(r, *to_lab(h)) for r, h in tmpl.items()]
    chrom = sorted([x for x in roles if np.hypot(x[2], x[3]) > 15], key=lambda x: -np.hypot(x[2], x[3]))
    out = {}
    for name, rot in (("photo", 0.0), ("photo-opposite", np.pi)):
        pal = {r: h for r, h in tmpl.items()}
        for i, (r, Lv, Av, Bv) in enumerate(chrom):
            h = picked[i % len(picked)] + rot
            c = max(np.hypot(Av, Bv), 40.0)
            pal[r] = to_hex(Lv, c * np.cos(h), c * np.sin(h))
        out[name] = pal
    return out


def cmd_init(a):
    import riff as R
    photo = Path(a.photo).expanduser()
    rp = ROOT / "recipes" / f"{a.recipe}.json"
    recipe = json.loads(rp.read_text())
    if a.name:                  # Studio reserves the folder (empty) and passes its name
        d = PIECES / a.name
    else:                       # CLI: never overwrite an existing piece — take the next free name
        base = f"{photo.stem}__{a.recipe}"
        d, n = PIECES / base, 2
        while (d / "piece.json").exists():
            d, n = PIECES / f"{base}_{n}", n + 1
    d.mkdir(parents=True, exist_ok=True)
    src = smart_crop(photo, d, a.crop, a.custom)
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    im.save(d / "source.jpg", quality=95)
    seed = a.seed if a.seed is not None else int(time.time()) % 100000
    # mix the photo in: the same --seed on two photos must not give two pieces the
    # same scraps / glyph layouts / brush strokes (Elina came out as Elly's twin)
    import zlib
    seed = (seed + zlib.crc32(photo.stem.encode())) % 100000
    P = {"schema": 1, "photo": str(photo), "crop": {"n": a.crop, "custom": a.custom},
         "recipe": a.recipe, "seed": seed, "wildness": a.wildness,
         "palette": recipe.get("palette", []), "palettes": copy.deepcopy(recipe.get("palettes", {})),
         "base": copy.deepcopy(recipe["base"]),
         "background": copy.deepcopy(recipe["background"]),
         "layers": copy.deepcopy(recipe["layers"]), "themes": [], "decisions": []}
    if P["palettes"]:                       # + this photo's own colours as palettes
        P["palettes"].update(photo_palettes(im, P["palettes"]))
    P["base"]["edge_dissolve"] = 0   # Ronnie: no torn-edge effect — clean cut-out
    for i, L in enumerate(P["layers"]):
        L.setdefault("seed", seed + 101 * (i + 1))
        if L.get("kind") == "paper_scraps":
            L.setdefault("params", {})["unreadable"] = True
        if L.get("kind") == "ink_smear":      # own set of Flux brush strokes per piece
            L.setdefault("params", {}).setdefault("brush_seed", 1000 + (seed % 9000) * 4)
    for lid in filter(None, (a.disable or "").split(",")):
        apply_set(P, f"{lid}.enabled", False)
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        apply_set(P, k, parse_val(v))
    if a.wildness > 0.15:
        print(f"riffing (wildness {a.wildness}) ...")
        rf = R.riff(photo, P, a.wildness, a.context)
        P["themes"] = rf.get("themes", [])
        for j, L in enumerate(rf.get("riffs", [])):
            L["seed"] = seed + 977 * (j + 1)
            ids = {x["id"] for x in P["layers"]}
            while L["id"] in ids:
                L["id"] += "_r"
            P["layers"].append(L)
    P["layers"].sort(key=lambda L: L.get("kind") == "drop_shadow" and L.get("z") == "under")  # her shadow falls on everything behind her
    P["decisions"].append({"t": time.strftime("%F %T"), "init": {
        "disable": a.disable, "set": a.set, "wildness": a.wildness, "context": a.context}})
    save(d, P)
    if recipe.get("ai_backdrop") and not a.no_ai_bg:   # recipe pipeline step: the AI version's BG
        r = subprocess.run([str(HERE / "bg_from_stylized.py"), "--piece", str(d)],
                           capture_output=True, text=True)
        print(r.stdout[-600:] if r.returncode == 0 else f"ai_backdrop FAILED (piece still made):\n{r.stderr[-800:]}")
        P = json.loads((d / "piece.json").read_text())
    print(f"Piece: {d}")
    for L in P["layers"]:
        print(f"  {'✓' if L.get('enabled', True) else '·'} {L['id']:<32} {L['kind']:<13} "
              f"{L['z']:<5} {'riff' if L.get('riff') else ''}")
    render(d, P, event="init")
    ensure_start(d)
    return d


# ---------------------------------------------------------------- render
def bw(rgb, base, mask=None):
    lum = rgb @ np.array([0.27, 0.62, 0.11], np.float32)
    if mask is not None and (mask > 0.5).any():
        # levels from the SUBJECT only (backlit shots otherwise go murky), then lift
        # the midtones so skin reads pale/statue-like as in the refs
        v = lum[mask > 0.5]
        lo, hi = np.percentile(v, [1.5, 99.5])
        lum = np.clip((lum - lo) / max(1e-3, hi - lo), 0, 1)
        med = float(np.median(lum[mask > 0.5]))
        target = float(base.get("subject_mid", 0.55))
        if 0.02 < med < 0.98:
            lum = lum ** (np.log(target) / np.log(med))
    preset = base.get("preset", "tri-x-punch")
    c = float(base.get("contrast", 1.5))
    if preset == "high-key":
        lum = lum ** 0.8
    elif preset == "low-key":
        lum = lum ** 1.3
    elif preset == "soft-matte":
        c *= 0.7
    k = 4 + 6 * (c - 1)                       # S-curve steepness
    out = 1 / (1 + np.exp(-k * (lum - 0.5)))
    lo, hi = 1 / (1 + np.exp(k * 0.5)), 1 / (1 + np.exp(-k * 0.5))
    out = (out - lo) / (hi - lo)
    if preset in ("tri-x-punch", "newsprint"):
        out = np.clip((out - 0.05) / 0.9, 0, 1)   # crush blacks, chalk highlights
    b = float(base.get("blacks", 0) or 0)         # 0-1: deeper blacks, highlights stay where they are
    if b > 0:
        out = np.clip((out - 0.25 * b) / (1 - 0.25 * b), 0, 1) ** (1 + 0.7 * b)
    return out.astype(np.float32)


def _lifted(im):
    """Brightened copy for masking only: gamma lift + CLAHE pulls dark hair / shoulders
    out of a dark room so the matting model sees their edge. Never shown."""
    import cv2
    a = np.asarray(im.convert("RGB"), np.float32) / 255
    a = np.power(a, 0.45)
    lab = cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[..., 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def _person_mask(im):
    """MediaPipe multiclass 'anything that's her' (skin/hair/clothes). Coarse edges, but it
    keeps skin the matting model drops in low light (chest between harness straps)."""
    import cv2
    import mediapipe as mp
    W, H = im.size
    small = im.convert("RGB").copy()
    small.thumbnail((1024, 1024))
    model = Path("~/openclaw-venv/mediapipe_models/selfie_multiclass.tflite").expanduser()
    with mp.tasks.vision.ImageSegmenter.create_from_options(mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            output_category_mask=True)) as seg:
        cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                  data=np.ascontiguousarray(np.asarray(small)))).category_mask
        cm = cm.numpy_view().squeeze().copy()   # copy before the segmenter closes (buffer is freed)
    person = ((cm > 0) * 255).astype(np.uint8)
    person = cv2.morphologyEx(person, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    person = cv2.resize(person, (W, H), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(person, (0, 0), max(1.0, W * 0.002))


HAIR_KINDS = ("pen_outline", "shutter_drag", "hair_tone", "line_screen", "torn_strip")


def hair_mask(d, im, size):
    """MediaPipe multiclass hair (category 1), cached per piece as hair.png."""
    hp = d / "hair.png"
    if not hp.exists():
        import cv2
        import mediapipe as mp
        small = im.convert("RGB").copy()
        small.thumbnail((1024, 1024))
        model = Path("~/openclaw-venv/mediapipe_models/selfie_multiclass.tflite").expanduser()
        with mp.tasks.vision.ImageSegmenter.create_from_options(mp.tasks.vision.ImageSegmenterOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                output_category_mask=True)) as seg:
            cm = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                      data=np.ascontiguousarray(np.asarray(small)))).category_mask
            cm = cm.numpy_view().squeeze().copy()   # copy before the segmenter closes (buffer is freed)
        Image.fromarray(((cm == 1) * 255).astype(np.uint8)).save(hp)
    return np.asarray(Image.open(hp).convert("L").resize(size), np.float32) / 255


def hands_mask(d, im, size):
    """MediaPipe hand landmarker → soft hands mask, cached per piece as hands.png."""
    hp = d / "hands.png"
    if not hp.exists():
        from masking import _import_body_segment
        small = im.convert("RGB").copy()
        small.thumbnail((1600, 1600))
        m = _import_body_segment().detect_hands_mask(np.ascontiguousarray(np.asarray(small)))
        Image.fromarray((m * 255).astype(np.uint8)).save(hp)
    return np.asarray(Image.open(hp).convert("L").resize(size), np.float32) / 255


def subject_mask(d, im, boost=False):
    """BiRefNet subject mask, cached. boost (base.mask_boost): union with BiRefNet on a
    brightened copy and a MediaPipe person mask — recovers hair/skin lost in a dark room."""
    mp = d / "mask.png"
    if not mp.exists():
        from masking import build_mask
        m, _ = build_mask(im, affect="subject", exclude="", output_dir=str(d), feather=0)
        m = np.asarray(m.convert("L").resize(im.size), np.uint8)
        if boost:
            mb, _ = build_mask(_lifted(im), affect="subject", exclude="", output_dir=str(d), feather=0)
            m = np.maximum(m, np.asarray(mb.convert("L").resize(im.size), np.uint8))
            m = np.maximum(m, _person_mask(im))
        Image.fromarray(m).save(mp)
    return Image.open(mp).convert("L")


def head_point(mask, sbox):
    x0, y0, x1, y1 = sbox
    band = mask[y0:y0 + max(2, (y1 - y0) // 6)]
    xs = np.nonzero(band > 0.5)[1]
    hx = xs.mean() if len(xs) else (x0 + x1) / 2
    return hx, y0 + (y1 - y0) * 0.1


def face_points(d, src_full):
    """Face landmarks on the full-res source, cached in face.json."""
    fp = d / "face.json"
    if not fp.exists():
        from face_align import landmarks
        pts = landmarks(np.asarray(src_full))
        fp.write_text(json.dumps({k: [float(v[0]), float(v[1])] for k, v in (pts or {}).items()}))
    return json.loads(fp.read_text())


def _ink(alpha):
    """How visible a layer is: share of the frame it really covers (alpha > 0.15),
    weighted by strength. < ~0.003 means toggling it changes next to nothing."""
    a = np.asarray(alpha, np.float32)[::4, ::4]
    return round(float((a > 0.15).mean() * min(1.0, float(np.percentile(a, 99.5)) * 2)), 4)


def face_mesh(d, src_full):
    """468-point face mesh on the full-res source, cached in face_mesh.json ([] = none)."""
    fp = d / "face_mesh.json"
    if not fp.exists():
        from face_align import mesh
        im = src_full.convert("RGB")
        m = mesh(np.asarray(im))
        for edge in (1200, 1000, 700, 1400):   # the detector is scale-sensitive: try a few sizes
            if m is not None:
                break
            k = edge / max(im.size)
            m = mesh(np.asarray(im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS)))
            m = None if m is None else m / k
        if m is None:                            # face fills the frame: give it room (pad)
            pw, ph = im.width // 2, im.height // 2
            pad = Image.new("RGB", (im.width + 2 * pw, im.height + 2 * ph), (128, 128, 128))
            pad.paste(im, (pw, ph))
            k = 1200 / max(pad.size)
            m = mesh(np.asarray(pad.resize((int(pad.width * k), int(pad.height * k)), Image.LANCZOS)))
            m = None if m is None else m / k - [pw, ph]
        fp.write_text(json.dumps([] if m is None else m.round(1).tolist()))
    return json.loads(fp.read_text())


def eye_protect(pts, W, H, scale, feather=0.5):
    """Soft band over both eyes. House rule: nothing ever covers her eyes.
    feather (base.eye_feather): fade width — 0.5 is a tight band; 3+ lets the eyes
    surface softly through heavy effects (a hard window reads as a 'punched' slit)."""
    if not pts or "eye_l" not in pts or "eye_r" not in pts:
        return np.zeros((H, W), np.float32)
    (lx, ly), (rx, ry) = [(v[0] * scale, v[1] * scale) for v in (pts["eye_l"], pts["eye_r"])]
    cx, cy = (lx + rx) / 2, (ly + ry) / 2
    dist = math.hypot(rx - lx, ry - ly)
    ang = math.atan2(ry - ly, rx - lx)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx - cx) * math.cos(ang) + (yy - cy) * math.sin(ang)
    v = -(xx - cx) * math.sin(ang) + (yy - cy) * math.cos(ang)
    f = max(0.05, float(feather))
    tall = 0.2 * (1 + 0.6 * max(0.0, f - 0.5))          # a wide feather grows the band vertically too
    r = np.sqrt((u / (dist * 1.1)) ** 2 + (v / (dist * tall)) ** 2)   # eyes are short: keep the band tight
    t = np.clip((1 + f - r) / f, 0, 1)
    return (t * t * (3 - 2 * t)).astype(np.float32)          # smoothstep: no visible rim


def clean_plate(rgb, mask, s, d=None):
    """Background plate: the subject's hole (mask dilated ~2%) inpainted on fal (Bria eraser via
    bg_from_stylized.lama), so she can be moved / switched off and real background sits behind her.
    Cached per piece as plate.png (keyed on the mask); cv2 Telea only if LaMa fails."""
    import cv2
    H, W = mask.shape
    hole = cv2.dilate((mask > 0.3).astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (max(3, int(0.04 * s)) | 1,) * 2))
    cache = Path(d) / "plate.png" if d else None
    mk = Path(d) / "mask.png" if d else None
    if cache and cache.exists() and (not mk.exists() or cache.stat().st_mtime >= mk.stat().st_mtime):
        fill = np.asarray(Image.open(cache).convert("RGB").resize((W, H), Image.LANCZOS), np.float32) / 255
    else:
        src = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        try:
            from bg_from_stylized import lama
            fill_im = lama(src, Image.fromarray(hole * 255))
        except Exception as e:
            print(f"  plate: inpaint failed ({e}) — cv2 fallback")
            k = min(1.0, 1024 / max(H, W))
            sm = cv2.resize(np.asarray(src), (max(1, int(W * k)), max(1, int(H * k))), interpolation=cv2.INTER_AREA)
            hs = cv2.resize(hole, (sm.shape[1], sm.shape[0]), interpolation=cv2.INTER_NEAREST)
            fill_im = Image.fromarray(cv2.inpaint(sm, hs, max(3, int(0.02 * s * k)), cv2.INPAINT_TELEA)).resize((W, H), Image.LANCZOS)
        if cache:
            fill_im.save(cache)
        fill = np.asarray(fill_im, np.float32) / 255
    a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), max(1.0, 0.006 * s))[..., None]
    return rgb * (1 - a) + fill * a


def palette_shift(rgb, src, dst):
    """Repaint a colour picture from palette `src` to palette `dst` ({role: hex}): every pixel
    takes the colour shift of the source-palette colours it is closest to (LAB, soft weights),
    so shading, texture and edges stay while the colour scheme changes. Used by 'plate'
    (forensic) pieces, whose colours live in the picture and not in the layers."""
    import cv2
    pairs, seen = [], set()
    for r in src:
        if r in dst and src[r].lower() not in seen and r not in ("ghost", "skin"):   # those two are mixes
            seen.add(src[r].lower()); pairs.append((src[r], dst[r]))
    if not pairs or all(a.lower() == b.lower() for a, b in pairs):
        return rgb
    to = lambda h: cv2.cvtColor(wl.hex_rgb(h).reshape(1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB)[0, 0]
    A, B = np.array([to(a) for a, _ in pairs]), np.array([to(b) for _, b in pairs])
    lab = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    px = lab.reshape(-1, 3)
    w = np.stack([np.exp(-(((px - a) * (0.6, 1, 1)) ** 2).sum(1) / (2 * 14.0 ** 2)) + 1e-6 /
                  (1 + ((px - a) ** 2).sum(1)) for a in A], 1).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    out = px + w @ (B - A).astype(np.float32)
    out = cv2.cvtColor(out.reshape(lab.shape).astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(out, 0, 1).astype(np.float32)


def focus_map(mask, s):
    """1 on/near the figure, falling off into the margins — decorations pile up
    behind her and the edges of the paper stay quiet (as in the refs)."""
    out = distance_transform_edt(mask < 0.5)
    return np.exp(-(out / (s * 0.22)) ** 2).astype(np.float32)


def edge_dissolve(mask, amt, s, rng, keep_layout=False):
    """keep_layout: a piece built WITH the dissolve drew its noise from the shared rng, so
    every later layer's placement depends on it. Turning the effect off must still draw
    the same noise, or the whole layout reshuffles (base.edge_keep_layout)."""
    if amt <= 0:
        if keep_layout:
            wl.fbm(mask.shape, rng, s * 0.006, 3)
        return mask
    inside = distance_transform_edt(mask > 0.5)
    band = s * 0.035 * amt
    n = wl.fbm(mask.shape, rng, s * 0.006, 3)
    t = np.clip(inside / max(1, band), 0, 1)
    keep = np.clip(t * 1.6 - 0.3 + 0.6 * n * (1 - t), 0, 1)   # noise only in the edge band
    keep[t >= 1] = 1
    return (mask * keep).astype(np.float32)


def parse_boxes(v):
    """'x0,y0,x1,y1;x0,y0,x1,y1' or [[..],[..]] or [..] (normalized 0-1) -> list of boxes."""
    if v in (None, "", [], "none"):
        return []
    if isinstance(v, str):
        v = [[float(t) for t in b.split(",")] for b in v.split(";") if b.strip()]
    if v and not isinstance(v[0], (list, tuple)):
        v = [v]
    return [tuple(float(t) for t in b[:4]) for b in v if len(b) >= 4]


def box_mask(boxes, W, H, s):
    m = np.zeros((H, W), np.float32)
    for x0, y0, x1, y1 in boxes:
        m[int(min(y0, y1) * H):int(max(y0, y1) * H), int(min(x0, x1) * W):int(max(x0, x1) * W)] = 1
    return gaussian_filter(m, s * 0.012) if boxes else m


def apply_boxes(L, lay, W, H, s):
    """params.include: the layer only shows inside these boxes; params.exclude: never inside
    them. Soft-edged. This is THE way to keep a layer off part of the picture."""
    p = L.get("params", {})
    inc, exc = parse_boxes(p.get("include")), parse_boxes(p.get("exclude"))
    if inc:
        lay.alpha = lay.alpha * box_mask(inc, W, H, s)
    if exc:
        lay.alpha = lay.alpha * (1 - box_mask(exc, W, H, s))
    return lay


def composite(dst, L):
    a = L.alpha[..., None]
    if L.blend == "multiply":
        return dst * (1 - a) + dst * L.rgb * a
    if L.blend == "screen":
        return dst * (1 - a) + (1 - (1 - dst) * (1 - L.rgb)) * a
    return dst * (1 - a) + L.rgb * a


def build(d, P, full=False, all_layers=False, only=None, only_seeds=None, preview_size=None):
    """Returns (final HxWx3 float, stack) at preview or full res.
    stack: bottom→top list of dicts {id, z, enabled, layer} — paper, under…, subject, over…, finish.
    all_layers: also generate disabled layers (not composited) so a client can toggle them.
    only: id of one layer — returns (None, [that entry]) without compositing (variants)."""
    src = Image.open(d / "source.jpg").convert("RGB")
    mask_im = subject_mask(d, src, boost=bool(P["base"].get("mask_boost")))
    src_full_size = src.size
    face = face_points(d, src) if P["base"].get("protect_eyes", True) else {}
    if not full:
        src.thumbnail((preview_size or PREVIEW,) * 2)
    W, H = src.size
    mask = np.asarray(mask_im.resize((W, H)), np.float32) / 255
    rgb = np.asarray(src, np.float32) / 255
    sc = float(P["base"].get("subject_scale", 1.0))
    ox, oy = 0, 0                 # where her scaled photo sits (for face landmarks)
    if sc < 0.999:   # shrink her inside the canvas (bottom-anchored) — BG is paper anyway
        import cv2
        w2, h2 = int(W * sc), int(H * sc)
        r2 = cv2.resize(rgb, (w2, h2), interpolation=cv2.INTER_AREA)
        m2 = cv2.resize(mask, (w2, h2), interpolation=cv2.INTER_AREA)
        rgb, mask = np.ones_like(rgb), np.zeros_like(mask)
        x0 = (W - w2) // 2 + int(float(P["base"].get("subject_dx", 0)) * W)
        rgb[H - h2:, x0:x0 + w2], mask[H - h2:, x0:x0 + w2] = r2, m2
        ox, oy = x0, H - h2
    s = min(W, H)
    rng0 = np.random.default_rng(P["seed"])
    # Named palettes (recipe["palettes"] = {name: {role: "#hex"}}), picked with
    # base.palette_name: any param written as "$role" resolves to the active palette,
    # so one recipe can be rendered in several colour schemes.
    pal_sets = P.get("palettes") or {}
    pal_name = P["base"].get("palette_name") or next(iter(pal_sets), None)
    if pal_name not in pal_sets:              # unknown name: the recipe's first palette, not a crash
        pal_name = next(iter(pal_sets), None)
    roles = dict(pal_sets.get(pal_name, {}) if pal_name else {})
    # fallbacks from the piece's plain colour list: $pal0..$palN, $dark / $light (by luminance),
    # $ink = darkest when no named palette defines it -> "colour from the palette" works everywhere
    _pl = [c for c in (P.get("palette") or []) if isinstance(c, str) and c.startswith("#") and len(c) == 7]
    if _pl:
        _lum = lambda c: 0.3 * int(c[1:3], 16) + 0.59 * int(c[3:5], 16) + 0.11 * int(c[5:7], 16)
        _srt = sorted(_pl, key=_lum)
        for i, c in enumerate(_pl):
            roles.setdefault(f"pal{i}", c)
        roles.setdefault("dark", _srt[0]); roles.setdefault("light", _srt[-1]); roles.setdefault("ink", _srt[0])

    def _res(v):
        if isinstance(v, str) and "$" in v:
            return ",".join(roles.get(x.strip()[1:], x.strip()) if x.strip().startswith("$") else x
                            for x in v.split(","))
        if isinstance(v, dict):
            return {k: _res(x) for k, x in v.items()}
        if isinstance(v, list):
            return [_res(x) for x in v]
        return v
    base, bgc = _res(dict(P["base"])), _res(dict(P["background"]))
    # 'plate' pieces: the colours are in the picture itself -> another palette repaints the
    # picture (and any layer colour written as a literal hex) instead of only the $role layers
    shift = None
    if bgc.get("mode") == "plate" and pal_sets and pal_name != next(iter(pal_sets)):
        shift = (pal_sets[next(iter(pal_sets))], pal_sets[pal_name])
    # base.gradient ("$ink,$mid,$key"): with any palette other than the recipe's first one,
    # things painted from fixed images (palette_ref, an AI backdrop) are repainted through it,
    # so the WHOLE picture follows the palette, not just the procedural layers
    first = next(iter(pal_sets), None)
    repaint = base.get("gradient") if (pal_name and pal_name != first) else None
    lum = bw(rgb, base, mask) if base.get("bw", True) else None
    look = base.get("look", "paper")     # paper: she is printed on paper | photo: dark photograph
    photo_t = None
    if look == "photo":
        lu = lum if lum is not None else rgb.mean(2)
        pal = P.get("palette") or []
        lo_c, hi_c = (str(base.get("duotone") or "").split(",") + ["", ""])[:2]
        lo = wl.hex_rgb(lo_c or (pal[0] if pal else "#0a0a12"))
        hi = wl.hex_rgb(hi_c or "#dfe1e8")
        photo_t = (lo + (hi - lo) * lu[..., None]).astype(np.float32)
        post = base.get("posterize")    # "#dark,#..,#light": flat colour patches by tone
        if post:
            import cv2
            cols = np.array([wl.hex_rgb(c.strip()) for c in str(post).split(",") if c.strip()], np.float32)
            lu2 = bw(rgb, base, mask)
            lu8 = (lu2 * 255).astype(np.uint8)
            for _ in range(2):
                lu8 = cv2.bilateralFilter(lu8, 0, 25, max(3, 0.005 * min(W, H)))
            idx = np.clip((lu8 / 255.0 * len(cols)).astype(int), 0, len(cols) - 1)
            sw = float(base.get("posterize_swap", 0.3))     # some patches take the next colour
            if sw > 0:
                n = wl.fbm((H, W), np.random.default_rng(P["seed"] + 5), 0.08 * min(W, H), 2)
                idx = np.where((n > 1.0 - 1.6 * sw) & (idx > 0), (idx + 1) % len(cols), idx)
                idx = np.where(idx == 0, 0, np.maximum(idx, 1))
            photo_t = cols[idx]
        pref = base.get("palette_ref")
        if repaint:      # another palette picked: her colours come from the palette's gradient
            g = wl.gradient_map(bw(rgb, base, mask), repaint)
            if g is not None:
                photo_t, pref = g, None
        if pref:     # colour by the ref's own luminance->colour gradient (not a flat 2-stop duotone)
            import face_align as FA
            lu2 = bw(rgb, base, mask)
            lut = FA.palette_lut(np.asarray(Image.open(os.path.expanduser(pref)).convert("RGB")))
            photo_t = (FA.apply_palette(np.repeat(lu2[..., None] * 255, 3, 2), lut) / 255).astype(np.float32)
        soft = float(base.get("soften", 0)) * min(W, H)     # refs are never tack-sharp
        if soft > 0:
            from scipy.ndimage import gaussian_filter as _gf
            photo_t = _gf(photo_t, (soft, soft, 0))

    ys, xs = np.nonzero(mask > 0.5)
    sbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else (0, 0, W, H)
    focus = focus_map(mask, s)
    ctx_args = dict(W=W, H=H, sbox=sbox, piece_dir=str(d), head=head_point(mask, sbox), mask=mask,
                    lum=lum if lum is not None else rgb.mean(2), palette=P.get("palette", []),
                    focus=focus, photo=photo_t,
                    face={k: (ox + v[0] * W / src_full_size[0] * min(sc, 1.0),
                              oy + v[1] * W / src_full_size[0] * min(sc, 1.0))
                          for k, v in face.items()} if face else None)
    if sc >= 0.999 and any(L.get("kind") in HAIR_KINDS and L.get("enabled", True)
                           for L in P["layers"]):
        ctx_args["hair"] = hair_mask(d, src, (W, H))
        if any(L.get("kind") == "shutter_drag" and "hands" in (L.get("params") or {}) for L in P["layers"]):
            ctx_args["hands"] = hands_mask(d, src, (W, H))
        fm = face_mesh(d, Image.open(d / "source.jpg"))
        if fm:
            k = W / src_full_size[0]
            ctx_args["mesh"] = np.array(fm, np.float32) * k
    # (face landmarks follow her when subject_scale shrinks/moves her)
    # eyes are protected at any subject_scale: use the landmarks already moved with her
    protect = eye_protect(ctx_args["face"], W, H, 1.0, float(base.get("eye_feather", 0.5))) if ctx_args.get("face") else np.zeros((H, W), np.float32)
    quiet = float(P["base"].get("margin_quiet", 0.7))

    paper = wl.hex_rgb(bgc.get("color", "#f1eee8"))
    out = np.empty((H, W, 3), np.float32)
    out[:] = paper
    # paper unevenness: very soft noise, so made at 1/16 size and scaled up (full-size blur
    # of a ~300 px sigma was 1.5 s of every render)
    import cv2
    lo = wl.fbm((max(8, H // 16), max(8, W // 16)), rng0, s * 0.15 / 16, 3)
    tone = 1 + 0.025 * cv2.resize(lo, (W, H), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:H, 0:W]
    vig = 1 - 0.12 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / 2
    out *= (tone * vig)[..., None]
    # bottom of the stack: "paper" (a blank sheet, always there) + "background" (the picture's own
    # background, if this piece has one): background.enabled / .blur / .opacity / .brightness
    bg = None
    if bgc.get("mode") == "keep":
        bg = rgb.copy()
    elif bgc.get("mode") == "plate":      # the photo's own BG with her painted out (forensic recipes)
        bg = clean_plate(rgb, mask, s, d)
        if shift:
            bg = palette_shift(bg, *shift)
    own = photo_t is not None and bgc.get("mode") != "flat"     # her own BG, defocused + darkened
    if own:
        bg = photo_t
    bg_blur = float(bgc.get("blur", 0.02 if own else 0))
    bg_br = float(bgc.get("brightness", 0.55 if own else 1.0))
    if not own and bgc.get("mode") == "keep":      # blur/brightness never applied here: keep old pieces identical
        bg_blur, bg_br = float(bgc.get("bg_blur", 0)), 1.0
    paper_layer = wl.Layer(out.copy(), np.ones((H, W), np.float32))
    stack = [{"id": "paper", "z": "base", "enabled": True, "layer": paper_layer}]
    if bg is not None:
        ctx_args["plate"] = np.asarray(bg, np.float32)      # story backgrounds copy its mess, row on or off
        if bg_blur > 0:                            # edges mirrored, so the frame never darkens
            from scipy.ndimage import gaussian_filter as _gf
            bg = _gf(bg, (bg_blur * s, bg_blur * s, 0))
        bg = bg * bg_br
        lift = float(bgc.get("lift", 0)) if own else 0.0          # toward white: high-key milky backgrounds
        if lift > 0:
            bg = 1 - (1 - np.clip(bg, 0, 1)) * (1 - lift)
        op = float(bgc.get("opacity", 1.0))
        bg_on = bgc.get("enabled", True) not in (False, "false", 0, "0")
        bl = wl.Layer(bg.astype(np.float32), np.full((H, W), op, np.float32))
        if bg_on:
            out = composite(out, bl)
        stack.append({"id": "background", "z": "base", "enabled": bg_on, "layer": bl,
                      "params": {"opacity": op, "blur": bg_blur, "brightness": bg_br}})

    # per-layer cache (preview only): a slider move re-generates just that layer — the
    # others come back from disk. Key = the layer + everything global it can see + code.
    cdir = LAYER_CACHE / d.name
    glob_key = json.dumps({k: v for k, v in P.items() if k not in ("layers", "decisions", "themes", "wildness", "background")},
                          sort_keys=True, default=str) + \
        "".join(str(Path(f).stat().st_mtime_ns) for f in (wl.__file__, wl.bg_contrast.__file__, __file__, d / "source.jpg")) + \
        str((W, H, bool(face), (d / "mask.png").stat().st_mtime_ns if (d / "mask.png").exists() else 0))

    def layer_key(L):
        import hashlib
        below = ""
        if L.get("kind") in wl.bg_contrast.SEES_PICTURE:     # made from what is under it
            below = json.dumps([bgc, [x for x in P["layers"] if x.get("enabled", True) and not x.get("removed")]],
                               sort_keys=True, default=str) if L.get("z") == "over" else \
                json.dumps([bgc, seen], sort_keys=True, default=str)
        return hashlib.sha1((glob_key + below + json.dumps(L, sort_keys=True, default=str)).encode()).hexdigest()[:16]

    # deconstruct drafts sometimes write words where generators want numbers
    # ("long", "wide, uneven", "large, 4-8% of width") — map them to a number.
    _NUM = {"spread": (0.06, 0.12, 0.25), "length": (0.06, 0.12, 0.22),
            "offset": (0.03, 0.06, 0.1), "ribs": (0.3, 0.6, 0.9)}

    def _numify(L):
        pr = dict(L.get("params") or {})
        for k, (lo, mid, hi) in _NUM.items():
            v = pr.get(k)
            if not isinstance(v, str):
                continue
            try:
                float(v)
                continue
            except ValueError:
                pass
            w = v.lower()
            pct = re.findall(r"(\d+(?:\.\d+)?)\s*%", w)
            if pct:
                pr[k] = float(pct[-1]) / 100
            elif any(x in w for x in ("small", "short", "tight", "fine", "few", "subtle")):
                pr[k] = lo
            elif any(x in w for x in ("large", "long", "wide", "big", "many", "dense", "far")):
                pr[k] = hi
            else:
                pr[k] = mid
        return {**L, "params": pr}

    def _run_raw(L):
        raw_c = (L.get("params") or {}).get("color")
        L = _numify(_res(L))
        if shift and isinstance(raw_c, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", raw_c.strip()):
            c = palette_shift(wl.hex_rgb(raw_c.strip()).reshape(1, 1, 3).astype(np.float32), *shift)[0, 0]
            L["params"]["color"] = "#" + "".join(f"{int(round(float(v) * 255)):02x}" for v in c)
        if repaint and L.get("kind") == "backdrop":
            L = dict(L, params=dict(L.get("params") or {}, recolor=repaint))
        g = wl.GENERATORS.get(L["kind"])
        if g is None:
            return None
        use_cache = not full and not only
        if use_cache:
            L_ = {k: v for k, v in L.items() if k not in ("enabled", "note", "variants", "riff", "theme")}
            L_["params"] = {k: v for k, v in (L_.get("params") or {}).items()
                            if k not in ("paint_mask", "paint_mask_v", "tf")}   # repaint / move ≠ regenerate
            key = layer_key(L_)
            fp = cdir / f"{key}.npz"
            if fp.exists():
                try:
                    z = np.load(fp)
                    lay = wl.Layer(z["rgb"].astype(np.float32), z["alpha"].astype(np.float32),
                                   blend=str(z["blend"]), clip=str(z["clip"]) or None)
                    lay._key = key
                    if "geom" in z.files:
                        lay.geom = json.loads(str(z["geom"]))
                    fp.touch()                       # recently used: survives the prune
                    return lay
                except Exception:
                    pass
        try:
            sd = int(L.get("seed") if L.get("seed") not in (None, "", "null", "None") else 1)
        except (TypeError, ValueError):
            sd = 1
        ctx = wl.Ctx(rng=np.random.default_rng(sd), **ctx_args)
        if L["kind"] in wl.bg_contrast.SEES_PICTURE:
            ctx.pic = out
        lay = g(L, ctx)
        if use_cache and lay is not None:
            try:
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = cdir / f".{key}.tmp.npz"
                np.savez(tmp, rgb=lay.rgb.astype(np.float16), alpha=lay.alpha.astype(np.float16),
                         blend=lay.blend, clip=lay.clip or "",
                         geom=json.dumps(getattr(lay, "geom", None)))
                os.replace(tmp, fp)
                lay._key = key
            except OSError:
                pass                                 # no cache: still renders, just slower
        return lay

    live = [L for L in P["layers"] if L.get("enabled", True) and not L.get("removed")]
    gen_set = P["layers"] if (all_layers or only) else live
    if only:
        gen_set = [L for L in P["layers"] if L["id"] == only]
        if only_seeds:     # several variants of one layer in one pass (ctx built once)
            gen_set = [{**gen_set[0], "seed": sd, "enabled": True} for sd in only_seeds]

    seen = []                      # enabled layers composited so far (what the next one sees)

    def emit(L, lay):
        nonlocal out
        if L.get("enabled", True) and not L.get("removed"):
            seen.append({k: v for k, v in L.items() if k not in ("note", "variants")})
        key = getattr(lay, "_key", None)
        geom = getattr(lay, "geom", None)
        raw_a = getattr(lay, "_raw_alpha", None)
        pre = getattr(lay, "_pre", None)
        lay = apply_boxes(L, lay, W, H, s)
        raw = apply_boxes(L, wl.Layer(lay.rgb, raw_a, blend=lay.blend, clip=lay.clip), W, H, s) \
            if raw_a is not None else None
        pmv = (L.get("params") or {}).get("paint_mask_v")
        if key and raw_a is not None and pmv:
            key = f"{key}-m{pmv}"                     # new mask → the browser fetches the new PNG
        tfv = _tf((L.get("params") or {}).get("tf"))
        if key and tfv:
            key = f"{key}-t{zlib.crc32(str(tfv).encode()):08x}"      # moved → new PNG
        on = L.get("enabled", True) and not L.get("removed")
        if on and not only:
            out = composite(out, lay)
        stack.append({"id": L["id"], "z": L["z"], "enabled": on, "layer": lay, "seed": L.get("seed"),
                      "key": key, "raw": raw, "geom": geom, "pre": pre})

    # under-layers aim for the ring just OUTSIDE her silhouette (inside, she hides them)
    ctx_args["focus"] = focus * (1 - 0.85 * (mask > 0.5))
    # params.opacity is (in nearly every generator) a plain final alpha multiplier: generate at
    # full strength once (cached), scale here — a visibility change costs no regeneration, and
    # the browser previews it exactly by the same ratio.
    OPACITY_INSIDE = {"ghost", "grain", "scratches"}

    def _run_raw_op(L):
        op = (L.get("params") or {}).get("opacity")
        try:
            op = float(op)
        except (TypeError, ValueError):
            op = None
        if op is None or L.get("kind") in OPACITY_INSIDE:
            return _run_raw(L)
        lay = _run_raw({**L, "params": {**L["params"], "opacity": 1.0}})
        if lay is None:
            return None
        k, g0 = getattr(lay, "_key", None), getattr(lay, "geom", None)
        out = wl.Layer(lay.rgb, np.clip(lay.alpha * op, 0, 1), blend=lay.blend, clip=lay.clip)
        out.geom = g0
        out._key = f"{k}-o{op:g}" if k else None
        return out

    def run(L):
        """Generate a layer, then clip it to a hand-painted mask if it has one
        (params.paint_mask = masks/<id>.png, painted in the piece screen)."""
        lay = _run_raw_op(L)
        _run_raw._k = getattr(lay, "_key", None)
        tf = _tf((L.get("params") or {}).get("tf"))
        if lay is not None and tf:          # moved / scaled / rotated on the piece screen
            import cv2
            g0, k0 = getattr(lay, "geom", None), getattr(lay, "_key", None)
            M = cv2.getRotationMatrix2D((W / 2, H / 2), -tf[2], tf[3])
            M[:, 2] += (tf[0] * W, tf[1] * H)
            pre = lay
            warp = lambda a: cv2.warpAffine(np.ascontiguousarray(a, np.float32), M, (W, H),
                                            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            lay = wl.Layer(warp(lay.rgb), np.clip(warp(lay.alpha), 0, 1), blend=lay.blend, clip=lay.clip)
            lay.geom, lay._key, lay._pre = g0, k0, pre     # _pre: the untransformed layer, for the UI
            _run_raw._k = k0
        pm = (L.get("params") or {}).get("paint_mask")
        if lay is not None and pm and (d / pm).exists():
            from scipy.ndimage import gaussian_filter as _gf
            m = np.asarray(Image.open(d / pm).convert("L").resize((W, H), Image.BILINEAR), np.float32) / 255
            raw = lay.alpha
            g0 = getattr(lay, "geom", None)
            pre0 = getattr(lay, "_pre", None)          # read BEFORE replacing lay (was always None)
            lay = wl.Layer(lay.rgb, raw * _gf(m, 0.0015 * s), blend=lay.blend, clip=lay.clip)
            lay.geom = g0
            lay._key = getattr(_run_raw, "_k", None)
            lay._pre = pre0
            lay._raw_alpha = raw            # the unmasked layer: the browser previews repaints live
        return lay

    for L in [x for x in gen_set if x["z"] == "under"]:
        lay = run(L)
        if lay is not None:
            if L["kind"] not in ("backdrop", "spike_burst", "drop_shadow", "wash") and L["kind"] not in wl.bg_contrast.KINDS \
                    and not (L.get("params", {}).get("at") or "x" in L.get("params", {})):     # a full background must not fade at the margins
                lay.alpha = lay.alpha * (1 - quiet + quiet * focus)
            emit(L, lay)

    # subject: B&W, highlights fall to paper (multiply onto paper colour), ragged edge
    m = edge_dissolve(mask, float(base.get("edge_dissolve", 0)), s, rng0,
                      keep_layout=bool(base.get("edge_keep_layout", False)))
    subj_rgb = photo_t if photo_t is not None else (lum[..., None] * paper) if lum is not None else rgb
    if shift and subj_rgb is rgb:
        subj_rgb = palette_shift(rgb, *shift)
    cut = next((L for L in live if L["kind"] == "subject_cut"), None)
    if cut is not None:
        subj_rgb, m = slice_subject(subj_rgb, m, sbox, np.random.default_rng(int(cut.get("seed", 1))), s)
    subj = wl.Layer(subj_rgb.astype(np.float32), m)
    if not only:
        out = composite(out, subj)
        stack.append({"id": "subject", "z": "subject", "enabled": True, "layer": subj})

    if only and any(x["kind"] in wl.bg_contrast.SEES_PICTURE for x in gen_set):
        out = composite(out, subj)      # a single-layer preview skips the stack; her_* layers still need her
    ctx_args["focus"] = focus
    for L in [x for x in gen_set if x["z"] == "over"]:
        lay = run(L)
        if lay is not None:
            fade = 1.0 if L["kind"] in ("dot_rows", "micro_text", "print", "torn_strip", "her_tone", "her_pattern") or L.get("params", {}).get("at") \
                or "x" in L.get("params", {}) else \
                (1 - quiet * 0.5 + quiet * 0.5 * focus)
            # a pen drawing of her eyes doesn't cover them — it's exempt from the guard
            lay.alpha = lay.alpha * (1 if L["kind"] in ("pen_outline", "subject_fill", "torn_strip", "her_tone") else (1 - protect)) * fade
            emit(L, lay)
    if only:
        return None, stack
    before_finish = out.copy()

    # finish: grain + scratches (the 'grain' layer kind, else base.grain)
    gl = next((L for L in live if L["kind"] in ("grain", "scratches")), None)
    g_amt = float(base.get("grain", 0.06))
    if gl is not None:
        g_amt = max(g_amt, float(gl["params"].get("opacity", 0.25)) * 0.3)
    if base.get("finish_grain") not in (None, ""):      # the slider in /compose
        g_amt = float(base["finish_grain"])
    if g_amt > 0:
        grain = rng0.standard_normal((H, W)).astype(np.float32) * g_amt * 0.5
        out = out + grain[..., None] * (0.4 + 0.6 * (1 - out.mean(2, keepdims=True)))
    gl = next((L for L in live if L["kind"] == "scratches"), None)   # grain alone draws no lines
    if gl is not None:
        import cv2
        sc = np.zeros((H, W), np.float32)
        r = np.random.default_rng(int(gl.get("seed", 7)))
        for _ in range(int(25 * float(gl["params"].get("coverage", 1.0)))):
            x = r.uniform(0, W)
            cv2.line(sc, (int(x), int(r.uniform(0, H))), (int(x + r.normal(0, s * 0.03)),
                     int(r.uniform(0, H))), float(r.choice([-1, 1])), 1, cv2.LINE_AA)
        out = out + sc[..., None] * 0.18
    # finish as an 'overlay' layer for client compositing: 0.5 grey = neutral
    delta = (out - before_finish).mean(2)
    fin = np.repeat(np.clip(0.5 + delta, 0, 1)[..., None], 3, 2).astype(np.float32)
    fin_on = base.get("finish", True) not in (False, "false", 0, "0")
    stack.append({"id": "finish", "z": "finish", "enabled": fin_on, "params": {"grain": round(g_amt, 3)},
                  "layer": wl.Layer(fin, np.ones((H, W), np.float32), blend="overlay")})
    return np.clip(out if fin_on else before_finish, 0, 1), stack


def slice_subject(rgb, m, sbox, rng, s):
    x0, y0, x1, y1 = sbox
    k = int(rng.integers(5, 10))
    edges = np.sort(rng.uniform(x0, x1, k - 1)).astype(int)
    xs = [x0, *edges, x1]
    o_rgb, o_m = rgb.copy(), np.zeros_like(m)
    for a, b in zip(xs, xs[1:]):
        dy = int(rng.normal(0, s * 0.012))
        o_rgb[:, a:b] = np.roll(rgb[:, a:b], dy, 0)
        o_m[:, a:b] = np.roll(m[:, a:b], dy, 0)
        o_m[:, b - 1:b + 1] *= 0.2          # hairline seam
    o_m[:, :x0] = m[:, :x0]
    o_m[:, x1:] = m[:, x1:]
    return o_rgb, o_m


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


def psd_path(d, P):
    """<original photo>__<recipe>.psd — named after what it is, not 'piece'."""
    return d / f"{Path(P['photo']).stem}__{P['recipe']}.psd"


def save_rgba(path, L):
    rgba = np.dstack([L.rgb, L.alpha])
    Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA").save(path)


def render(d, P, full=False, event="render", **meta):
    t = time.time()
    final, stack = build(d, P, full, all_layers=not full)
    img = to_img(final)
    img.save(d / ("final_full.jpg" if full else "final.jpg"), quality=93)
    if not full:
        ld = d / "layers"
        ld.mkdir(exist_ok=True)
        byid = {L["id"]: L for L in P["layers"]}
        entries, written = [], set()
        try:
            prev = {x["file"]: x.get("v") for x in json.loads((ld / "manifest.json").read_text())["layers"]}
        except (OSError, ValueError, KeyError):
            prev = {}
        for i, e in enumerate(stack):
            fn = f"{i:02d}_{e['id']}.png"
            v = e.get("key")
            # unchanged layer (same cache key, file there): keep the PNG — writes ~20 PNGs
            # to the 9p share otherwise, and the browser re-downloads only what changed
            if not (v and prev.get(fn) == v and (ld / fn).exists()):
                tmp = ld / f".{fn}.{os.getpid()}.tmp.png"      # per process: two renders can't collide
                save_rgba(tmp, e["layer"])
                os.replace(tmp, ld / fn)                  # atomic: readers never see a gap
            written.add(fn)
            rawrel = None
            if e.get("raw") is not None:
                (ld / "raw").mkdir(exist_ok=True)
                rawrel = f"raw/{fn}"
                if not (v and prev.get(fn) == v and (ld / rawrel).exists()):
                    tmp = ld / f".raw_{fn}.{os.getpid()}.tmp.png"
                    save_rgba(tmp, e["raw"])
                    os.replace(tmp, ld / rawrel)
            prerel = None
            if e.get("pre") is not None:            # the untransformed layer (transform handles)
                (ld / "pre").mkdir(exist_ok=True)
                prerel = f"pre/{fn}"
                base_v = (v or "").split("-t")[0]
                if not (base_v and (ld / prerel).exists() and prev.get(fn, "").split("-t")[0] == base_v):
                    tmp = ld / f".pre_{fn}.{os.getpid()}.tmp.png"
                    save_rgba(tmp, e["pre"])
                    os.replace(tmp, ld / prerel)
            L = byid.get(e["id"], {})
            entries.append({"id": e["id"], "file": fn, "kind": L.get("kind", e["id"]),
                            "z": e["z"], "enabled": bool(L.get("enabled", True)) if L else bool(e["enabled"]),
                            "removed": bool(L.get("removed")), "blend": e["layer"].blend,
                            "riff": bool(L.get("riff")), "note": L.get("note", ""),
                            "seed": L.get("seed"), "variants": L.get("variants", []),
                            "params": (L or {}).get("params", {}) or e.get("params", {}), "v": e.get("key"),
                            "ink": _ink(e["layer"].alpha), "raw": rawrel, "geom": e.get("geom"), "pre": prerel})
    if full:
        from psd_layers import write_psd
        W, H = img.size
        base = np.asarray(Image.open(d / "source.jpg").convert("RGB"))
        layers = [{"name": "photo (original)", "rgb": base, "mask": np.zeros((H, W), np.uint8)}]
        for e in stack:
            if not e["enabled"] or e["id"] == "finish":
                continue
            L = e["layer"]
            layers.append({"name": e["id"], "rgb": (np.clip(L.rgb, 0, 1) * 255).astype(np.uint8),
                           "mask": (np.clip(L.alpha, 0, 1) * 255).astype(np.uint8)})
        write_psd(str(psd_path(d, P)), layers, (W, H), np.asarray(img))
    n = hist(d, P, event, full=full, **meta)
    if not full:
        mf = d / "layers" / "manifest.json"
        tmp = mf.with_suffix(".tmp")
        tmp.write_text(json.dumps({"rev": n, "W": img.width, "H": img.height, "layers": entries},
                                  ensure_ascii=False))
        os.replace(tmp, mf)
        for f in (d / "layers").glob("*.png"):         # stale files only after the new manifest
            if f.name not in written:
                f.unlink()
    cdir = LAYER_CACHE / d.name
    if cdir.exists():                                  # keep the newest ~80 cached layers
        old = sorted(cdir.glob("*.npz"), key=lambda f: f.stat().st_mtime)[:-80]
        for f in old:
            f.unlink(missing_ok=True)
    img.save(d / "history" / f"{n:03d}.jpg", quality=88)
    (d / "history" / f"{n:03d}.json").write_text(json.dumps(P, ensure_ascii=False))
    print(f"rendered in {time.time() - t:.1f}s  (history #{n})")
    print(f"Final: {d / ('final_full.jpg' if full else 'final.jpg')}")
    return img


def cmd_render(a):
    d, P = load(a.piece)
    render(d, P, full=a.full, event="render-full" if a.full else "render")


def cmd_set(a):
    d, P = load(a.piece)
    changes = {}
    for kv in a.kv:
        k, v = kv.split("=", 1)
        apply_set(P, k, parse_val(v))
        changes[k] = parse_val(v)
    P["decisions"].append({"t": time.strftime("%F %T"), "set": changes, "note": a.note})
    save(d, P)
    if a.no_render:
        hist_event(d, "set", changes=changes, note=a.note)
        print("saved (no render)")
        return
    render(d, P, event="set", changes=changes, note=a.note)


def _tf(v):
    """params.tf 'dx,dy,rot,scale' -> list, or None when absent / identity."""
    t = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", str(v or ""))]
    return t if len(t) == 4 and t != [0.0, 0.0, 0.0, 1.0] else None


def _box(custom):
    """'x1,y1,x2,y2' (original-photo px) -> tuple of floats, or None."""
    try:
        b = [float(v) for v in str(custom).split(",")]
        return tuple(b) if len(b) == 4 and b[2] > b[0] and b[3] > b[1] else None
    except (TypeError, ValueError):
        return None


def zoom_box(photo, custom, factor):
    """The crop scaled about its centre by `factor` (>1 = zoom out), same aspect, kept inside
    the photo (shrunk to fit if it would not). No custom crop = start from the full frame."""
    with Image.open(photo) as im:
        W, H = im.size                   # smart-crop crops the un-rotated pixels
    b = _box(custom) or (0, 0, W, H)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = (b[2] - b[0]) * factor, (b[3] - b[1]) * factor
    k = min(1.0, W / w, H / h)
    w, h = w * k, h * k
    x0, y0 = min(max(0, cx - w / 2), W - w), min(max(0, cy - h / 2), H - h)
    return f"{int(x0)},{int(y0)},{int(x0 + w)},{int(y0 + h)}"


def cmd_recrop(a):
    """New crop for an existing piece (zoom out / reframe): new source, mask and face
    landmarks; every layer keeps its settings (positions are relative to the frame)."""
    d, P = load(a.piece)
    if a.boost:
        P["base"]["mask_boost"] = True
    old_box = _box(P.get("crop", {}).get("custom"))
    if old_box is None and not P.get("crop", {}).get("n"):    # uncropped: the full photo was the frame
        with Image.open(P["photo"]) as im:
            old_box = (0, 0, *im.size)
    if getattr(a, "zoom", None):              # zoom out (>1) / in (<1) around the current crop
        a.custom, a.crop = zoom_box(P["photo"], P.get("crop", {}).get("custom"), float(a.zoom)), None

    src = smart_crop(Path(P["photo"]), d, a.crop, a.custom)
    ImageOps.exif_transpose(Image.open(src)).convert("RGB").save(d / "source.jpg", quality=95)
    for f in ("mask.png", "mask_affect.png", "face.json", "face_mesh.json", "hair.png", "hands.png"):
        (d / f).unlink(missing_ok=True)
    for f in d.glob("under_*.jpg"):
        f.unlink(missing_ok=True)
    # a hand-placed tear is in the OLD frame's 0-1 coordinates: carry it into the new frame
    new_box = _box(a.custom)
    for L in P["layers"]:
        prm = L.get("params") or {}
        if L.get("kind") != "torn_strip":
            continue
        if prm.get("shape") and old_box and new_box:
            nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(prm["shape"]))]
            if len(nums) == 12:
                (ox0, oy0, ox1, oy1), (nx0, ny0, nx1, ny1) = old_box, new_box
                pts = [((x * (ox1 - ox0) + ox0 - nx0) / (nx1 - nx0), (y * (oy1 - oy0) + oy0 - ny0) / (ny1 - ny0))
                       for x, y in zip(nums[0::2], nums[1::2])]
                prm["shape"] = ";".join(f"{x:.4f},{y:.4f}" for x, y in pts)
        elif prm.get("shape"):
            prm["shape"] = ""
        if prm.get("under_tf") and old_box and new_box:
            t = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(prm["under_tf"]))]
            if len(t) == 4:
                k = (old_box[2] - old_box[0]) / (new_box[2] - new_box[0])
                prm["under_tf"] = f"{t[0] * k:.4f},{t[1] * k:.4f},{t[2]},{t[3]}"
    P["crop"] = {"n": a.crop, "custom": a.custom}
    P["decisions"].append({"t": time.strftime("%F %T"), "recrop": P["crop"],
                           "mask_boost": P["base"].get("mask_boost", False), "note": a.note})
    save(d, P)
    render(d, P, event="recrop", crop=P["crop"], note=a.note)


def cmd_add(a):
    """Add a NEW layer (its own row in the panel) instead of repurposing an existing one."""
    d, P = load(a.piece)
    if not re.match(r"^[a-z0-9_]+$", a.id):
        raise SystemExit("id: lowercase letters, digits, _")
    if any(L["id"] == a.id for L in P["layers"]):
        raise SystemExit(f"layer {a.id} already exists — use set")
    if a.kind not in wl.GENERATORS:
        # an unknown kind renders NOTHING and never reaches the panel (the agent once
        # 'added' kind=red_calligraphy and reported success)
        raise SystemExit(f"unknown kind '{a.kind}'. Kinds: {', '.join(sorted(wl.GENERATORS))}")
    L = {"id": a.id, "theme": a.theme, "kind": a.kind, "z": a.z, "region": a.region,
         "params": {}, "enabled": not a.off, "riff": True, "note": a.why,
         "seed": (int(P.get("seed", 1)) + 7919 * (len(P["layers"]) + 1)) % 100000}
    for kv in a.param or []:
        k, v = kv.split("=", 1)
        L["params"][k] = parse_val(v)
    idx = next((i + 1 for i, x in enumerate(P["layers"]) if x["id"] == a.after), None)
    if idx is None:   # end of its z group: right after the last layer with the same z
        same = [i for i, x in enumerate(P["layers"]) if x.get("z") == a.z]
        idx = same[-1] + 1 if same else len(P["layers"])
    P["layers"].insert(idx, L)
    P["decisions"].append({"t": time.strftime("%F %T"), "add": L, "note": a.why})
    save(d, P)
    if a.no_render:
        hist_event(d, "add", layer=a.id)
        print(f"added {a.id} (no render)")
        return
    render(d, P, event="add", layer=a.id, note=a.why)
    if L["enabled"]:       # a layer that draws nothing is a failed add, not a success
        mf = json.loads((d / "layers" / "manifest.json").read_text())
        e = next((x for x in mf["layers"] if x["id"] == a.id), None)
        al = np.asarray(Image.open(d / "layers" / e["file"]))[..., 3] if e else None
        if al is None or (al > 8).mean() < 0.0005:
            raise SystemExit(f"layer {a.id} was added but renders NOTHING visible "
                             f"(kind {a.kind} with these params). Fix params or kind; "
                             f"don't report it as done.")


def hist_event(d, event, **kw):
    """History line without an image (fast client-side edits; the next render snapshots)."""
    (d / "history").mkdir(exist_ok=True)
    with (d / "history" / "history.jsonl").open("a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, **kw},
                           ensure_ascii=False) + "\n")


def peek_layer(d, P, lid, sets=(), size=640):
    """One layer at low resolution with some params changed in memory only (piece.json
    untouched) — the piece screen's live slider preview. Returns a wl.Layer or None."""
    P = copy.deepcopy(P)
    for kv in sets:
        k, _, v = kv.partition("=")
        tgt, _, key = k.partition(".")
        try:
            v = json.loads(v)
        except ValueError:
            pass
        if tgt == "base":
            P["base"][key] = v
        else:
            for L in P["layers"]:
                if L["id"] == tgt:
                    L.setdefault("params", {})[key] = v
    _, stack = build(d, P, only=lid, preview_size=int(size))
    return stack[0]["layer"] if stack else None


def cmd_peek(a):
    d, P = load(a.piece)
    lay = peek_layer(d, P, a.layer, a.set or [], a.size)
    if lay is None:
        raise SystemExit("nothing to show")
    save_rgba(Path(a.out), lay)
    print(f"Peek: {a.out}")


def cmd_variant(a):
    """Render one layer with other seeds (default: 3 random) for side-by-side choosing;
    the active seed is unchanged. Prints a Variant:/Seed: pair per variant."""
    d, P = load(a.piece)
    L = next((x for x in P["layers"] if x["id"] == a.id), None)
    if L is None:
        raise SystemExit(f"no layer {a.id}")
    rng = np.random.default_rng()
    seeds = list(a.seed) if a.seed else [int(rng.integers(1, 99_999)) for _ in range(a.count)]
    vd = d / "layers" / "variants" / a.id
    vd.mkdir(parents=True, exist_ok=True)
    cur = L.get("seed")
    todo = seeds + ([cur] if cur is not None and not (vd / f"s{cur}.png").exists() else [])
    _, stack = build(d, P, only=a.id, only_seeds=todo)
    for e in stack:
        if e["id"] == a.id and e.get("seed") in todo:
            save_rgba(vd / f"s{e['seed']}.png", e["layer"])
    L.setdefault("variants", [])
    for sd in [cur] + seeds:
        if sd is not None and sd not in L["variants"]:
            L["variants"].append(sd)
    save(d, P)
    hist_event(d, "variant", id=a.id, seeds=seeds)
    mf = d / "layers" / "manifest.json"
    if mf.exists():
        m = json.loads(mf.read_text())
        for e in m["layers"]:
            if e["id"] == a.id:
                e["variants"] = L["variants"]
        mf.write_text(json.dumps(m, ensure_ascii=False))
    for sd in seeds:
        print(f"Variant: {vd / f's{sd}.png'}\nSeed: {sd}")


def cmd_order(a):
    """Full bottom→top order of content layers with 'subject' as the divider."""
    d, P = load(a.piece)
    ids = [x.strip() for x in a.ids.split(",") if x.strip()]
    if "subject" not in ids:
        raise SystemExit("order must include 'subject'")
    byid = {L["id"]: L for L in P["layers"]}
    unknown = [i for i in ids if i != "subject" and i not in byid]
    if unknown:
        raise SystemExit(f"unknown layers: {unknown}")
    cut = ids.index("subject")
    listed = []
    for i, lid in enumerate(ids):
        if lid == "subject":
            continue
        byid[lid]["z"] = "under" if i < cut else "over"
        listed.append(byid[lid])
    # listed layers fill their own old slots in the new order; unlisted ones (subject_cut,
    # grain — not drawn as separate layers) stay exactly where they were
    it = iter(listed)
    P["layers"] = [next(it) if L["id"] in byid and L["id"] in ids else L for L in P["layers"]]
    P["decisions"].append({"t": time.strftime("%F %T"), "order": ids})
    save(d, P)
    if a.no_render:
        hist_event(d, "order", order=ids)
        print("saved (no render)")
        return
    render(d, P, event="order", order=ids)


def make_savepoint(d, P, name, n=None, final=None, kind="manual"):
    """savepoints/<NN>_<slug>/{piece.json, final.jpg} + index.json. n=0 is the start."""
    import shutil
    sd = d / "savepoints"
    sd.mkdir(exist_ok=True)
    idx_f = sd / "index.json"
    idx = json.loads(idx_f.read_text()) if idx_f.exists() else []
    if n is None:
        n = max([e["n"] for e in idx] + [0]) + 1
    if any(e["n"] == n for e in idx):
        return None
    slug = re.sub(r"[^\w-]+", "-", name.lower()).strip("-")[:40] or "save"
    out = sd / f"{n:02d}_{slug}"
    out.mkdir(exist_ok=True)
    (out / "piece.json").write_text(json.dumps(P, indent=2, ensure_ascii=False))
    src = Path(final) if final else d / "final.jpg"
    if src.exists():
        shutil.copyfile(src, out / "final.jpg")
    idx.append({"n": n, "name": name, "t": time.strftime("%F %T"), "dir": out.name, "kind": kind})
    idx.sort(key=lambda e: e["n"])
    idx_f.write_text(json.dumps(idx, indent=2, ensure_ascii=False))
    hist_event(d, "savepoint", n=n, name=name, kind=kind)
    print(f"Savepoint {n}: {out}")
    return n


def ensure_start(d):
    """Savepoint 0 = the piece as first rendered (rebuilt from history/000 for old pieces)."""
    h0j, h0i = d / "history" / "000.json", d / "history" / "000.jpg"
    if h0j.exists():
        make_savepoint(d, json.loads(h0j.read_text()), "start", n=0, final=h0i, kind="start")


def cmd_save(a):
    d, P = load(a.piece)
    ensure_start(d)
    make_savepoint(d, P, a.name)


def cmd_fav(a):
    """Final: full-res render + PSD, copy into shared/favorites with a favorites.json
    entry (reconstruction = restore this savepoint + render --full)."""
    import shutil, subprocess as sp
    d, P = load(a.piece)
    ensure_start(d)
    render(d, P, full=True, event="fav")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{Path(P['photo']).stem}__{P['recipe']}__{stamp}"
    n = make_savepoint(d, P, a.name or f"fav {stamp}", kind="fav")
    fav_dir = Path("~/.openclaw/workspace/shared/favorites").expanduser()
    shutil.copyfile(d / "final_full.jpg", fav_dir / f"{name}.jpg")   # copyfile: 9p rejects copy2
    try:
        commit = sp.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                        capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    fj = fav_dir / "favorites.json"
    favs = json.loads(fj.read_text()) if fj.exists() else {"favorites": []}
    model = None
    try:
        model = Path(P["photo"]).resolve().relative_to(
            Path("~/.openclaw/workspace/_photos").expanduser().resolve()).parts[0]
    except ValueError:
        pass
    favs["favorites"].append({
        "file": f"{name}.jpg", "source": P["photo"], "model": model,
        "style": f"compose: {P['recipe']} (wildness {P.get('wildness')})",
        "tool": "layer_compose", "score": None, "git_commit": commit,
        "favorited_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": (f"cd ~/gitrep/manipulating-photos && ./scripts/workflows/layer_compose.py "
                    f"restore '{d}' --savepoint {n} && ./scripts/workflows/layer_compose.py "
                    f"render '{d}' --full"),
        "piece": str(d), "savepoint": n, "psd": str(psd_path(d, P)), "project": "photo-tools"})
    fj.write_text(json.dumps(favs, indent=2, ensure_ascii=False))
    print(f"Fav: {fav_dir / (name + '.jpg')}\nPSD: {psd_path(d, P)}")


def cmd_restore(a):
    d, _ = load(a.piece)
    idx = json.loads((d / "savepoints" / "index.json").read_text())
    e = next((x for x in idx if x["n"] == int(a.savepoint)), None)
    if e is None:
        raise SystemExit(f"no savepoint {a.savepoint}")
    P = json.loads((d / "savepoints" / e["dir"] / "piece.json").read_text())
    P["decisions"].append({"t": time.strftime("%F %T"), "restore": e["n"], "name": e["name"]})
    save(d, P)
    render(d, P, event="restore", savepoint=e["n"], name=e["name"])


# ---------------------------------------------------------------- choice sets
def cmd_to_recipe(a):
    """Fold a tuned piece back into its recipe, so the next photo (another pose from the
    set, another model) starts from the tuned state. Keeps base/background/palette and
    the layer stack in order; drops disabled riffs (they were never the recipe's);
    enabled riffs he kept become recipe layers. Per-photo seeds are not copied — each
    piece re-seeds from its own photo — except recipe-level params like backdrop bg_seed.
    The old recipe is kept as recipes/_history/<name>.vN.json."""
    d, P = load(a.piece)
    name = a.name or P["recipe"]
    rp = ROOT / "recipes" / f"{name}.json"
    old = json.loads(rp.read_text()) if rp.exists() else {"schema": 1, "name": name}
    if rp.exists():            # backup → recipes/_history/ (kept out of the wizard's list)
        hist = rp.parent / "_history"
        hist.mkdir(exist_ok=True)
        n = 1
        while (hist / f"{name}.v{n}.json").exists():
            n += 1
        (hist / f"{name}.v{n}.json").write_text(rp.read_text())
    layers = []
    for L in P["layers"]:
        if L.get("riff") and not L.get("enabled", True):
            continue
        if L.get("kind") == "backdrop" and L.get("params", {}).get("image"):
            continue        # this photo's own AI background — the recipe's ai_backdrop step makes one per piece
        L2 = {k: v for k, v in L.items() if k not in ("seed", "variants", "theme")}
        L2["riff"] = False
        if L2.get("kind") == "ink_smear":
            L2.get("params", {}).pop("brush_seed", None)
        layers.append(L2)
    new = dict(old, name=name, palette=P.get("palette", old.get("palette", [])),
               palettes={k: v for k, v in P.get("palettes", old.get("palettes", {})).items()
                         if not k.startswith("photo")},          # per-photo palettes stay per piece
               base={k: v for k, v in P["base"].items()},
               background=P["background"], layers=layers,
               tuned_from=P.get("photo"), tuned_at=time.strftime("%F %T"))
    rp.write_text(json.dumps(new, indent=2))
    import recipe_git
    recipe_git.mirror(name, msg=f"recipe {name}: saved from {d.name}")
    print(f"recipe {name}: {len(layers)} layers ({sum(L.get('enabled', True) for L in layers)} on) → {rp}")
    # Other pieces of this recipe: never change what they have — only offer the layers
    # they don't have yet, switched OFF, so he can turn them on when he goes back.
    for od in sorted(PIECES.iterdir()):
        pj = od / "piece.json"
        if od == d or not pj.exists():
            continue
        Q = json.loads(pj.read_text())
        if Q.get("recipe") != name:
            continue
        have = {L["id"] for L in Q["layers"]}
        added = []
        for k, L in enumerate(layers):
            if L["id"] in have:
                continue
            L2 = copy.deepcopy(L)
            L2.update(enabled=False, from_recipe=time.strftime("%F"),
                      seed=(int(Q.get("seed", 1)) + 7919 * (len(Q["layers"]) + 1)) % 100000)
            L2["note"] = ("[new in recipe, off] " + L2.get("note", "")).strip()
            # keep the recipe's stacking: insert after the nearest preceding layer it has
            prev = next((layers[j]["id"] for j in range(k - 1, -1, -1) if layers[j]["id"] in have), None)
            idx = next((i + 1 for i, x in enumerate(Q["layers"]) if x["id"] == prev), len(Q["layers"]))
            Q["layers"].insert(idx, L2)
            have.add(L2["id"])
            added.append(L2["id"])
        if added:
            Q.setdefault("decisions", []).append({"t": time.strftime("%F %T"),
                                                  "recipe_sync": {"added_off": added}})
            save(od, Q)
            print(f"  {od.name}: +{len(added)} off ({', '.join(added)})")


def cmd_options(a):
    d, P = load(a.piece)
    key, _, vals = a.vary.partition("=")
    # '|' separates options whenever a value itself has commas (lists, JSON, boxes);
    # splitting JSON on ',' produced fragment options that all rendered the same
    vals = [parse_val(v.strip()) for v in (vals.split("|") if "|" in vals else vals.split(","))]
    if key.endswith(".params") or any(isinstance(v, str) and v.lstrip().startswith("{") for v in vals):
        raise SystemExit("vary ONE param (e.g. stamp.center=A|B|C), not a whole params object")
    qd = d / "questions"
    qd.mkdir(exist_ok=True)
    qn = f"q{len(list(qd.glob('q*.json'))) + 1}"
    opts, tiles = [], []
    for letter, v in zip(LETTERS, vals):
        Q = copy.deepcopy(P)
        apply_set(Q, key, v)
        final, _ = build(d, Q)
        img = to_img(final)
        fp = qd / f"{qn}_{letter}.jpg"
        img.save(fp, quality=90)
        opts.append({"letter": letter, "value": v, "file": fp.name})
        tiles.append((letter, v, img))
        print(f"  {letter}: {key}={v}")
    sheet = choice_sheet(a.question, key, tiles)
    sheet.save(qd / f"{qn}_sheet.jpg", quality=88)
    q = {"id": qn, "question": a.question, "key": key, "options": opts,
         "status": "open", "t": time.strftime("%F %T")}
    (qd / f"{qn}.json").write_text(json.dumps(q, indent=2, ensure_ascii=False))
    n = hist(d, P, "question", question=a.question, key=key, values=vals, qid=qn)
    sheet.convert("RGB").save(d / "history" / f"{n:03d}.jpg", quality=85)
    print(f"Question {qn}: {a.question}")
    print(f"Final: {qd / f'{qn}_sheet.jpg'}")


def choice_sheet(question, key, tiles):
    th = 900
    ims = []
    for letter, v, im in tiles:
        im = im.copy()
        im.thumbnail((th, th))
        ims.append((letter, v, im))
    W = sum(i.width for *_, i in ims) + 20 * (len(ims) + 1)
    H = max(i.height for *_, i in ims) + 150
    sheet = Image.new("RGB", (W, H), (22, 22, 22))
    dr = ImageDraw.Draw(sheet)
    f1 = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    f2 = ImageFont.truetype(wl.FONTS["mono"], 22)
    dr.text((20, 18), question, fill=(240, 240, 240), font=f1)
    x = 20
    for letter, v, im in ims:
        sheet.paste(im, (x, 70))
        dr.rectangle([x, 70, x + 56, 120], fill=(230, 57, 70))
        dr.text((x + 16, 74), letter, fill=(0, 0, 0), font=f1)
        dr.text((x, 80 + im.height), f"{key.split('.')[-1]} = {v}", fill=(180, 180, 180), font=f2)
        x += im.width + 20
    return sheet


def cmd_pick(a):
    d, P = load(a.piece)
    qf = d / "questions" / f"{a.question}.json"
    q = json.loads(qf.read_text())
    opt = next(o for o in q["options"] if o["letter"] == a.choice.upper())
    apply_set(P, q["key"], opt["value"])
    q.update(status="answered", choice=opt["letter"], comment=a.comment)
    qf.write_text(json.dumps(q, indent=2, ensure_ascii=False))
    P["decisions"].append({"t": time.strftime("%F %T"), "question": q["question"],
                           "key": q["key"], "choice": opt["value"], "comment": a.comment})
    save(d, P)
    render(d, P, event="pick", qid=q["id"], key=q["key"], value=opt["value"], comment=a.comment)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--photo", required=True)
    i.add_argument("--recipe", required=True)
    i.add_argument("--no-ai-bg", action="store_true", help="skip the recipe's ai_backdrop step")
    i.add_argument("--name", default="", help="piece folder name (default <photo>__<recipe>, _2.. if taken)")
    i.add_argument("--wildness", type=float, default=0.5)  # riffs: random extra layers, tagged riff=True
    i.add_argument("--context", default="")
    i.add_argument("--crop", type=int)
    i.add_argument("--custom")
    i.add_argument("--disable")
    i.add_argument("--set", nargs="*", action="extend")
    i.add_argument("--seed", type=int)
    r = sub.add_parser("render"); r.add_argument("piece"); r.add_argument("--full", action="store_true")
    s = sub.add_parser("set"); s.add_argument("piece"); s.add_argument("kv", nargs="+"); s.add_argument("--note", default="")
    s.add_argument("--no-render", action="store_true")
    v = sub.add_parser("variant"); v.add_argument("piece"); v.add_argument("id")
    v.add_argument("--seed", type=int, nargs="*"); v.add_argument("--count", type=int, default=3)
    od = sub.add_parser("order"); od.add_argument("piece"); od.add_argument("ids"); od.add_argument("--no-render", action="store_true")
    sv = sub.add_parser("save"); sv.add_argument("piece"); sv.add_argument("--name", required=True)
    fv = sub.add_parser("fav"); fv.add_argument("piece"); fv.add_argument("--name", default="")
    rs = sub.add_parser("restore"); rs.add_argument("piece"); rs.add_argument("--savepoint", required=True)
    o = sub.add_parser("options"); o.add_argument("piece"); o.add_argument("--question", required=True); o.add_argument("--vary", required=True)
    pk = sub.add_parser("peek"); pk.add_argument("piece"); pk.add_argument("--layer", required=True)
    pk.add_argument("--set", action="append"); pk.add_argument("--size", type=int, default=640)
    pk.add_argument("--out", required=True)
    rc = sub.add_parser("recrop"); rc.add_argument("piece"); rc.add_argument("--crop")
    rc.add_argument("--custom"); rc.add_argument("--boost", action="store_true"); rc.add_argument("--note", default="")
    rc.add_argument("--zoom", type=float, help="scale the current crop about its centre (1.3 = zoom out)")
    ad = sub.add_parser("add"); ad.add_argument("piece"); ad.add_argument("--id", required=True)
    ad.add_argument("--kind", required=True); ad.add_argument("--z", default="over", choices=["under", "over"])
    ad.add_argument("--region", default="anywhere"); ad.add_argument("--param", nargs="*", action="extend")
    ad.add_argument("--after", default=""); ad.add_argument("--theme", default="added")
    ad.add_argument("--why", default=""); ad.add_argument("--off", action="store_true")
    ad.add_argument("--no-render", action="store_true")
    tr = sub.add_parser("to-recipe"); tr.add_argument("piece"); tr.add_argument("--name", default="")
    p = sub.add_parser("pick"); p.add_argument("piece"); p.add_argument("--question", required=True)
    p.add_argument("--choice", required=True); p.add_argument("--comment", default="")
    a = ap.parse_args()
    {"init": cmd_init, "render": cmd_render, "set": cmd_set, "options": cmd_options,
     "pick": cmd_pick, "to-recipe": cmd_to_recipe, "variant": cmd_variant, "order": cmd_order, "save": cmd_save,
     "restore": cmd_restore, "fav": cmd_fav, "add": cmd_add, "recrop": cmd_recrop, "peek": cmd_peek}[a.cmd](a)


if __name__ == "__main__":
    main()
