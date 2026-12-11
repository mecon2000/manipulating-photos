#!/usr/bin/env python3
"""Composite a portrait into 5 depth planes with lens-like defocus.

    plane 1  nearest camera, heaviest blur   decorations only
    plane 2  near,           strong blur     decorations only
    plane 3  THE PORTRAIT,   sharp
    plane 4  behind,         light blur      decorations only
    plane 5  farthest,       moderate blur   decorations, partly hidden by her

Planes 4 and 5 only read if the portrait has an alpha channel, so the subject is
cut out with MediaPipe's selfie segmenter — BiRefNet would be better but it is a
fal.ai call and that balance is currently exhausted.

Decoration plates arrive as flat art on a cream field; the cream is keyed to
transparent so the plates can stack. The eyes are never covered: the front planes
have an eye-shaped hole punched in their alpha.

  depth-planes.py --portrait P.jpg --plates p1.jpg p2.jpg p4.jpg p5.jpg --out OUT.jpg
"""
import argparse, os, sys
from pathlib import Path

import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import face_align as FA

# One recipe per plane, monotonic in every dimension, because a plane only reads as a
# DEPTH if it differs from its neighbours in the size of its forms — not merely in blur.
# Generating 1 and 2 (and 4 and 5) from the same parameters made adjacent planes
# interchangeable, so stacking them added clutter instead of depth.
#   count/r   : many tiny elements far away -> a couple of huge ones up close
#   zoom      : element scale grows toward the camera
#   blur      : distance from the focal plane (the portrait), not distance from camera
#   haze      : aerial perspective — far planes fade toward the ground colour
#   dark      : near planes catch less light
PLANE_RECIPE = {
    5: {"count": (22, 34), "r": (0.03, 0.10), "band": 0.22,
        "zoom": 1.00, "blur": 14, "haze": 0.45, "dark": 1.00},
    4: {"count": (12, 20), "r": (0.06, 0.17), "band": 0.26,
        "zoom": 1.15, "blur": 6,  "haze": 0.20, "dark": 1.00},
    2: {"count": (5, 9),   "r": (0.14, 0.30), "band": 0.32,
        "zoom": 1.60, "blur": 18, "haze": 0.00, "dark": 0.90},
    1: {"count": (2, 4),   "r": (0.30, 0.62), "band": 0.40,
        "zoom": 2.60, "blur": 34, "haze": 0.00, "dark": 0.68},
}
BLUR = {p: r["blur"] for p, r in PLANE_RECIPE.items()}


def noise_source(w, h, plane, seed, ground=238):
    """Edge-weighted noise canvas, shaped by the plane's recipe.

    Stylisers decorate where there is signal, so driving the noise to the edges is what
    keeps the middle clear for the subject. The blob size and count come from the recipe,
    which is what makes each plane's artwork a different scale of thing.
    """
    rec = PLANE_RECIPE[plane]
    rng = np.random.default_rng(seed)
    a = np.full((h, w, 3), float(ground) if np.isscalar(ground) else ground, np.float32)
    yy, xx = np.mgrid[0:h, 0:w]

    # Zoom is a centre crop, and the edge weighting deliberately empties the centre —
    # left uncorrected those fight, and a plane magnifies into its own quiet zone.
    # (Measured: plane 2 at 1.6x kept only 39% of the frame and a THIRD less artwork
    # than the plate held.) So compose within the window that will actually survive.
    z = max(rec["zoom"], 1.0)
    vw, vh = w / z, h / z
    ox, oy = (w - vw) / 2, (h - vh) / 2
    u = np.clip((xx - ox) / vw, 0, 1)
    v = np.clip((yy - oy) / vh, 0, 1)
    edge = np.minimum.reduce([u, 1 - u, v, 1 - v])
    band = np.clip(1.0 - edge / rec["band"], 0, 1) ** 1.4
    blobs = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(*rec["count"]))):
        cx = rng.uniform(ox, ox + vw)          # place blobs inside the surviving window
        cy = rng.uniform(oy, oy + vh)
        if ox + 0.30 * vw < cx < ox + 0.70 * vw and oy + 0.18 * vh < cy < oy + 0.82 * vh:
            continue
        r = rng.uniform(rec["r"][0] * vw, rec["r"][1] * vw)
        blobs += np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)))
    noise = rng.normal(0, 1, (h, w, 1)) * 85 + rng.normal(0, 1, (h, w, 3)) * 40
    a += noise * band[..., None] + blobs[..., None] * band[..., None] * rng.uniform(-72, 72, (1, 1, 3))
    return np.clip(a, 0, 255).astype(np.uint8)


def render_plate(im, plane, W, H, ground=None):
    """Turn a styled plate into a finished layer: zoom, haze, darken, key, blur.

    Shared by prepare_layers (preview) and render_layers (final) so the two cannot drift.
    """
    rec = PLANE_RECIPE[plane]
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LANCZOS4)
    z = rec["zoom"]
    if z > 1.0:
        big = cv2.resize(im, (int(W * z), int(H * z)), interpolation=cv2.INTER_LANCZOS4)
        cy, cx = big.shape[0] // 2, big.shape[1] // 2
        im = big[cy - H // 2:cy - H // 2 + H, cx - W // 2:cx - W // 2 + W]
    a = key_cream(im)
    f = im.astype(np.float32)
    if rec["haze"] > 0 and ground is not None:
        f = f * (1 - rec["haze"]) + np.array(ground, np.float32) * rec["haze"]
    if rec["dark"] != 1.0:
        f = f * rec["dark"]
    b = rec["blur"] | 1
    f = cv2.GaussianBlur(f, (b * 2 + 1, b * 2 + 1), b / 2)
    a = cv2.GaussianBlur(a, (b * 2 + 1, b * 2 + 1), b / 2)
    return np.clip(f, 0, 255), a
SELFIE = Path("~/openclaw-venv/mediapipe_models/selfie_multiclass.tflite").expanduser()
EYE_L = [33, 133, 159, 145, 160, 144, 158, 153]
EYE_R = [263, 362, 386, 374, 387, 373, 385, 380]


def subject_alpha(img):
    """Alpha for the person. Categories 1-5 are all body parts; 0 is background."""
    import mediapipe as mp
    base = mp.tasks.BaseOptions(model_asset_path=str(SELFIE))
    opts = mp.tasks.vision.ImageSegmenterOptions(base_options=base,
                                                 output_category_mask=True)
    with mp.tasks.vision.ImageSegmenter.create_from_options(opts) as seg:
        res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,
                                   data=np.ascontiguousarray(img).astype(np.uint8)))
        cat = res.category_mask.numpy_view().copy()   # copy before the segmenter closes (buffer is freed)
    a = (cat > 0).astype(np.float32)
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return cv2.GaussianBlur(a, (9, 9), 0)


def mesh(img):
    import mediapipe as mp
    H, W = img.shape[:2]
    base = mp.tasks.BaseOptions(model_asset_path=str(FA.FACE_MODEL))
    opts = mp.tasks.vision.FaceLandmarkerOptions(base_options=base, num_faces=1)
    det = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
    res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                              data=np.ascontiguousarray(img).astype(np.uint8)))
    det.close()
    if not res.face_landmarks:
        return None
    return np.array([[l.x * W, l.y * H] for l in res.face_landmarks[0]], np.float32)


def eye_hole(shape, pts, pad=3.0):
    """0 inside the eyes, 1 elsewhere — multiplied into the FRONT planes' alpha."""
    H, W = shape
    m = np.ones((H, W), np.float32)
    if pts is None:
        return m
    r = 0
    for idx in (EYE_L, EYE_R):
        p = pts[idx]
        c = p.mean(axis=0)
        rx = max(np.ptp(p[:, 0]) * pad * 0.5, W * .03)
        ry = max(np.ptp(p[:, 1]) * pad * 1.1, H * .02)
        cv2.ellipse(m, (int(c[0]), int(c[1])), (int(rx), int(ry)), 0, 0, 360, 0.0, -1)
        r = max(r, rx)
    k = int(r * 0.5) | 1
    return cv2.GaussianBlur(m, (k, k), 0)


def key_cream(img, tol=26.0, soft=16.0):
    """Alpha from distance to the plate's dominant colour.

    Sampling the corners is wrong for these plates: the decorations are deliberately
    driven to the edges, so a corner sample returns burnt orange and the whole plate
    keys opaque. The paper ground is instead the most COMMON colour by area, found
    with a coarse histogram, which holds regardless of where the art sits.
    """
    a = img.astype(np.float32)
    q = (a // 16).astype(np.int32)
    flat = (q[..., 0] << 8) | (q[..., 1] << 4) | q[..., 2]
    mode = np.bincount(flat.ravel()).argmax()
    sel = flat == mode
    bg = np.median(a[sel].reshape(-1, 3), axis=0)
    d = np.linalg.norm(a - bg, axis=2)
    return np.clip((d - tol) / soft, 0, 1).astype(np.float32)


def face_relief(shape, pts, strength, spread=1.9):
    """Thin out the FRONT planes near the face.

    "Decorations anywhere, eyes guaranteed" still looks wrong when a large opaque
    shape parks on the mouth. This is a soft radial reduction centred on the face,
    so shapes thin out as they approach her but are never forbidden — the hard
    guarantee stays with the eye hole.
    """
    H, W = shape
    if pts is None or strength <= 0:
        return np.ones((H, W), np.float32)
    c = pts.mean(axis=0)
    sigma = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) * spread
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d2 = (xx - c[0]) ** 2 + (yy - c[1]) ** 2
    return (1.0 - strength * np.exp(-d2 / (2 * sigma * sigma))).astype(np.float32)


def refine_alpha(img, a, radius=14, eps=1e-3, shrink=1.5):
    """Snap a coarse mask onto the image's real edges (guided filter).

    MediaPipe returns a blobby silhouette. That was invisible while subject and
    surroundings shared a palette; the moment separation pushes them apart, the cut
    line shows. A guided filter re-fits the alpha to local image structure, and a
    slight shrink pulls the boundary just inside her so no ring of old background
    survives around the edge. cv2.ximgproc.guidedFilter is absent in this build, so
    it is done here with box filters.
    """
    g = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = np.clip(a, 0, 1).astype(np.float32)
    r = (radius, radius)
    mean_g = cv2.blur(g, r); mean_p = cv2.blur(p, r)
    cov = cv2.blur(g * p, r) - mean_g * mean_p
    var = cv2.blur(g * g, r) - mean_g * mean_g
    k = cov / (var + eps)
    b = mean_p - k * mean_g
    q = cv2.blur(k, r) * g + cv2.blur(b, r)
    q = np.clip(q, 0, 1)
    if shrink > 0:                       # bias the edge inward, killing the halo
        q = np.clip((q - shrink * 0.01) / (1 - shrink * 0.01), 0, 1)
    return q.astype(np.float32)


def drop_shadow(canvas, subj, opacity, blur_pct, dx, dy, W, H):
    """A soft shadow so she sits IN the collage instead of on top of it."""
    k = max(3, int(min(W, H) * blur_pct)) | 1
    sh = cv2.GaussianBlur(np.clip(subj, 0, 1), (k, k), 0)
    sh = np.roll(np.roll(sh, int(dy), axis=0), int(dx), axis=1)
    sh = np.clip(sh - np.clip(subj, 0, 1), 0, 1)     # never darken her own pixels
    return canvas * (1.0 - (opacity * sh)[..., None])


def vignette(canvas, amount, W, H):
    """Barely-there corner falloff — felt rather than seen."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    r = np.sqrt(nx * nx + ny * ny) / 1.414
    v = 1.0 - amount * np.clip((r - 0.45) / 0.55, 0, 1) ** 1.6
    return canvas * v[..., None]


def separate(canvas, subj, mode, amt):
    """Pull the subject forward by adjusting the SURROUNDINGS, not by fighting the palette.

    Complementary-colour tricks would break the retro scheme; nudging saturation or
    value on one side of the mask keeps every hue where the style put it and still
    gives the eye somewhere to land.
    """
    rgb = np.clip(canvas, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    bg = 1.0 - np.clip(subj, 0, 1)
    out = hsv.copy()
    if mode in ("bg-desat", "bg-desat-dim"):
        out[..., 1] *= (1 - amt * bg)
    if mode in ("bg-dim", "bg-desat-dim"):
        out[..., 2] *= (1 - amt * 0.55 * bg)
    if mode == "subj-sat":
        out[..., 1] *= (1 + amt * np.clip(subj, 0, 1))
    out[..., 1] = np.clip(out[..., 1], 0, 255)
    out[..., 2] = np.clip(out[..., 2], 0, 255)
    return cv2.cvtColor(out.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)


def over(dst, src_rgb, src_a):
    a = src_a[..., None]
    return dst * (1 - a) + src_rgb * a


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--portrait", required=True)
    p.add_argument("--plates", nargs=4, required=True,
                   help="plates for planes 1 2 4 5, in that order")
    p.add_argument("--out", required=True)
    p.add_argument("--scale", type=float, default=1.0,
                   help="shrink the portrait inside the frame (0.8 = 10%% clear each side), "
                        "so the side planes have room to read")
    p.add_argument("--near-zoom", type=float, default=2.6,
                   help="magnify plane 1 so only a few huge shapes are in frame, most of "
                        "each running off the edge — how a real foreground element behaves")
    p.add_argument("--near-darken", type=float, default=0.72,
                   help="brightness of plane 1: nearest to camera catches least light")
    p.add_argument("--edge-refine", type=float, default=1.0,
                   help="0 disables; snaps the cut-out onto real image edges")
    p.add_argument("--shadow", type=float, default=0.0,
                   help="drop-shadow opacity, 0-1 (0.18 is a good subtle start)")
    p.add_argument("--shadow-blur", type=float, default=0.035)
    p.add_argument("--shadow-dx", type=float, default=10)
    p.add_argument("--shadow-dy", type=float, default=14)
    p.add_argument("--vignette", type=float, default=0.0,
                   help="corner falloff, 0-1 (0.12 is felt, not seen)")
    p.add_argument("--pop", default="off",
                   choices=["off", "bg-desat", "bg-dim", "subj-sat", "bg-desat-dim"],
                   help="separate the subject from her surroundings by colour, not by hue "
                        "contrast — keeps the palette intact")
    p.add_argument("--pop-amount", type=float, default=0.35)
    p.add_argument("--mask-from", default=None,
                   help="segment THIS image instead of the portrait. A stylized frame with "
                        "flat graphic clothing barely reads as a person (27%% coverage vs 58%% "
                        "on the photo it came from), so the cut-out tears. Defaults to the "
                        "matching frame under the reel's _sources/crop_916/ when present")
    p.add_argument("--subject-relief", type=float, default=0.85,
                   help="0-1: how much the near planes thin out over her whole silhouette. "
                        "The face relief alone only clears a disc around the head, which "
                        "leaves the torso to be swallowed by front shapes")
    p.add_argument("--front-relief", type=float, default=0.75,
                   help="0-1: how much the near planes thin out over her face")
    args = p.parse_args()

    port = np.asarray(Image.open(args.portrait).convert("RGB"))
    H, W = port.shape[:2]
    pts = mesh(port)
    if pts is None:
        print("  no face found — front planes will not be eye-masked", file=sys.stderr)
    mask_src = args.mask_from
    if not mask_src:                       # sibling original from the same reel, same crop
        stem = Path(args.portrait).stem.split("__style")[0]
        cand = Path(args.portrait).parent.parent / "_sources" / "crop_916" / f"{stem}.jpg"
        if cand.is_file():
            mask_src = str(cand)
            print(f"  masking from the source crop: {cand.name}")
    if mask_src:
        m = np.asarray(Image.open(mask_src).convert("RGB"))
        if m.shape[:2] != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LANCZOS4)
        subj = subject_alpha(m)
        if args.edge_refine > 0:
            subj = refine_alpha(m, subj, shrink=args.edge_refine)   # guide with the PHOTO
    else:
        subj = subject_alpha(port)
        if args.edge_refine > 0:
            subj = refine_alpha(port, subj, shrink=args.edge_refine)

    if args.scale != 1.0:
        # Inset the subject so the near planes have margin to work in. The landmarks are
        # moved by the same transform rather than re-detected: re-running the mesh on a
        # resampled image would shift the eye guard by a pixel or two for no gain.
        sw, sh = int(W * args.scale), int(H * args.scale)
        small = cv2.resize(port, (sw, sh), interpolation=cv2.INTER_LANCZOS4)
        small_a = cv2.resize(subj, (sw, sh), interpolation=cv2.INTER_LINEAR)
        ox = (W - sw) // 2
        oy = H - sh                        # sit her on the bottom edge: only the SIDES inset,
                                           # so her body runs off-frame as it did before
        port = np.zeros_like(port)
        subj = np.zeros((H, W), np.float32)
        # Her silhouette was clipped by the original crop, so insetting turns those clips
        # into straight cut lines floating in the collage. Fade the alpha at the inset
        # border; interior edges are untouched because the mask is already 0 there.
        fade = max(6, int(min(sw, sh) * 0.03))
        ramp = np.ones((sh, sw), np.float32)
        g = np.linspace(0, 1, fade, dtype=np.float32)
        ramp[:, :fade] *= g; ramp[:, -fade:] *= g[::-1]
        ramp[:fade, :] *= g[:, None]
        small_a = small_a * ramp
        port[oy:oy + sh, ox:ox + sw] = small
        subj[oy:oy + sh, ox:ox + sw] = small_a
        if pts is not None:
            pts = pts * args.scale + np.array([ox, oy], np.float32)
        print(f"  portrait inset to {args.scale:.2f} "
              f"({ox}px clear each side)")
    hole = eye_hole((H, W), pts)
    relief = face_relief((H, W), pts, args.front_relief)
    # Thin the near planes across the subject too, so decorations gather at the sides
    # rather than sitting on her body. Blurred so shapes still graze hair and shoulders.
    body = cv2.GaussianBlur(subj, (0, 0), max(W, H) * 0.02)
    front = hole * relief * (1.0 - args.subject_relief * np.clip(body, 0, 1))

    def plate(path, plane):
        im = np.asarray(Image.open(path).convert("RGB").resize((W, H), Image.LANCZOS))
        if plane == 1 and args.near_zoom > 1.0:
            z = args.near_zoom
            big = cv2.resize(im, (int(W * z), int(H * z)), interpolation=cv2.INTER_LANCZOS4)
            cx, cy = big.shape[1] // 2, big.shape[0] // 2
            im = big[cy - H // 2:cy - H // 2 + H, cx - W // 2:cx - W // 2 + W]
        a = key_cream(im)
        if plane == 1 and args.near_darken != 1.0:
            im = np.clip(im.astype(np.float32) * args.near_darken, 0, 255).astype(np.uint8)
        k = BLUR[plane] | 1
        im = cv2.GaussianBlur(im.astype(np.float32), (k * 2 + 1, k * 2 + 1), k / 2)
        a = cv2.GaussianBlur(a, (k * 2 + 1, k * 2 + 1), k / 2)
        return im, a

    p1, p2, p4, p5 = args.plates
    canvas = np.full((H, W, 3), 238, np.float32)          # paper ground

    im, a = plate(p5, 5); canvas = over(canvas, im, a)     # far
    im, a = plate(p4, 4); canvas = over(canvas, im, a)
    if args.shadow > 0:
        canvas = drop_shadow(canvas, subj, args.shadow, args.shadow_blur,
                             args.shadow_dx, args.shadow_dy, W, H)
    canvas = over(canvas, port.astype(np.float32), subj)   # plane 3 — sharp portrait
    im, a = plate(p2, 2); canvas = over(canvas, im, a * front)  # near, eyes protected
    im, a = plate(p1, 1); canvas = over(canvas, im, a * front)  # nearest

    if args.pop != "off":
        # Soften the mask for the separation only: a hard switch in saturation exactly on
        # the cut line is what makes a composite look pasted.
        soft = cv2.GaussianBlur(np.clip(subj, 0, 1), (0, 0), max(W, H) * 0.006)
        canvas = separate(canvas, soft, args.pop, args.pop_amount)
    if args.vignette > 0:
        canvas = vignette(canvas, args.vignette, W, H)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).save(args.out, quality=95)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
