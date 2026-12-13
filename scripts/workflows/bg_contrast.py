"""Layers that set her apart from the background by DIFFERENCE (one axis each): tone, contrast,
colour, temperature, grain, pattern, mess, movement, detail. Registered in wall_layers.GENERATORS.

`bg_*` kinds go under her (z=under) and see ctx.pic = the picture as composited so far, so they
stack (a smear of an already colourless background). `her_*` kinds go over (z=over) and are
clipped to her. Sizes are fractions of the short edge.
"""
import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


LUM = np.array([0.299, 0.587, 0.114], np.float32)


def _f(p, k, d):
    try:
        return float(p.get(k, d))
    except (TypeError, ValueError):
        return float(d)


def _pic(ctx):
    pic = ctx.pic if ctx.pic is not None else np.full((ctx.H, ctx.W, 3), 0.9, np.float32)
    return np.clip(pic, 0, 1).astype(np.float32)


def _full(ctx, rgb, a=1.0):
    return wl.Layer(np.clip(rgb, 0, 1).astype(np.float32), np.full((ctx.H, ctx.W), a, np.float32))


def _tone(rgb, p):
    """brightness / contrast (around the picture's own mean) / saturation / temperature (-1 cool … 1 warm)."""
    out = rgb * _f(p, "brightness", 1)
    c = _f(p, "contrast", 1)
    if c != 1:
        out = out.mean() + (out - out.mean()) * c
    out = np.clip(out, 0, 1)                    # contrast can go below 0, and a negative ** 0.8 is NaN
    y = (out @ LUM)[..., None]
    out = y + (out - y) * _f(p, "saturation", 1)
    t = _f(p, "temperature", 0)
    if t:
        out = out * np.array([1 + 0.28 * t, 1 + 0.02 * t, 1 - 0.32 * t], np.float32)
        out = out * (y / np.maximum((out @ LUM)[..., None], 1e-3)).clip(0, 4) ** 0.8        # tint, not brightness
    return np.clip(out, 0, 1)


def gen_bg_tone(L, ctx):
    p = L.get("params", {})
    return _full(ctx, _tone(_pic(ctx), p), _f(p, "opacity", 1))


def gen_her_tone(L, ctx):
    p = L.get("params", {})
    lay = _full(ctx, _tone(_pic(ctx), p))
    lay.alpha = (ctx.mask * _f(p, "opacity", 1)).astype(np.float32)
    return lay


def gen_bg_grain(L, ctx):
    """Coarse film grain on the background only: black and white specks, so it stacks on anything."""
    p = L.get("params", {})
    sig = max(0.4, _f(p, "size", 0.0016) * ctx.s)
    k = max(1, int(sig / 1.2))
    n = ctx.rng.standard_normal((ctx.H // k + 2, ctx.W // k + 2)).astype(np.float32)
    n = gaussian_filter(n, sig / k)
    n = cv2.resize(n, (ctx.W, ctx.H), interpolation=cv2.INTER_CUBIC)
    n /= n.std() + 1e-6
    rgb = np.repeat((n > 0).astype(np.float32)[..., None], 3, 2)
    return wl.Layer(rgb, np.clip(np.abs(n) * 0.28 * _f(p, "amount", 1), 0, 1) * _f(p, "opacity", 0.8))


def _pattern(p, ctx, lum):
    """Ink coverage 0-1 of a printed pattern whose marks grow where the picture is dark."""
    per = max(3.0, _f(p, "period", 0.014) * ctx.s)
    a = math.radians(_f(p, "angle", 20))
    yy, xx = np.mgrid[0:ctx.H, 0:ctx.W].astype(np.float32)
    u = (xx * math.cos(a) + yy * math.sin(a)) / per
    v = (-xx * math.sin(a) + yy * math.cos(a)) / per
    d = np.clip(1 - gaussian_filter(lum, per * 0.35), 0, 1) * 0.85 + 0.06         # how much ink
    soft = 1.4 / per
    edge = lambda dist, r: np.clip((r - dist) / soft + 0.5, 0, 1)
    shape = str(p.get("shape", "dots"))
    if shape == "lines":
        return edge(np.abs((u % 1) - 0.5), d * 0.45)
    if shape == "cross":
        return np.maximum(edge(np.abs((u % 1) - 0.5), d * 0.28),
                          edge(np.abs((v % 1) - 0.5), np.clip(d - 0.45, 0, 1) * 0.5))
    if shape == "waves":
        return edge(np.abs(((u + 0.35 * np.sin(v * 2 * math.pi / 6)) % 1) - 0.5), d * 0.42)
    row = np.floor(v)                                                              # dots, offset rows
    return edge(np.hypot(((u + 0.5 * (row % 2)) % 1) - 0.5, (v % 1) - 0.5), np.sqrt(d) * 0.58)


def gen_bg_pattern(L, ctx):
    p = L.get("params", {})
    ink = _pattern(p, ctx, _pic(ctx) @ LUM)
    return wl.solid(ctx, p.get("color", "#111111"), ink * _f(p, "opacity", 0.6))


def gen_her_pattern(L, ctx):
    """The same print on her, in her darker parts only, and never on the face."""
    p = L.get("params", {})
    lum = _pic(ctx) @ LUM
    v = lum[ctx.mask > 0.5]
    if v.size:
        lo, hi = np.percentile(v, [2, 98])
        lum = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)
    a = _pattern(p, ctx, lum) * np.clip((_f(p, "reach", 0.75) - gaussian_filter(lum, 0.004 * ctx.s)) * 4, 0, 1)
    f = ctx.face
    if f and "eye_l" in f and "eye_r" in f:
        (x0, y0), (x1, y1) = f["eye_l"], f["eye_r"]
        mx, my = f.get("mouth_l", ((x0 + x1) / 2, (y0 + y1) / 2))
        r = 1.5 * max(math.hypot(x1 - x0, y1 - y0), math.hypot(mx - (x0 + x1) / 2, my - (y0 + y1) / 2))
        yy, xx = np.mgrid[0:ctx.H, 0:ctx.W]
        dist = np.hypot(xx - (x0 + x1 + mx) / 3, yy - (y0 + y1 + my) / 3)
        a = a * np.clip((dist - r) / (0.35 * r + 1), 0, 1)
    return wl.solid(ctx, p.get("color", "#111111"), a * ctx.mask * _f(p, "opacity", 0.5))


def gen_bg_mess(L, ctx):
    """Tidy her, messy world: the background is stirred by turbulence and pulled apart in slabs."""
    p, s, rng = L.get("params", {}), ctx.s, ctx.rng
    amt = _f(p, "amount", 0.5)
    h, w = max(16, ctx.H // 8), max(16, ctx.W // 8)
    up = lambda n: cv2.resize(n, (ctx.W, ctx.H), interpolation=cv2.INTER_CUBIC)
    dx, dy = (up(wl.fbm((h, w), rng, _f(p, "scale", 0.06) * s / 8, 3)) * amt * 0.09 * s for _ in range(2))
    a = math.radians(_f(p, "angle", 12))
    yy, xx = np.mgrid[0:ctx.H, 0:ctx.W].astype(np.float32)
    v = -xx * math.sin(a) + yy * math.cos(a)
    cuts = np.sort(rng.uniform(v.min(), v.max(), 4 + int(14 * _f(p, "slabs", 0.5))))
    off = (rng.standard_normal(len(cuts) + 1) * 0.10 * amt * s * min(1, 2 * _f(p, "slabs", 0.5))).astype(np.float32)
    sh = off[np.searchsorted(cuts, v)]
    out = cv2.remap(_pic(ctx), xx + dx + sh * math.cos(a), yy + dy + sh * math.sin(a),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return _full(ctx, out, _f(p, "opacity", 1))


def gen_bg_smear(L, ctx):
    """She holds still, the world moves: streaks along `angle`, or (radial=1) bursting out from her head."""
    p = L.get("params", {})
    pic, ln = _pic(ctx), max(0.002, _f(p, "length", 0.18))
    out, n = np.zeros_like(pic), 6                         # 2^6 samples by repeated doubling
    cur = pic
    a = math.radians(_f(p, "angle", 0))
    radial = _f(p, "radial", 0) > 0.5
    cx, cy = ctx.head
    for i in range(n):
        f = ln * 2.0 ** -(i + 1)
        if radial:
            M = [np.float32([[1 + k, 0, -cx * k], [0, 1 + k, -cy * k]]) for k in (f, -f)]
        else:
            dx, dy = f * ctx.s * math.cos(a), f * ctx.s * math.sin(a)
            M = [np.float32([[1, 0, q * dx], [0, 1, q * dy]]) for q in (1, -1)]
        cur = 0.5 * sum(cv2.warpAffine(cur, m, (ctx.W, ctx.H), flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REFLECT) for m in M)
    out = cur + (cur - cur.mean()) * 0.15                  # averaging flattens it: give some back
    return _full(ctx, out, _f(p, "opacity", 1))


def gen_bg_cutout(L, ctx):
    """Detailed her, simple world: the background reduced to a few flat colour shapes."""
    p, s = L.get("params", {}), ctx.s
    pic = _pic(ctx)
    k = int(np.clip(_f(p, "colors", 5), 2, 12))
    q = 420 / max(ctx.W, ctx.H)
    sm = cv2.resize(pic, (max(8, int(ctx.W * q)), max(8, int(ctx.H * q))), interpolation=cv2.INTER_AREA)
    r = _f(p, "simplify", 0.02) * min(sm.shape[:2])
    sm = cv2.cvtColor(gaussian_filter(sm, (r, r, 0)), cv2.COLOR_RGB2LAB)
    cv2.setRNGSeed(7)
    _, _, cen = cv2.kmeans(sm.reshape(-1, 3), k, None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    # pick each colour at low res, then enlarge the shapes: enlarging the picture itself put a
    # band of some third colour along every edge between two
    lab = np.stack([((sm - c) ** 2).sum(2) for c in cen], 2).argmin(2)
    d = np.stack([-gaussian_filter(cv2.resize((lab == i).astype(np.float32), (ctx.W, ctx.H),
                                              interpolation=cv2.INTER_LINEAR), 0.6 / q) for i in range(k)], 2)
    cols = cv2.cvtColor(cen[None].astype(np.float32), cv2.COLOR_LAB2RGB)[0]
    out = gaussian_filter(cols[d.argmin(2)], (0.0007 * s, 0.0007 * s, 0))
    return _full(ctx, out, _f(p, "opacity", 1))


def gen_bg_mosaic(L, ctx):
    """Sharp her, low-resolution world: the background in big square tiles."""
    p = L.get("params", {})
    n = max(3, int(_f(p, "size", 0.045) * ctx.s))
    sm = cv2.resize(_pic(ctx), (math.ceil(ctx.W / n), math.ceil(ctx.H / n)), interpolation=cv2.INTER_AREA)
    out = cv2.resize(sm, (sm.shape[1] * n, sm.shape[0] * n), interpolation=cv2.INTER_NEAREST)[:ctx.H, :ctx.W]
    return _full(ctx, out, _f(p, "opacity", 1))


def gen_bg_counterlight(L, ctx):
    """Counterchange (the painters' trick): along her outline the background goes light where
    she is dark and dark where she is light."""
    p, s = L.get("params", {}), ctx.s
    w = max(1.0, _f(p, "width", 0.09) * s)
    q = max(1, int(w / 6))
    sz = (max(8, ctx.W // q), max(8, ctx.H // q))
    m = cv2.resize((ctx.mask > 0.5).astype(np.float32), sz, interpolation=cv2.INTER_AREA)
    lu = cv2.resize(ctx.lum.astype(np.float32), sz, interpolation=cv2.INTER_AREA)
    g = gaussian_filter(m, w / q)
    edge = gaussian_filter(lu * m, w / q) / np.maximum(g, 1e-4)
    up = lambda x: cv2.resize(x, (ctx.W, ctx.H), interpolation=cv2.INTER_LINEAR)
    mid = float(np.median(ctx.lum[ctx.mask > 0.5])) if (ctx.mask > 0.5).any() else 0.5
    diff = up(edge) - mid                                   # + she is light here -> darken behind
    a = np.clip(up(g) * 2, 0, 1) * np.clip(np.abs(diff) * 5, 0, 1)
    light, dark = wl.hex_rgb(p.get("light", "#fff6e6")), wl.hex_rgb(p.get("dark", "#14121a"))
    t = np.clip(diff * 12 + 0.5, 0, 1)[..., None]
    return wl.Layer((light * (1 - t) + dark * t).astype(np.float32), (a * _f(p, "opacity", 0.7)).astype(np.float32))


KINDS = {"bg_tone": gen_bg_tone, "her_tone": gen_her_tone, "bg_grain": gen_bg_grain,
         "bg_pattern": gen_bg_pattern, "her_pattern": gen_her_pattern, "bg_mess": gen_bg_mess,
         "bg_smear": gen_bg_smear, "bg_cutout": gen_bg_cutout, "bg_mosaic": gen_bg_mosaic,
         "bg_counterlight": gen_bg_counterlight}
# depend on the pixels below them (their cache key must include what is below)
SEES_PICTURE = tuple(k for k in KINDS if k not in ("bg_grain", "bg_counterlight")) + ("backdrop",)


def _row(i, kind, z, note, **params):
    return {"id": i, "kind": kind, "z": z, "region": "anywhere", "params": params, "note": note,
            "enabled": False, "enhance": True, "riff": False}


# the set every forensic recipe carries (bottom -> top); a recipe switches on the ones that suit it
CONTRAST_SET = [
    _row("bg_cutout", "bg_cutout", "under", "detail vs simple: the background in a few flat colour shapes", colors=5, simplify=0.008),
    _row("bg_mess", "bg_mess", "under", "tidy vs messy: the background stirred and pulled apart", amount=0.5, scale=0.06, slabs=0.5, angle=12),
    _row("bg_smear", "bg_smear", "under", "still vs moving: the background dragged", length=0.18, angle=0, radial=0),
    _row("bg_mosaic", "bg_mosaic", "under", "sharp vs low-res: the background in big tiles", size=0.045),
    _row("bg_mono", "bg_tone", "under", "colour vs no colour: the background loses its colour", saturation=0.0, brightness=1.0, contrast=1.0, temperature=0.0),
    _row("bg_cool", "bg_tone", "under", "temperature: cold background (pairs with her_warm)", temperature=-0.8, brightness=1.0, contrast=1.0, saturation=1.0),
    _row("bg_dim", "bg_tone", "under", "brightness: darker background", brightness=0.5, contrast=1.0, saturation=0.9, temperature=0.0),
    _row("bg_faded", "bg_tone", "under", "contrast: washed-out, flat background", contrast=0.35, brightness=1.1, saturation=0.7, temperature=0.0),
    _row("bg_dots", "bg_pattern", "under", "pattern vs pattern: printed dots behind her (pairs with her_lines)", shape="dots", period=0.014, angle=20, color="$ink", opacity=0.6),
    _row("bg_grain", "bg_grain", "under", "grain: rough background, clean her", amount=1.0, size=0.0016, opacity=0.35),
    _row("bg_counterlight", "bg_counterlight", "under", "light behind her dark edges, dark behind her light ones", width=0.09, opacity=0.7),
    _row("her_warm", "her_tone", "over", "temperature: warm her", temperature=0.25, brightness=1.04, contrast=1.05, saturation=1.1),
    _row("her_lines", "her_pattern", "over", "pattern vs pattern: engraved lines in her shadows, face left clean", shape="lines", period=0.009, angle=-35, color="$ink", opacity=0.5, reach=0.6),
]

import wall_layers as wl  # noqa: E402  last on purpose: wall_layers imports this module for KINDS
