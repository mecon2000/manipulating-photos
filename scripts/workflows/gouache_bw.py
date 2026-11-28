#!/home/rong/openclaw-venv/bin/python3
"""B&W gouache over a photo (e.g. a LaMa-cleaned background): Kuwahara flat paint patches +
dry-brush bristle streaks + a few dragged smears. Keeps thin shapes (calligraphy) readable.
  gouache_bw.py SRC OUT SEED ANGLE_DEG"""
import sys, numpy as np, cv2
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter, rotate

def kuwahara(g, r):
    # 4 overlapping quadrant windows; each pixel takes the mean of the least-varied one -> flat paint
    m, m2 = uniform_filter(g, r + 1), uniform_filter(g * g, r + 1)
    v = m2 - m * m
    h = r // 2
    shifts = [(-h, -h), (-h, h), (h, -h), (h, h)]
    ms = np.stack([np.roll(m, s, (0, 1)) for s in shifts]); vs = np.stack([np.roll(v, s, (0, 1)) for s in shifts])
    i = vs.argmin(0)
    return np.take_along_axis(ms, i[None], 0)[0]

def streaks(H, W, rng, along, across, ang):
    n = gaussian_filter(rng.standard_normal((H + W, H + W)).astype(np.float32), (across, along))
    r = rotate(n, ang, reshape=False, order=1)
    y0, x0 = (r.shape[0] - H) // 2, (r.shape[1] - W) // 2
    r = r[y0:y0 + H, x0:x0 + W]
    return r / (r.std() + 1e-6)

src, out, seed, ang = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
im = Image.open(src).convert("RGB"); im.thumbnail((1600, 1600))
a = np.asarray(im, np.float32) / 255
g = a @ np.array([0.2, 0.3, 0.5], np.float32)            # blue wall: weight blue so the letters read
g = (g - np.percentile(g, 2)) / (np.percentile(g, 99.5) - np.percentile(g, 2) + 1e-6)
H, W = g.shape; s = min(H, W); rng = np.random.default_rng(seed)
p = kuwahara(g, int(0.009 * s))
p = kuwahara(p, int(0.006 * s))                            # two passes: thick, slabby paint
br, cl = streaks(H, W, rng, 0.08 * s, 0.0012 * s, ang), streaks(H, W, rng, 0.12 * s, 0.01 * s, ang)
dry = np.clip(0.5 + 0.5 * cl, 0, 1)                         # where the brush ran dry, bristles show
p = p + 0.02 * br * dry - 0.04 * (cl > 1.2)
# a few big dragged smears across the wall
for _ in range(3):
    k = int(rng.uniform(0.15, 0.35) * s); th = np.deg2rad(ang + rng.uniform(-15, 15))
    ker = np.zeros((k, k), np.float32); cv2.line(ker, (0, k // 2), (k - 1, k // 2), 1, 1); ker /= ker.sum()
    M = cv2.getRotationMatrix2D((k / 2, k / 2), np.rad2deg(th), 1); ker = cv2.warpAffine(ker, M, (k, k)); ker /= ker.sum() + 1e-6
    sm = cv2.filter2D(p, -1, ker)
    cy, cx = rng.uniform(0.1, 0.9) * H, rng.uniform(0.1, 0.9) * W
    yy, xx = np.mgrid[0:H, 0:W]
    blob = np.exp(-(((xx - cx) / (0.35 * W)) ** 2 + ((yy - cy) / (0.12 * H)) ** 2))
    blob *= 0.6 * np.clip(0.4 + 0.6 * streaks(H, W, rng, 0.1 * s, 0.006 * s, ang), 0, 1)
    p = p * (1 - blob) + sm * blob
p = np.clip(p, 0, 1)
p = 1 / (1 + np.exp(-5 * (p - 0.4)))                       # punchy: crushed blacks, chalky lights
p = (p - p.min()) / (p.max() - p.min())
grain = gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), 0.7) * 0.03
Image.fromarray((np.clip(p + grain, 0, 1) * 255).astype(np.uint8)).convert("RGB").save(out, quality=94)
