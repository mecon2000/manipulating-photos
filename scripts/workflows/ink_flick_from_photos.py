#!/home/rong/openclaw-venv/bin/python3
"""Brush-FLICK ink spatter (fine droplets) built from REAL photographed droplets.
Harvests the small connected components (single droplets) out of real splatter photos,
then throws them along flick streams across the whole frame: dense near each stream's
start, thinning and shrinking outward, droplets slightly stretched along the throw.
  ink_flick_from_photos.py OUT.png W H SEED SRC.jpg [SRC.jpg ...]   (white = ink)"""
import sys, numpy as np, cv2
from PIL import Image

out, W, H, seed, srcs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]
rng = np.random.default_rng(seed)


def ink(f):
    a = np.asarray(Image.open(f).convert("RGB"), np.float32) / 255
    m = a.min(2)
    k = int(max(m.shape) * 0.08) | 1
    paper = cv2.GaussianBlur(cv2.dilate(m, np.ones((k, k), np.uint8)), (k, k), 0)
    x = np.clip((paper - m) / (paper * 0.6 + 1e-6) - 0.15, 0, 1) / 0.85
    b = 14; x[:b] = x[-b:] = 0; x[:, :b] = x[:, -b:] = 0
    return x


drops = []
for f in srcs:
    x = ink(f)
    n, lab, st, _ = cv2.connectedComponentsWithStats((x > 0.4).astype(np.uint8), 8)
    for i in range(1, n):
        X, Y, w, h, A = st[i]
        if 2 <= A <= 250 and max(w, h) <= 3.5 * min(w, h) + 2 and A >= 0.4 * w * h:   # single droplets, not splats/strands
            p = 2
            patch = x[max(0, Y - p):Y + h + p, max(0, X - p):X + w + p] * (lab[max(0, Y - p):Y + h + p, max(0, X - p):X + w + p] == i)
            drops.append(patch.astype(np.float32))
print(len(drops), "real droplets harvested")
areas = np.array([d.size for d in drops]); order = np.argsort(areas)
acc = np.zeros((H, W), np.float32)
s = min(W, H)


def put(d, cx, cy, scale, ang, stretch):
    h, w = d.shape
    d = cv2.resize(d, (max(1, int(w * scale * stretch)), max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    M = cv2.getRotationMatrix2D((d.shape[1] / 2, d.shape[0] / 2), ang, 1.0)
    d = cv2.warpAffine(d, M, (d.shape[1], d.shape[0]))
    d = np.clip((d - 0.3) / 0.3, 0, 1)
    h, w = d.shape; x0, y0 = int(cx - w / 2), int(cy - h / 2)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 > X0 and Y1 > Y0:
        acc[Y0:Y1, X0:X1] = np.maximum(acc[Y0:Y1, X0:X1], d[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0])


unit = s / 900                                    # source droplets were shot at ~900 px frames
for _ in range(int(rng.integers(12, 17))):        # flick streams
    sx, sy = rng.uniform(-0.1, 1.1) * W, rng.uniform(-0.1, 1.1) * H
    th = rng.uniform(0, 2 * np.pi); L = rng.uniform(0.35, 0.8) * s; spread = rng.uniform(0.05, 0.16) * s
    for _ in range(int(rng.integers(160, 420))):
        t = rng.random() ** 1.6                      # most droplets near the start of the throw
        lat = rng.normal(0, spread * (0.3 + t))
        cx = sx + np.cos(th) * L * t - np.sin(th) * lat
        cy = sy + np.sin(th) * L * t + np.cos(th) * lat
        big = rng.random() < 0.06 * (1 - t)
        d = drops[order[int(len(order) * (rng.uniform(0.75, 1.0) if big else rng.uniform(0, 0.7) ** 1.5))]]
        put(d, cx, cy, unit * rng.uniform(0.8, 1.8) * (1.4 - 0.7 * t), -np.degrees(th), 1 + 1.2 * t * rng.random())
for _ in range(1200):                             # loose mist over everything
    d = drops[order[int(len(order) * rng.uniform(0, 0.3))]]
    put(d, rng.uniform(0, W), rng.uniform(0, H), unit * rng.uniform(0.6, 1.2), rng.uniform(0, 360), 1)
Image.fromarray((acc * 255).astype(np.uint8)).save(out)
