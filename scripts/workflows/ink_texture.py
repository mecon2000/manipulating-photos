#!/home/rong/openclaw-venv/bin/python3
"""Real splatter photo -> clean ink mask (white = ink), and full-frame textures tiled from them.
  ink_texture.py clean SRC.jpg OUT.png            ink = colour distance from the LOCAL paper (Lab),
                                                  works for red/black/any ink on any paper; thin
                                                  strands (hair, fibres) dropped
  ink_texture.py tile OUT.png W H SEED A.png [B.png ...]   cover a W x H frame: each source repeated
                                                  at a few sizes / flips, upscaled with crisp edges
The splatter layer colours it (params.image + params.color, e.g. color=$ink)."""
import sys, numpy as np, cv2
from PIL import Image


def clean(src, out):
    a = np.asarray(Image.open(src).convert("RGB"))
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(np.float32)
    k = int(max(a.shape[:2]) * 0.06) | 1
    paper = np.stack([cv2.medianBlur(lab[..., i].astype(np.uint8), min(k, 255) | 1) for i in range(3)], -1).astype(np.float32)
    d = lab - paper
    dist = np.sqrt((d[..., 0] * 0.7) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
    dist = np.where(d[..., 0] > 8, dist * 0.2, dist)            # lighter than paper = glare, not ink
    m = np.clip((dist - 14) / 26, 0, 1)
    n, lab_, st, _ = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8), 8)
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, A = st[i]
        keep[i] = A >= 2 and (A >= 0.22 * w * h or A > 400)      # drop hair / fibre strands
    m = m * keep[lab_] * (cv2.dilate((m > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    b = 6; m[:b] = m[-b:] = 0; m[:, :b] = m[:, -b:] = 0
    Image.fromarray((m * 255).astype(np.uint8)).save(out)
    print(out, f"ink {m.mean():.3f}")


def tile(out, W, H, seed, srcs):
    rng = np.random.default_rng(seed)
    acc = np.zeros((H, W), np.float32)
    for si, f in enumerate(srcs):
        m = np.asarray(Image.open(f).convert("L"), np.float32) / 255
        n = 3 if si == 0 else 2
        for j in range(n):
            x = m[::-1] if rng.random() < .5 else m
            x = x[:, ::-1] if rng.random() < .5 else x
            x = np.rot90(x, int(rng.integers(4)))
            sc = max(W, H) * rng.uniform(0.55, 0.95) / max(x.shape)
            x = cv2.resize(np.ascontiguousarray(x), (int(x.shape[1] * sc), int(x.shape[0] * sc)), interpolation=cv2.INTER_CUBIC)
            x = np.clip((x - 0.3) / 0.35, 0, 1); x = x * x * (3 - 2 * x)        # crisp edges after upscale
            cx, cy = (j + rng.uniform(0.2, 0.8)) / n * W, rng.uniform(0.2, 0.8) * H
            x0, y0 = int(cx - x.shape[1] / 2), int(cy - x.shape[0] / 2)
            X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + x.shape[1]), min(H, y0 + x.shape[0])
            acc[Y0:Y1, X0:X1] = np.maximum(acc[Y0:Y1, X0:X1], x[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0])
    Image.fromarray((acc * 255).astype(np.uint8)).save(out)
    print(out, f"ink {acc.mean():.3f}")


if sys.argv[1] == "clean":
    clean(sys.argv[2], sys.argv[3])
else:
    tile(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:])
