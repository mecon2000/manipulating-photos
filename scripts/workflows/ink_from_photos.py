#!/home/rong/openclaw-venv/bin/python3
"""Compose a full-frame ink-splatter mask (white = ink) from REAL photographed splatters.
Per-image local paper removal (min channel vs dilated blur), upscale + re-crisp edges.
  ink_from_photos.py OUT.png [SEED]   (sources: Openverse downloads named NN__title.jpg in D)"""
import sys, glob, numpy as np, cv2
from PIL import Image
D = '/tmp/torn/ovs/'; out = sys.argv[1]; W, H = 3036, 3456
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
def ink(f):
    a = np.asarray(Image.open(glob.glob(D + f + '__*')[0]).convert('RGB'), np.float32) / 255
    m = a.min(2)                                              # min channel: blue + black ink both read dark
    k = int(max(m.shape) * 0.08) | 1                            # local paper level (handles uneven light)
    paper = cv2.GaussianBlur(cv2.dilate(m, np.ones((k, k), np.uint8)), (k, k), 0)
    x = np.clip((paper - m) / (paper * 0.6 + 1e-6) - 0.15, 0, 1) / 0.85
    b = 14; x[:b] = x[-b:] = 0; x[:, :b] = x[:, -b:] = 0        # drop scan edges
    return x
def place(acc, x, cx, cy, width, ang, flip):
    if flip: x = x[:, ::-1]
    h = int(x.shape[0] * width / x.shape[1]); x = cv2.resize(x, (int(width), h), interpolation=cv2.INTER_CUBIC)
    x = np.clip((x - 0.35) / 0.3, 0, 1); x = x * x * (3 - 2 * x)   # re-crisp the upscaled edges
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0); M[0, 2] += cx - width / 2; M[1, 2] += cy - h / 2
    acc[:] = np.maximum(acc, cv2.warpAffine(x, M, (W, H)))
acc = np.zeros((H, W), np.float32)
place(acc, ink('18'), W*.50, H*.48, W*1.15, 0, False)           # CC0 splatter, whole frame
place(acc, ink('08'), W*.25, H*.22, W*.75, 25, True)             # photographed splatter
place(acc, ink('06'), W*.80, H*.20, W*.80, -15, False)            # blown ink on paper
for f in ('36', '37', '38', '39', '40'):
    place(acc, ink(f), rng.uniform(.05, .95)*W, rng.uniform(.05, .95)*H, rng.uniform(.18, .32)*W, rng.uniform(0, 360), rng.random() < .5)
Image.fromarray((acc * 255).astype(np.uint8)).save(out)
