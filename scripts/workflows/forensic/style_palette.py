#!/home/rong/openclaw-venv/bin/python3
"""Measure a reference's palette for style.json (see EXTRACT.md step 1).

  style_palette.py REF.jpg [-k 8]

K-means in LAB on a downscaled copy; prints clusters sorted by share of frame:
hex, %, L (0-100), chroma. Roles are assigned by the reader, not here.
"""
import argparse
import numpy as np
from PIL import Image
from skimage.color import rgb2lab, lab2rgb
from sklearn.cluster import KMeans

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("-k", type=int, default=8)
a = ap.parse_args()

im = Image.open(a.ref).convert("RGB")
im.thumbnail((256, 256))
lab = rgb2lab(np.asarray(im) / 255.0).reshape(-1, 3)
km = KMeans(n_clusters=a.k, n_init=4, random_state=0).fit(lab)
share = np.bincount(km.labels_, minlength=a.k) / len(lab)
for i in np.argsort(-share):
    L, A, B = km.cluster_centers_[i]
    rgb = (np.clip(lab2rgb([[[L, A, B]]])[0, 0], 0, 1) * 255).round().astype(int)
    print(f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}  {share[i]*100:5.1f}%  L={L:5.1f}  chroma={np.hypot(A, B):5.1f}")
