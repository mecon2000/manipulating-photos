#!/home/rong/openclaw-venv/bin/python3
"""Put the REAL face back onto a stylized/generated image, with checks and a Claude review
that can reject it. Used by forensic pieces (generators "beautify" her into someone else).

  face_restore.py --source PHOTO --stylized GEN.jpg --out-dir DIR [--no-review]

The four ways this usually goes wrong, and what each does here:
  angle     the generator turned/tilted the head -> a 2D warp can't fix yaw/pitch.
            Fix: piecewise-affine warp over the 468-point mesh (follows the target's
            geometry). Check: yaw/pitch difference + landmark residual; big -> reject.
  contrast  stylized faces are far punchier than the photo's.
            Fix: full histogram (CDF) match of L to the stylized face, not mean/std.
            Check: std + 5-95% span ratio of L, composite vs stylized face.
  colour    the photo's skin tone bleeds through.
            Fix: chroma is REPLACED, not shifted: a/b come from an L->(a,b) lookup built
            from the stylized face itself. Check: mean a/b distance to the stylized face.
  mask      ellipses grab hair/shoulder (ghost limbs) or miss the jaw.
            Fix: face-oval polygon from the target mesh, minus the target's hair.
            Check: hair-covered share, seam gradient on the mask edge.
Then Claude (claude -p, subscription) looks at original / generated / restored crops and
must say "accept". Any failed check or a reject -> the generated face is kept.
Writes DIR/restored.jpg (only when accepted), sheet.jpg, mask.png, report.json.
"""
import argparse, json, re, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import face_align as FA

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LIMITS = {"yaw": 0.18, "pitch": 0.10, "residual": 0.10, "contrast": (0.78, 1.28),
          "bleed": 9.0, "seam": 1.7, "hair_cover": 0.35}


def lab(rgb):
    return cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)


def pose(m):
    """Rough yaw/pitch from the mesh, in face-relative units (comparable across images)."""
    eye = m[263] - m[33]
    ex = eye / (np.linalg.norm(eye) + 1e-6)
    ey = np.array([-ex[1], ex[0]])
    w = abs(np.dot(m[454] - m[234], ex)) + 1e-6
    h = abs(np.dot(m[152] - m[10], ey)) + 1e-6
    yaw = (np.dot(m[1] - m[234], ex) - np.dot(m[454] - m[1], ex)) / w
    pitch = np.dot(m[1] - (m[33] + m[263]) / 2, ey) / h
    return float(yaw), float(pitch), w, h


def residual(ms, mt):
    """Landmark misfit left after the best similarity transform, / face height."""
    M, _ = cv2.estimateAffinePartial2D(ms, mt, method=cv2.LMEDS)
    p = ms @ M[:, :2].T + M[:, 2]
    return float(np.sqrt(((p - mt) ** 2).sum(1)).mean() / (np.linalg.norm(mt[152] - mt[10]) + 1e-6)), M


def mesh_warp(src, ms, mt, size_wh, M):
    """Similarity-warped source everywhere, piecewise-affine (mesh) inside the face hull."""
    from scipy.spatial import Delaunay
    W, H = size_wh
    out = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    tri = Delaunay(mt).simplices
    for t in tri:
        d, s = mt[t].astype(np.float32), ms[t].astype(np.float32)
        x, y, w, h = cv2.boundingRect(d)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w + 1, W), min(y + h + 1, H)
        if x1 <= x0 or y1 <= y0:
            continue
        A = cv2.getAffineTransform(s, (d - [x0, y0]).astype(np.float32))
        patch = cv2.warpAffine(src, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT)
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(m, np.round(d - [x0, y0]).astype(np.int32), 1)
        out[y0:y1, x0:x1][m > 0] = patch[m > 0]
    return out


def cdf_match(src, dst, sel):
    """Map src values so their distribution inside sel equals dst's (contrast + key)."""
    q = np.linspace(0, 100, 257)
    sq, dq = np.percentile(src[sel], q), np.percentile(dst[sel], q)
    sq = np.maximum.accumulate(sq + np.arange(257) * 1e-4)
    return np.interp(src, sq, dq)


def ab_lookup(Lt, at, bt, sel):
    """L -> (a, b) from the stylized face: the restored face gets ITS colours, none of hers."""
    bins = np.clip(Lt[sel].astype(int), 0, 255)
    cnt = np.bincount(bins, minlength=256)
    have = cnt > 5
    if have.sum() < 3:
        return np.full(256, np.median(at[sel])), np.full(256, np.median(bt[sel]))
    out = []
    for ch in (at, bt):
        s = np.bincount(bins, ch[sel], minlength=256)
        v = np.zeros(256)
        v[have] = s[have] / cnt[have]
        v = np.interp(np.arange(256), np.flatnonzero(have), v[have])
        out.append(np.convolve(np.pad(v, 6, mode="edge"), np.ones(13) / 13, "valid"))   # smooth
    return out[0], out[1]


DETAIL_GAIN = 0.9      # her own fine structure kept on top of the matched base tones
GRAIN_GAIN = 1.0       # the painting's fine texture laid over the face


def pyramid_blend(a, b, mask, levels=5):
    """Laplacian-pyramid blend (a where mask=1): low frequencies mix over a wide band,
    fine ones over a narrow one -> no tonal ring at the forehead/cheek edge."""
    ga, gb, gm = [a], [b], [mask.astype(np.float32)]
    for _ in range(levels):
        ga.append(cv2.pyrDown(ga[-1])); gb.append(cv2.pyrDown(gb[-1])); gm.append(cv2.pyrDown(gm[-1]))
    out = ga[-1] * gm[-1][..., None] + gb[-1] * (1 - gm[-1][..., None])
    for i in range(levels - 1, -1, -1):
        sz = (ga[i].shape[1], ga[i].shape[0])
        la_ = ga[i] - cv2.pyrUp(ga[i + 1], dstsize=sz)
        lb_ = gb[i] - cv2.pyrUp(gb[i + 1], dstsize=sz)
        out = cv2.pyrUp(out, dstsize=sz) + la_ * gm[i][..., None] + lb_ * (1 - gm[i][..., None])
    return np.clip(out, 0, 255)


def hair_mask(img):
    try:
        import masking
        m, _ = masking.build_mask(Image.fromarray(img), affect="hair", exclude="", feather=0)
        return np.asarray(m, np.float32) / 255
    except Exception as e:
        print(f"  hair mask unavailable ({e})")
        return np.zeros(img.shape[:2], np.float32)


def crop_box(mt, W, H, pad=0.45):
    x0, y0 = mt.min(0)
    x1, y1 = mt.max(0)
    p = pad * max(x1 - x0, y1 - y0)
    return int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(W, x1 + p)), int(min(H, y1 + p))


def sheet(src_w, gen, out, mt, path):
    H, W = gen.shape[:2]
    b = crop_box(mt, W, H)
    tiles = [(src_w, "original (aligned)"), (gen, "generated"), (out, "restored")]
    th = 420
    row = []
    for im, lab_ in tiles:
        c = Image.fromarray(im[b[1]:b[3], b[0]:b[2]].astype(np.uint8))
        row.append((c.resize((int(c.width * th / c.height), th)), lab_))
    full = Image.fromarray(out.astype(np.uint8))
    full = full.resize((int(full.width * th / full.height), th))
    row.append((full, "restored, full frame"))
    S = Image.new("RGB", (sum(r.width for r, _ in row) + 10 * len(row), th + 24), "white")
    d, x = ImageDraw.Draw(S), 0
    for im, lab_ in row:
        S.paste(im, (x, 24)); d.text((x + 4, 6), lab_, fill="black"); x += im.width + 10
    S.save(path, quality=90)


REVIEW = """You are a strict retoucher checking a face swap-back. Image: {sheet}
Panels: original photo face (aligned), the generated stylized face, the RESTORED face (real face
recoloured into the style), and the restored full frame.
Judge the RESTORED panel. Reject if ANY of these: the face looks pasted on (visible seam, edge,
halo or ghost of a second chin/shoulder/hair), its contrast or texture clearly differs from the
painting around it, any of the original photo's skin colour shows, the face angle doesn't sit on
the head, features are doubled or smeared, or it is NOT clearly more like the original person than
the generated face. Automatic checks said: {auto}
Reply ONLY JSON: {{"verdict": "accept"|"reject", "likeness_gain": 0-3, "problems": ["seam"|"contrast"|"color_bleed"|"angle"|"mask"|"doubled"|"no_gain"], "note": "<one line>"}}"""


def claude_review(sheet_path, auto, model="sonnet"):
    import deconstruct as D
    try:
        r = subprocess.run([D.claude_bin(), "-p", REVIEW.format(sheet=sheet_path, auto=json.dumps(auto)),
                            "--model", model, "--allowedTools", "Read", "--add-dir", str(Path(sheet_path).parent),
                            "--output-format", "text"], capture_output=True, text=True, timeout=600,
                           env=D._env(), cwd=str(Path(sheet_path).parent))
        return json.loads(re.search(r"\{.*\}", r.stdout, re.S).group(0))
    except Exception as e:
        return {"verdict": "reject", "problems": ["review_failed"], "note": str(e)[:200]}


def restore(source, stylized, out_dir, review=True, model="sonnet"):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    gen = np.asarray(Image.open(stylized).convert("RGB"))
    H, W = gen.shape[:2]
    src = np.asarray(Image.open(source).convert("RGB").resize((W, H), Image.LANCZOS))
    rep = {"accepted": False, "checks": {}, "fail": []}
    ms, mt = FA.mesh(src), FA.mesh(gen)
    if ms is None or mt is None:
        rep["fail"].append(f"no face in {'source' if ms is None else 'generated'}")
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2)); return rep
    ms, mt = ms[:468], mt[:468]
    ys, ps, _, _ = pose(ms); yt, pt, fw, fh = pose(mt)
    res, M = residual(ms, mt)
    c = rep["checks"]
    c["yaw_diff"], c["pitch_diff"], c["residual"] = round(abs(ys - yt), 3), round(abs(ps - pt), 3), round(res, 3)
    if c["yaw_diff"] > LIMITS["yaw"] or c["pitch_diff"] > LIMITS["pitch"]:
        rep["fail"].append("angle: generator turned the head too far for a warp")
    warped = mesh_warp(src, ms, mt, (W, H), M)

    # mask: target face oval minus target hair, eroded + feathered (sizes ∝ face)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(mt[FACE_OVAL]).astype(np.int32)], 1)
    oval = m.astype(bool)
    hair = hair_mask(gen) > 0.5
    k = max(3, int(0.03 * fh)) | 1
    m = cv2.erode(m, np.ones((k, k), np.uint8)).astype(np.float32)
    m[cv2.dilate(hair.astype(np.uint8), np.ones((k, k), np.uint8)) > 0] = 0
    c["hair_cover"] = round(float((hair & oval).sum() / max(oval.sum(), 1)), 3)
    if c["hair_cover"] > LIMITS["hair_cover"]:
        rep["fail"].append("mask: hair covers too much of the face")
    mask = cv2.GaussianBlur(m, (0, 0), max(1.0, 0.025 * fh))
    sel = mask > 0.5
    if sel.sum() < 500:
        rep["fail"].append("mask: face area too small")
        (out_dir / "report.json").write_text(json.dumps(rep, indent=2)); return rep

    # tone: CDF-match only the BASE (broad light/shadow) to the stylized face, then put her own
    # detail back -> painting's contrast without crushing eyes/lips into black blotches
    Ls, Lt = lab(warped), lab(gen)
    sb = max(1.0, 0.025 * fh)
    base = cv2.GaussianBlur(Ls[..., 0], (0, 0), sb)
    L = cdf_match(base, cv2.GaussianBlur(Lt[..., 0], (0, 0), sb), sel) + DETAIL_GAIN * (Ls[..., 0] - base)
    # texture: the painting's own fine grain/scratches (fine scale only, so no features come along)
    sg = max(0.6, 0.004 * fh)
    L = L + GRAIN_GAIN * (Lt[..., 0] - cv2.GaussianBlur(Lt[..., 0], (0, 0), sg))
    # colour: a/b REPLACED from the stylized face's own L->ab map (none of her skin tone survives)
    la, lb = ab_lookup(Lt[..., 0], Lt[..., 1], Lt[..., 2], sel)
    Li = np.clip(L, 0, 255).astype(int)
    new = np.stack([np.clip(L, 0, 255), la[Li], lb[Li]], -1)
    face = cv2.cvtColor(np.clip(new, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    out = pyramid_blend(face, gen.astype(np.float32), mask)

    Lo = lab(out)
    sd = Lo[..., 0][sel].std() / (Lt[..., 0][sel].std() + 1e-6)
    sp = np.subtract(*np.percentile(Lo[..., 0][sel], [95, 5])) / (np.subtract(*np.percentile(Lt[..., 0][sel], [95, 5])) + 1e-6)
    c["contrast_std_ratio"], c["contrast_span_ratio"] = round(float(sd), 3), round(float(sp), 3)
    lo, hi = LIMITS["contrast"]
    if not (lo <= sd <= hi and lo <= sp <= hi):
        rep["fail"].append("contrast: restored face doesn't match the painting's contrast")
    c["bleed"] = round(float(np.abs(Lo[..., 1:][sel].mean(0) - Lt[..., 1:][sel].mean(0)).sum()), 2)
    if c["bleed"] > LIMITS["bleed"]:
        rep["fail"].append("colour: original skin tone bleeds through")
    band = (mask > 0.15) & (mask < 0.85)
    g = lambda im: np.hypot(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
    c["seam"] = round(float(g(Lo[..., 0])[band].mean() / (g(Lt[..., 0])[band].mean() + 1e-6)), 3)
    if c["seam"] > LIMITS["seam"]:
        rep["fail"].append("mask: visible seam at the face edge")

    Image.fromarray((mask * 255).astype(np.uint8)).save(out_dir / "mask.png")
    sheet(warped, gen, out, mt, out_dir / "sheet.jpg")
    if review and not rep["fail"]:
        rep["review"] = claude_review(out_dir / "sheet.jpg", c, model)
        if rep["review"].get("verdict") != "accept":
            rep["fail"].append("review: " + rep["review"].get("note", "rejected"))
    rep["accepted"] = not rep["fail"]
    if rep["accepted"]:
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(out_dir / "restored.jpg", quality=95)
        rep["restored"] = str(out_dir / "restored.jpg")
    else:   # keep the attempt for a human look, but never under the accepted name
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(out_dir / "rejected.jpg", quality=92)
    (out_dir / "report.json").write_text(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True); ap.add_argument("--stylized", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--no-review", action="store_true")
    ap.add_argument("--model", default="sonnet")
    a = ap.parse_args()
    r = restore(a.source, a.stylized, a.out_dir, not a.no_review, a.model)
    print(json.dumps(r, indent=2))
    print(f"Final: {Path(a.out_dir) / ('restored.jpg' if r['accepted'] else 'sheet.jpg')}")
