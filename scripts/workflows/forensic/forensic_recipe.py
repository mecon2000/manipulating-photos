#!/home/rong/openclaw-venv/bin/python3
"""Forensic recipes: a reference's style.json becomes a /compose recipe; each piece made
with it asks Instinct to restyle the photo, then splits the result into layers.
Full flow + trigger phrase: scripts/workflows/forensic/PIPELINE.md.

  forensic_recipe.py create REF --name SLUG [--enhance enh.json] [--summary "..."]
      REF needs `<ref stem> style.json` beside it (Claude writes it per EXTRACT.md).
      Saves the recipe in git (scripts/workflows/recipes/<slug>.{json,style.json,ref.jpg}) and
      installs it into shared/deconstruct/recipes/ so /compose -> New lists it.
  forensic_recipe.py sync [SLUG ...]          # git copy -> shared (all when none given)
  forensic_recipe.py piece SLUG --photo P [--name PIECE] [--n 2] [--wildness 0.4]
                          [--stage-only] [--timeout 7200]
      Stages shared/send-to-instinct/forensic/<piece>/ (one folder per piece, so several
      pieces run at once), waits for Instinct's DONE, then `build`.
  forensic_recipe.py build PIECE [--pick result_2.jpg] [--wildness 0.4]
      Review (Claude picks the best result vs the guardrails, unless --pick) ->
      layer_compose init on the picked image: subject + clean background plate +
      the recipe's enhancement layers + riffs.
  forensic_recipe.py status PIECE
"""
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WF = HERE.parent
PY = sys.executable
GIT_RECIPES = WF / "recipes"          # all layer recipes are in git here (recipe_git.py)
SHARED = Path.home() / ".openclaw/workspace/shared"
INBOX = SHARED / "send-to-instinct" / "forensic"
RECIPES = SHARED / "deconstruct" / "recipes"
PIECES = SHARED / "deconstruct" / "pieces"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def copy(src, dst):
    shutil.copyfile(src, dst)           # 9p/drvfs: copy2 fails on utime/chmod


# ---------- palette ----------
def _lum(h):
    return 0.3 * int(h[1:3], 16) + 0.59 * int(h[3:5], 16) + 0.11 * int(h[5:7], 16)


def _mix(a, b, t):
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def style_palette(style):
    """style.json colours -> layer_compose roles (ink bg smoke ghost skin mid key accent accent2)."""
    cols = style.get("palette", {}).get("colors", [])
    by = {}
    for c in cols:
        by.setdefault(c["role"], []).append(c["hex"].lower())
    allh = [c["hex"].lower() for c in cols]
    if not allh:
        return {}
    dark = min(allh, key=_lum)
    ground = (by.get("ground") or [dark])[0]
    surface = (by.get("surface") or [ground])[0]
    mid = (by.get("primary_ink") or [max(allh, key=_lum)])[0]
    key = (by.get("secondary_ink") or [mid])[0]
    if _lum(key) < _lum(mid):
        mid, key = key, mid
    acc = by.get("accent") or [key]
    return {"ink": dark, "bg": ground, "smoke": surface, "ghost": _mix(surface, mid, 0.5),
            "skin": _mix(dark, mid, 0.6), "mid": mid, "key": key,
            "accent": max(acc, key=_lum), "accent2": min(acc, key=_lum)}


# ---------- create / sync ----------
def cmd_create(a):
    ref = Path(a.ref).expanduser().resolve()
    sj = ref.with_name(f"{ref.stem} style.json")
    if not sj.exists():
        sys.exit(f"missing {sj} — write the style.json first (EXTRACT.md)")
    style = json.loads(sj.read_text())
    slug = slugify(a.name)
    layers = json.loads(Path(a.enhance).read_text()) if a.enhance else []
    for L in layers:
        L.setdefault("enabled", True); L["enhance"] = True; L.setdefault("riff", False)
        L.setdefault("z", "over"); L.setdefault("region", "anywhere"); L.setdefault("params", {})
    med = style.get("medium", {})
    R = {"schema": 1, "name": slug, "refs": [str(ref)],
         "summary": a.summary or med.get("rendering_technique", ""),
         "palette": [c["hex"].lower() for c in style.get("palette", {}).get("colors", [])],
         "palettes": {"style": style_palette(style)},
         "aspect": style.get("composition_and_camera", {}).get("aspect_ratio", ""),
         # the photo IS the styled image (Instinct made it): keep its colours, no B&W/duotone
         "base": {"bw": False, "look": "paper", "edge_dissolve": 0, "palette_name": "style",
                  "note": "forensic: the source is Instinct's restyle of the photo; colours kept as-is"},
         "background": {"mode": "plate", "note": "the restyled image's own background with the subject filled in"},
         "layers": layers,
         "forensic": {"style_json": f"{slug}.style.json", "ref": f"{slug}.ref.jpg"},
         "style": style}
    GIT_RECIPES.mkdir(parents=True, exist_ok=True)
    (GIT_RECIPES / f"{slug}.json").write_text(json.dumps(R, indent=2, ensure_ascii=False))
    copy(sj, GIT_RECIPES / f"{slug}.style.json")
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(ref)).convert("RGB")
    im.thumbnail((1024, 1024))
    im.save(GIT_RECIPES / f"{slug}.ref.jpg", quality=88)
    sync([slug])
    print(f"recipe {slug}: {len(layers)} enhancement layers\nFinal: {RECIPES / (slug + '.json')}")


def sync(slugs=None):
    for f in sorted(GIT_RECIPES.glob("*.json")):
        slug = f.stem
        if slug.endswith(".style") or (slugs and slug not in slugs):
            continue
        RECIPES.mkdir(parents=True, exist_ok=True)
        copy(f, RECIPES / f"{slug}.json")
        if (GIT_RECIPES / f"{slug}.ref.jpg").exists():     # /compose thumb = the reference
            copy(GIT_RECIPES / f"{slug}.ref.jpg", RECIPES / f"{slug}__breakdown.jpg")
        print("synced", slug)


def load_recipe(slug):
    p = GIT_RECIPES / f"{slug}.json"
    if not p.exists():
        p = RECIPES / f"{slug}.json"
    R = json.loads(p.read_text())
    if not R.get("forensic"):
        sys.exit(f"{slug} is not a forensic recipe")
    return R


# ---------- piece: request ----------
REQUEST_MD = """# Forensic restyle: {piece}

Instinct, please **restyle the photo `photo.jpg`** in the style described below. Make
**{n} versions** and save them in this folder as `result_1.jpg` ... `result_{n}.jpg`
(PNG is fine too). Then create an empty file named `DONE`. If something blocks you,
write the reason into `NOTES.md` and still create `DONE`.

- **Keep from the photo:** the same person (face, identity, hair), pose, body, framing
  and composition. Only the *look* changes.
- **Style:** `style.json` is the full spec. Everything in `must_preserve` must be visible
  in the result, and nothing in `never_do` may appear. `ref.jpg` is the style reference
  image (use it as a style/image reference if your generator supports one). Take nothing
  from its content.
- **Size:** the same aspect ratio as `photo.jpg`, as large as the generator allows (at
  least 1536px on the long edge).
- The result gets split into layers (subject, background, accents), so keep the subject
  readable against the background. No text, no frame, no watermark.

## Style prompt
{prompt}

## Avoid (negative prompt)
{negative}
"""


def stage(slug, photo, piece, n):
    R = load_recipe(slug)
    style = R["style"]
    d = INBOX / piece
    d.mkdir(parents=True, exist_ok=True)
    for f in ["DONE", "NOTES.md", *results(d)]:      # a re-request never reuses old results
        (d / f).unlink(missing_ok=True)
    from PIL import Image, ImageOps
    ImageOps.exif_transpose(Image.open(photo)).convert("RGB").save(d / "photo.jpg", quality=95)
    copy(GIT_RECIPES / R["forensic"]["ref"], d / "ref.jpg")
    (d / "style.json").write_text(json.dumps(style, indent=2, ensure_ascii=False))
    g = style.get("reproduction_guardrails", {})
    prompt = g.get("style_prompt_seed", "") + "\n\nMust show: " + "; ".join(g.get("must_preserve", [])) + "."
    neg = ", ".join(g.get("never_do", []) +
                    [h if re.search(r"tone|neutral|white|black", h) else f"{h} tones"
                     for h in style.get("palette", {}).get("banned_hues", [])] +
                    ["text", "watermark", "signature", "frame border"])
    (d / "REQUEST.md").write_text(REQUEST_MD.format(piece=piece, n=n, prompt=prompt, negative=neg))
    (d / "request.json").write_text(json.dumps({"piece": piece, "recipe": slug, "photo": str(photo),
                                                "n": n, "staged": time.strftime("%F %T")}, indent=2))
    return d


def results(d):
    return sorted(p for p in d.glob("result*") if p.suffix.lower() in EXTS)


def cmd_piece(a):
    photo = Path(a.photo).expanduser().resolve()
    piece = a.name or f"{photo.stem}__{a.slug}"
    d = stage(a.slug, photo, piece, a.n)
    print(f"staged {d}", flush=True)
    if a.stage_only:
        return
    t0 = time.time()
    while not (d / "DONE").exists():
        if time.time() - t0 > a.timeout:
            sys.exit(f"timeout: Instinct didn't finish {d}")
        time.sleep(10)
    build(piece, None, a.wildness, a.model)


# ---------- build ----------
PICK_PROMPT = """You are judging {n} restyles of one photo against a style spec.
Spec (must_preserve / never_do): {guard}
Also required: same person, pose and framing as the original photo {photo}.
Candidates: {cands}
Read every image. Reply ONLY JSON: {{"pick": <1-based index>, "why": "<one line>", "all_fail": true|false}}"""


def review(d, style, model):
    rs = results(d)
    if len(rs) <= 1:
        return (rs[0] if rs else None), "only one result"
    sys.path.insert(0, str(WF))
    import deconstruct as D
    g = style.get("reproduction_guardrails", {})
    guard = json.dumps({k: g.get(k) for k in ("must_preserve", "never_do")})
    prompt = PICK_PROMPT.format(n=len(rs), guard=guard, photo=d / "photo.jpg",
                                cands=", ".join(f"{i + 1}={p}" for i, p in enumerate(rs)))
    try:
        r = subprocess.run([D.claude_bin(), "-p", prompt, "--model", model, "--allowedTools", "Read",
                            "--add-dir", str(d), "--output-format", "text"],
                           capture_output=True, text=True, timeout=600, env=D._env(), cwd=str(d))
        j = json.loads(re.search(r"\{.*\}", r.stdout, re.S).group(0))
        return rs[max(1, min(len(rs), int(j["pick"]))) - 1], j.get("why", "")
    except Exception as e:                       # review is a nicety — never block the piece
        return rs[0], f"review failed ({e}); took result 1"


def build(piece, pick, wildness, model="sonnet"):
    d = INBOX / piece
    req = json.loads((d / "request.json").read_text())
    R = load_recipe(req["recipe"])
    if pick:
        chosen, why = d / pick, "picked by hand"
    else:
        chosen, why = review(d, R["style"], model)
    if chosen is None:
        notes = (d / "NOTES.md").read_text() if (d / "NOTES.md").exists() else "no results"
        sys.exit(f"Instinct returned nothing for {piece}: {notes}")
    print(f"picked {chosen.name}: {why}", flush=True)
    subprocess.run([PY, str(WF / "layer_compose.py"), "init", "--photo", str(chosen),
                    "--recipe", req["recipe"], "--name", piece, "--wildness", str(wildness)], check=True)
    (PIECES / piece / "forensic.json").write_text(json.dumps(
        {**req, "picked": str(chosen), "why": why, "results": [str(p) for p in results(d)]}, indent=2))


def cmd_build(a):
    build(a.piece, a.pick, a.wildness, a.model)


def cmd_status(a):
    d = INBOX / a.piece
    if not d.exists():
        sys.exit(f"no request {d}")
    print(f"{d}\n done={'yes' if (d / 'DONE').exists() else 'no'}  results={len(results(d))}  "
          f"piece={'yes' if (PIECES / a.piece / 'piece.json').exists() else 'no'}")
    if (d / "NOTES.md").exists():
        print("NOTES:", (d / "NOTES.md").read_text().strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create"); c.add_argument("ref"); c.add_argument("--name", required=True)
    c.add_argument("--enhance"); c.add_argument("--summary")
    sy = sub.add_parser("sync"); sy.add_argument("slugs", nargs="*")
    p = sub.add_parser("piece"); p.add_argument("slug"); p.add_argument("--photo", required=True)
    p.add_argument("--name"); p.add_argument("--n", type=int, default=2)
    p.add_argument("--wildness", type=float, default=0.4); p.add_argument("--stage-only", action="store_true")
    p.add_argument("--timeout", type=int, default=7200); p.add_argument("--model", default="sonnet")
    b = sub.add_parser("build"); b.add_argument("piece"); b.add_argument("--pick")
    b.add_argument("--wildness", type=float, default=0.4); b.add_argument("--model", default="sonnet")
    s = sub.add_parser("status"); s.add_argument("piece")
    a = ap.parse_args()
    if a.cmd == "sync":
        return sync(a.slugs or None)
    {"create": cmd_create, "piece": cmd_piece, "build": cmd_build, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
