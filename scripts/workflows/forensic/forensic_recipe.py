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
sys.path.insert(0, str(WF))     # face_restore, deconstruct, anime_stylize live there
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


# every forensic recipe: her shadow on the background, so she pops off it
SHADOW = {"id": "model_shadow", "kind": "drop_shadow", "z": "under", "region": "anywhere",
          "params": {"color": "$ink", "opacity": 0.5, "angle": 135, "distance": 0.03, "blur": 0.018, "spread": 0.004},
          "note": "her shadow on the background, so she pops", "enabled": True, "enhance": True, "riff": False}


def contrast_layers(on=""):
    """Every her-vs-background layer (bg_contrast.py), only the ids in `on` switched on."""
    from bg_contrast import CONTRAST_SET
    on = {x.strip() for x in (on or "").split(",") if x.strip()}
    bad = on - {L["id"] for L in CONTRAST_SET}
    if bad:
        raise SystemExit(f"unknown contrast layer {bad}; have: {', '.join(L['id'] for L in CONTRAST_SET)}")
    return [dict(L, params=dict(L["params"]), enabled=L["id"] in on) for L in CONTRAST_SET]


# ---------- create / sync ----------
def cmd_create(a):
    ref = Path(a.ref).expanduser().resolve()      # a batch folder of one style: pass its lead image
    sj = ref.with_name(f"{ref.stem} style.json")
    if not sj.exists():
        sys.exit(f"missing {sj} — write the style.json first (EXTRACT.md)")
    style = json.loads(sj.read_text())
    slug = slugify(a.name)
    layers = json.loads(Path(a.enhance).read_text()) if a.enhance else []
    for L in layers:
        L.setdefault("enabled", True); L["enhance"] = True; L.setdefault("riff", False)
        L.setdefault("z", "over"); L.setdefault("region", "anywhere"); L.setdefault("params", {})
    layers = contrast_layers(a.contrast) + layers
    if not any(L["kind"] == "drop_shadow" for L in layers):
        layers.append(dict(SHADOW, params=dict(SHADOW["params"])))
    med = style.get("medium", {})
    R = {"schema": 1, "name": slug, "refs": [str(ref)],
         "summary": a.summary or med.get("rendering_technique", ""),
         "palette": [c["hex"].lower() for c in style.get("palette", {}).get("colors", [])],
         "palettes": {"style": style_palette(style)},
         "aspect": style.get("composition_and_camera", {}).get("aspect_ratio", ""),
         # the photo IS the styled image (Instinct made it): keep its colours, no B&W/duotone
         "base": {"bw": False, "look": "paper", "edge_dissolve": 0, "palette_name": "style",
                  "note": "forensic: the source is Instinct's restyle of the photo; colours kept as-is"},
         "background": {"mode": "plate", "color": "$bg", "note": "the restyled image's own background with the subject filled in"},
         "layers": layers,
         "forensic": {"style_json": f"{slug}.style.json", "ref": f"{slug}.ref.jpg"},
         "style": style}
    GIT_RECIPES.mkdir(parents=True, exist_ok=True)
    (GIT_RECIPES / f"{slug}.json").write_text(json.dumps(R, indent=2, ensure_ascii=False))
    copy(sj, GIT_RECIPES / f"{slug}.style.json")
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(a.ref_image or ref)).convert("RGB")   # what Instinct sees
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
- **Size:** exactly the aspect ratio and orientation of `photo.jpg` (`request.json` → `deliver`),
  at the generator's largest native size. **Do not upscale or resize** the result: we do that
  here. Save as high-quality JPG (quality 95).
- The result gets split into layers (subject, background, accents), so keep the subject
  readable against the background. No text, no frame, no watermark.

{extra}## Style prompt
{prompt}

## Avoid (negative prompt)
{negative}
"""


STORY_MD = """## Story of this piece
{story}

Tell it **inside the style**: painted into the background with the same paint and light, behind
or around her. Never across her face, never as readable text.

"""
SFW_MD = """## Safe for Instagram (required)
Fully clothed as in the photo. No nudity, no nipples, no see-through fabric, no underboob; if
clothing in the photo rides up or gapes, let it cover her properly. Do not sexualise the pose.

"""


def stage(slug, photo, piece, n, story="", sfw=False, plan=None, model=None, orig=None):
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
    pw, ph = Image.open(d / "photo.jpg").size
    min_long = max(2048, max(pw, ph))          # never smaller than the photo we sent, at least 2K
    deliver = {"aspect_w_h": [pw, ph], "size": "largest native size", "upscale": False,
               "format": "jpg", "jpg_quality": 95}
    (d / "REQUEST.md").write_text(REQUEST_MD.format(piece=piece, n=n, prompt=prompt, negative=neg + (", nudity, nipples, see-through clothing, underboob" if sfw else ""),
                                                    extra=(STORY_MD.format(story=story) if story else "") +
                                                          (SFW_MD if sfw else "")))
    (d / "request.json").write_text(json.dumps({"piece": piece, "recipe": slug, "photo": str(photo),
                                                "n": n, "deliver": deliver, "story": story, "sfw": sfw,
                                                "plan": plan, "model": model, "orig": str(orig or photo),
                                                "upscale_here_to_px": min_long,     # ensure_size()
                                                "staged": time.strftime("%F %T")}, indent=2))
    return d


def results(d):
    return sorted(p for p in d.glob("result*") if p.suffix.lower() in EXTS)


def story_plan(a, photo):
    """The vibe -> one visual idea (story.py). Returns (plan, model); exits 3 if no vibe is known
    (the owner gives vibes per model per session: ask, don't invent)."""
    import vibes, story as ST
    orig = Path(a.orig).expanduser() if a.orig else photo
    model = a.model or vibes.model_of(orig) or (a.name or "").split("_")[0] or None
    if a.vibe:
        vibes.put(model, a.vibe, str(orig))        # her session if the catalog knows the photo, else her default
    if a.plan:
        txt = a.plan.strip()
        plan = json.loads(txt if txt.startswith("{") else Path(txt).read_text())   # inline JSON or a file
        return plan, model
    v = a.vibe or (vibes.get(model, str(orig)) or {}).get("vibe") if model else None
    if not v:
        print(f"NO VIBE for {model or 'this model'}: ask the owner what she gives in this session "
              "(e.g. 'freedom, powerful woman'), then pass --vibe '...' (it is saved). --no-story skips this step.")
        sys.exit(3)
    return ST.propose(photo, v, load_recipe(a.slug), model or "her", a.model_llm), model


def cmd_piece(a):
    photo = Path(a.photo).expanduser().resolve()
    piece = a.name or f"{photo.stem}__{a.slug}"
    plan, model = (None, None) if a.no_story else story_plan(a, photo)
    story = a.story
    if plan and not story:
        import story as ST
        story = ST.instinct_text(plan.get("vibe", ""), plan)
    d = stage(a.slug, photo, piece, a.n, story, a.sfw, plan, model, a.orig)
    print(f"staged {d}", flush=True)
    if a.stage_only:
        return
    t0 = time.time()
    while not (d / "DONE").exists():
        if time.time() - t0 > a.timeout:
            sys.exit(f"timeout: Instinct didn't finish {d}")
        time.sleep(10)
    build(piece, None, a.wildness, a.model_llm)


# ---------- Tensor Art fallback ----------
RESTYLE_HEAD = ("Repaint this exact photo in the style below. Keep the same person (face, identity, hair), "
                "pose, body, framing and composition; change only the look. ")


def tensor_restyle(d, n=2, strength=0.55, seed=None):
    """Instinct's generator refused (moderation) or was skipped: restyle photo.jpg ourselves with
    Tensor Art's uncensored Z-Image checkpoint (anime_stylize.py's engine — no input filter,
    ~$0.02/image). Writes result_t1.. next to Instinct's would-be results."""
    sys.path.insert(0, str(WF))
    import anime_stylize as AS
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    style = json.loads((d / "style.json").read_text())
    g = style.get("reproduction_guardrails", {})
    prompt = (RESTYLE_HEAD + g.get("style_prompt_seed", "") + " Must show: "
              + "; ".join(g.get("must_preserve", [])) + ".")
    neg = ", ".join(g.get("never_do", []) + style.get("palette", {}).get("banned_hues", []) +
                    ["different person", "changed pose", "distorted face", "extra fingers",
                     "text", "watermark", "frame border"])
    src = Image.open(d / "photo.jpg").convert("RGB")
    logd = d / "_tensor"
    logd.mkdir(exist_ok=True)
    base = seed if seed is not None else int(time.time()) % 100000

    def one(i):
        try:
            im = AS.anime_stylize(src, prompt, neg, strength, 5, 30, str(logd), AS.MODEL_DEFAULT, base + 7919 * i)
        except Exception as e:                 # one failed render must not sink the others
            print(f"  tensor render {i + 1} failed: {str(e)[:200]}", flush=True)
            return False
        if im is not None:
            im.save(d / f"result_t{i + 1}.jpg", quality=95)
        return im is not None
    with ThreadPoolExecutor(n) as ex:
        ok = sum(ex.map(one, range(n)))
    print(f"tensor fallback: {ok}/{n} results (strength {strength})", flush=True)
    return ok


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


def ensure_size(d, chosen, req):
    """Instinct delivers the generator's native size (~1.5K) and is told not to enlarge: Real-ESRGAN it here
    (Replicate, ~$0.005) so her face and the print size hold up. Never blocks the piece."""
    from PIL import Image
    want = req.get("upscale_here_to_px") or req.get("deliver", {}).get("min_long_edge_px", 2048)
    with Image.open(chosen) as im:
        have = max(im.size)
    if have >= want * 0.95:
        return chosen
    out = d / f"up_{chosen.stem}.jpg"
    if not out.exists() or out.stat().st_mtime < chosen.stat().st_mtime:
        try:
            import io
            import upscale_replicate as UP
            data = UP.upscale_one(chosen, 2 if want <= have * 2.2 else 4)
            im = Image.open(io.BytesIO(data)).convert("RGB")
            if max(im.size) > want:
                im.thumbnail((want, want), Image.LANCZOS)
            im.save(out, quality=95)
        except Exception as e:
            print(f"upscale failed ({str(e)[:200]}) — keeping {have}px", flush=True)
            return chosen
    print(f"upscaled {chosen.name}: {have}px was under the requested {want}px", flush=True)
    return out


def build(piece, pick, wildness, model="sonnet", strength=0.55, no_face=False):
    d = INBOX / piece
    req = json.loads((d / "request.json").read_text())
    R = load_recipe(req["recipe"])
    if not pick and not results(d):          # Instinct blocked / returned nothing -> our own restyle
        print("no Instinct results" + (" (NOTES: " + (d / "NOTES.md").read_text().strip()[:200] + ")"
                                       if (d / "NOTES.md").exists() else "") + " — Tensor Art fallback", flush=True)
        tensor_restyle(d, req.get("n", 2), strength)
    if pick:
        chosen, why = d / pick, "picked by hand"
    else:
        chosen, why = review(d, R["style"], model)
    if chosen is None:
        notes = (d / "NOTES.md").read_text() if (d / "NOTES.md").exists() else "no results"
        sys.exit(f"no restyle for {piece} (Instinct and Tensor Art both failed): {notes}")
    print(f"picked {chosen.name}: {why}", flush=True)
    chosen = ensure_size(d, chosen, req)
    face = None
    if not no_face:          # generators "beautify" her into someone else: put her real face back
        import face_restore as FR
        face = FR.restore(d / "photo.jpg", chosen, d / f"face_restore_{chosen.stem}", review=True, model=model)
        if face["accepted"]:
            chosen = Path(face["restored"])
            print(f"face restored ({face.get('review', {}).get('note', '')})", flush=True)
        else:
            print(f"face restore rejected — keeping the generated face: {face['fail']}", flush=True)
    subprocess.run([PY, str(WF / "layer_compose.py"), "init", "--photo", str(chosen),
                    "--recipe", req["recipe"], "--name", piece, "--wildness", str(wildness),
                    "--context", (f"Story of this piece (the riffs must serve it): {req['story']} " if req.get("story") else "") +
                                 ("For Instagram: nothing sexual, no nudity." if req.get("sfw") else "")], check=True)
    if req.get("plan"):        # the story step: her vibe as an object + themed backgrounds (story.py)
        import story as ST
        ST.apply(PIECES / piece, req["plan"], R)
    (PIECES / piece / "forensic.json").write_text(json.dumps(
        {**req, "picked": str(chosen), "why": why, "face_restore": face,
         "results": [str(p) for p in results(d)]}, indent=2))


def cmd_build(a):
    if a.engine == "tensor":
        tensor_restyle(INBOX / a.piece, json.loads((INBOX / a.piece / "request.json").read_text()).get("n", 2),
                       a.strength)
    build(a.piece, a.pick, a.wildness, a.model, a.strength, a.no_face)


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
    c.add_argument("--enhance"); c.add_argument("--contrast", default="", help="her-vs-background layers to switch on, e.g. bg_cool,her_warm"); c.add_argument("--summary")
    c.add_argument("--ref-image", help="send this image instead of REF (cleaned / SFW crop of it)")
    sy = sub.add_parser("sync"); sy.add_argument("slugs", nargs="*")
    p = sub.add_parser("piece"); p.add_argument("slug"); p.add_argument("--photo", required=True)
    p.add_argument("--name"); p.add_argument("--n", type=int, default=2)
    p.add_argument("--wildness", type=float, default=0.4); p.add_argument("--stage-only", action="store_true")
    p.add_argument("--story", default="", help="what this piece says: goes to Instinct and to the riffs")
    p.add_argument("--sfw", action="store_true", help="Instagram-safe: clothing rules in the request and the riffs")
    p.add_argument("--timeout", type=int, default=7200); p.add_argument("--model-llm", default="sonnet")
    p.add_argument("--model", help="the person in the photo (default: from the _photos folder or --name)")
    p.add_argument("--vibe", help="what she gives in this session (saved to the photo catalog for next time)")
    p.add_argument("--orig", help="the original photo, when --photo is a prepared copy (finds her session)")
    p.add_argument("--plan", help="story plan JSON (file or text) instead of asking the planner")
    p.add_argument("--no-story", action="store_true", help="skip the vibe/story step")
    b = sub.add_parser("build"); b.add_argument("piece"); b.add_argument("--pick")
    b.add_argument("--wildness", type=float, default=0.4); b.add_argument("--model", default="sonnet")
    b.add_argument("--engine", choices=["auto", "tensor"], default="auto",
                   help="tensor = (re)generate with Tensor Art now, even if Instinct delivered")
    b.add_argument("--strength", type=float, default=0.55, help="Tensor Art denoise (pose-fidelity dial)")
    b.add_argument("--no-face", action="store_true", help="skip putting her real face back (face_restore.py)")
    s = sub.add_parser("status"); s.add_argument("piece")
    a = ap.parse_args()
    if a.cmd == "sync":
        return sync(a.slugs or None)
    {"create": cmd_create, "piece": cmd_piece, "build": cmd_build, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
