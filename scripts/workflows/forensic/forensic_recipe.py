#!/home/rong/openclaw-venv/bin/python3
"""Forensic recipe: reference -> style.json -> Instinct sample image -> layer recipe.
Full flow + trigger phrase: scripts/workflows/forensic/PIPELINE.md.

  forensic_recipe.py request REF [--name SLUG] [--n 2]   # stage the generation request for Instinct
  forensic_recipe.py status  SLUG                         # what Instinct has sent back
  forensic_recipe.py finish  SLUG [--pick FILE ...] [--enhance layers.json] [--model sonnet]
  forensic_recipe.py try     SLUG --photo PHOTO [--wildness 0.4]   # one compose piece on a photo

`request` needs `<ref stem> style.json` next to REF (written by Claude per EXTRACT.md).
`finish` deconstructs the sample image(s) together with the original ref into
shared/deconstruct/recipes/<slug>.json, installs the style.json palette as the recipe's
first named palette ("style"), embeds the style.json, and appends enhancement layers.
"""
import argparse, json, re, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WF = HERE.parent
PY = sys.executable
SHARED = Path.home() / ".openclaw/workspace/shared"
INBOX = SHARED / "send-to-instinct" / "forensic"
RECIPES = SHARED / "deconstruct" / "recipes"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def style_path(ref: Path) -> Path:
    return ref.with_name(f"{ref.stem} style.json")


def copy(src, dst):
    shutil.copyfile(src, dst)           # 9p/drvfs: copy2 fails on utime/chmod


# ---------- request ----------
REQUEST_MD = """# Forensic sample image: {slug}

Instinct, please make **{n} images** in the style described below and save them in this
folder as `result_1.jpg` ... `result_{n}.jpg` (PNG is fine too). Then create an empty
file named `DONE`. If something blocks you, write the reason into `NOTES.md` instead.

- **Style reference image:** `{ref_name}`. Use it as the image/style reference if your
  generator accepts one; otherwise go by the text alone.
- **Full style spec:** `style.json`. Everything in `must_preserve` must be visible in
  the result, and nothing in `never_do` may appear.
- **Aspect ratio:** {aspect}. Make it as large as the generator allows (at least 1536px
  on the long edge).
- **Subject:** {subject}
- **Why the image is needed:** it gets split into layers (subject, background, texture,
  accents), so the subject should stand out clearly from the background
  (the style's own edge treatment is fine) and the texture/accent marks should be easy to read. Do not add text or a frame.

## Prompt
{prompt}

## Avoid (negative prompt)
{negative}
"""


def cmd_request(a):
    ref = Path(a.ref).expanduser().resolve()
    sj = style_path(ref)
    if not sj.exists():
        sys.exit(f"missing {sj} — write the style.json first (EXTRACT.md)")
    style = json.loads(sj.read_text())
    slug = a.name or slugify(ref.stem)
    d = INBOX / slug
    d.mkdir(parents=True, exist_ok=True)
    copy(ref, d / f"ref{ref.suffix.lower()}")
    copy(sj, d / "style.json")
    g = style.get("reproduction_guardrails", {})
    seed = g.get("style_prompt_seed", "")
    keep = "; ".join(g.get("must_preserve", []))
    prompt = f"{seed}\n\n{a.subject}. Must show: {keep}."
    neg = ", ".join(g.get("never_do", []) + [h if re.search(r"tone|neutral|white|black", h) else f"{h} tones" for h in style.get("palette", {}).get("banned_hues", [])]
                    + ["text", "watermark", "signature", "frame border"])
    aspect = style.get("composition_and_camera", {}).get("aspect_ratio", "same as the reference")
    (d / "REQUEST.md").write_text(REQUEST_MD.format(
        slug=slug, n=a.n, ref_name=f"ref{ref.suffix.lower()}", aspect=aspect,
        subject=a.subject, prompt=prompt, negative=neg))
    (d / "request.json").write_text(json.dumps({
        "slug": slug, "ref": str(ref), "style_json": str(sj), "n": a.n,
        "prompt": prompt, "negative": neg, "aspect": aspect}, indent=2))
    print(f"staged {d}\nFinal: {d / 'REQUEST.md'}")


# ---------- status ----------
def results(slug):
    d = INBOX / slug
    return sorted(p for p in d.glob("result*") if p.suffix.lower() in EXTS) if d.exists() else []


def cmd_status(a):
    d = INBOX / a.slug
    if not d.exists():
        sys.exit(f"no request {d}")
    r = results(a.slug)
    print(f"{d}\n done={'yes' if (d / 'DONE').exists() else 'no'}  results={len(r)}")
    for p in r:
        print("  ", p.name)
    if (d / "NOTES.md").exists():
        print("NOTES:", (d / "NOTES.md").read_text().strip())


# ---------- finish ----------
def _lum(h):
    return 0.3 * int(h[1:3], 16) + 0.59 * int(h[3:5], 16) + 0.11 * int(h[5:7], 16)


def _mix(a, b, t):
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))


def style_palette(style):
    """style.json colours -> layer_compose roles (ink bg smoke ghost skin mid key accent)."""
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
    accent = max(acc, key=_lum) if len(acc) > 1 else acc[0]
    return {"ink": dark, "bg": ground, "smoke": surface, "ghost": _mix(surface, mid, 0.5),
            "skin": _mix(dark, mid, 0.6), "mid": mid, "key": key, "accent": accent,
            "accent2": min(acc, key=_lum)}


def cmd_finish(a):
    req = json.loads((INBOX / a.slug / "request.json").read_text())
    picks = [INBOX / a.slug / p for p in a.pick] if a.pick else results(a.slug)
    if not picks:
        sys.exit("no result images yet — run status")
    ref = Path(req["ref"])
    style = json.loads(Path(req["style_json"]).read_text())
    if not a.skip_deconstruct:
        subprocess.run([PY, str(WF / "deconstruct.py"), "--ref", *map(str, picks), str(ref),
                        "--name", a.slug, "--model", a.model, "--force"], check=True)
    rp = RECIPES / f"{a.slug}.json"
    R = json.loads(rp.read_text())
    pal = style_palette(style)
    if pal:
        R["palettes"] = {"style": pal, **{k: v for k, v in (R.get("palettes") or {}).items() if k != "style"}}
        R.setdefault("base", {})["palette_name"] = "style"
        R["palette"] = [c["hex"].lower() for c in style["palette"]["colors"]]
    R["style"] = style
    R["forensic"] = {"style_json": req["style_json"], "samples": [str(p) for p in picks],
                     "ref": str(ref), "request": str(INBOX / a.slug / "REQUEST.md")}
    if a.enhance:
        add = json.loads(Path(a.enhance).read_text())
        ids = {L["id"] for L in R["layers"]}
        for L in add:
            L.setdefault("enabled", True); L["enhance"] = True; L.setdefault("riff", False)
            if L["id"] in ids:
                R["layers"] = [L if x["id"] == L["id"] else x for x in R["layers"]]
            else:
                R["layers"].append(L)
    rp.write_text(json.dumps(R, indent=2, ensure_ascii=False))
    n_enh = sum(1 for L in R["layers"] if L.get("enhance"))
    print(f"recipe {rp}  ({len(R['layers'])} layers, {n_enh} enhancement, palette 'style')")
    print(f"Final: {RECIPES / (a.slug + '__breakdown.jpg')}")


# ---------- try ----------
def cmd_try(a):
    subprocess.run([PY, str(WF / "layer_compose.py"), "init", "--photo", a.photo,
                    "--recipe", a.slug, "--wildness", str(a.wildness)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("request"); r.add_argument("ref"); r.add_argument("--name")
    r.add_argument("--n", type=int, default=2)
    r.add_argument("--subject", default="A single woman, three-quarter-length portrait, "
                   "the same pose and framing as the reference image, tasteful and non-explicit")
    s = sub.add_parser("status"); s.add_argument("slug")
    f = sub.add_parser("finish"); f.add_argument("slug"); f.add_argument("--pick", nargs="*")
    f.add_argument("--enhance", help="JSON list of extra layers (layer_compose schema)")
    f.add_argument("--model", default="sonnet")
    f.add_argument("--skip-deconstruct", action="store_true", help="only re-merge style/enhance")
    t = sub.add_parser("try"); t.add_argument("slug"); t.add_argument("--photo", required=True)
    t.add_argument("--wildness", type=float, default=0.4)
    a = ap.parse_args()
    {"request": cmd_request, "status": cmd_status, "finish": cmd_finish, "try": cmd_try}[a.cmd](a)


if __name__ == "__main__":
    main()
