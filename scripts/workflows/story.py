#!/home/rong/openclaw-venv/bin/python3
"""Story step: turn the model's VIBE (vibes.py) into one visual idea per piece.

A plan = {"story": "...", "motif": {"object", "at": [x, y], "width", "rotate", "z"},
          "backgrounds": ["scene", "scene", "scene"], "split": "where pink meets teal",
          "palette": ["colour A", "colour B"]  (optional: replaces the recipe's pink / teal in the backgrounds)}

- propose(photo, vibe, recipe)  -> plan (claude -p looks at the photo; needs the Claude login,
                                   so outside the sandbox)
- instinct_text(vibe, plan)     -> the "Story" paragraph for Instinct's REQUEST.md
- apply(piece, plan, recipe)    -> adds to the compose piece:
      story_motif   asset layer: the object, drawn the recipe's way (recipe["story"]["motif_prompt"]),
                    placed exactly (at / width / rotate; the panel has sliders)
      story_bg_N    one full-frame painted background per scene idea (backdrop kind, the recipe's
                    look); the first is on, the others are off: switch in the Layers panel

Recipes describe their own drawing style:  "story": {"motif_prompt": "{object}, ...",
    "motif_color": "#FDF6EC", "backdrop_prompt": "{scene}, ..."}  (defaults below).

    story.py propose PHOTO --vibe "..." --recipe SLUG          # prints the plan
    story.py apply PIECE --plan plan.json                       # or --propose (uses the piece's
                                                                #   photo + the vibe from vibes.py)
"""
import argparse, json, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

from PIL import Image, ImageOps

WF = Path(__file__).resolve().parent
PY = "/home/rong/openclaw-venv/bin/python3"
PIECES = Path.home() / ".openclaw/workspace/shared/deconstruct/pieces"

DEFAULT = {
    "motif_prompt": "{object}, simple bold one-colour drawing, rough hand-made strokes, isolated on "
                    "pure white background, no text, no letters",
    "motif_color": "#FDF6EC",
    "backdrop_prompt": "{scene}, painted in this style: {summary}",
}

PROMPT = """You plan the STORY of one art piece made from a photo of {model}.
Read the photo: {photo}
Her vibe, in the photographer's words: "{vibe}"
The finished piece looks like this: {summary}
One drawn object will be added, rendered as: "{motif_style}".

Return ONLY a JSON object, no prose:
{{"story": "one sentence: what this piece says, tied to her pose and the vibe",
  "motif": {{"object": "ONE simple, readable object that carries the vibe AND fits this pose (examples that worked: a crown above her head, wings behind spread arms, fireworks around a raised fist, a snapping chain, a victor's laurel, birds rising from smoke). No text, nothing sexual.",
            "at": [x, y],   // its centre, fractions of the frame (0..1), where it reads best
            "width": 0.3,   // fraction of the frame width (0.15..1.2)
            "rotate": 0,    // degrees, -30..30
            "z": "under"}}, // "under" = behind her (usual); "over" only if it never touches her face
  "backgrounds": ["3 different background scenes that fit the story, short phrases (e.g. 'vast evening sky with towering clouds', 'packed arena with floodlights')"],
  "split": "where the two colour sides meet - not a plain vertical line through the middle: e.g. 'diagonal from the top-right corner to the bottom-left, about 25 degrees'"}}
Rules: never place the object over her eyes or mouth. Keep it clean enough for Instagram."""


def style(recipe: dict) -> dict:
    return {**DEFAULT, **(recipe.get("story") or {})}


def _json(txt):
    m = re.search(r"\{.*\}", re.sub(r"//[^\n]*", "", txt), re.S)
    if not m:
        raise ValueError("no JSON in the planner's answer: " + txt[-300:])
    return json.loads(m.group(0))


def propose(photo, vibe, recipe, model_name="her", model="sonnet") -> dict:
    import riff
    st = style(recipe)
    tmp = Path(tempfile.mkdtemp(prefix="story_"))
    try:
        im = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
        im.thumbnail((1280, 1280))
        p = tmp / "photo.jpg"
        im.save(p, quality=90)
        prompt = PROMPT.format(photo=p, model=model_name, vibe=vibe, summary=recipe.get("summary", ""),
                               motif_style=st["motif_prompt"])
        r = subprocess.run([riff.claude_bin(), "-p", prompt, "--model", model, "--allowedTools", "Read",
                            "--add-dir", str(tmp), "--output-format", "text"],
                           capture_output=True, text=True, timeout=600, env=riff._env(), cwd=str(tmp))
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout)[-400:])
        plan = _json(r.stdout)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    plan["vibe"] = vibe
    return plan


def instinct_text(vibe, plan) -> str:
    t = f"{vibe} {plan.get('story', '')}".strip()
    if plan.get("backgrounds"):
        t += (f" Instead of the usual background, paint: {plan['backgrounds'][0]} (in the same paint, "
              "drips and swipes as the style; no readable text).")
    if plan.get("split"):
        t += (f" The line where the two colour sides meet is NOT a vertical line through the middle here: "
              f"{plan['split']}. The coloured lights on her follow the same line.")
    return t


def layers(plan, recipe, seed=1) -> list[dict]:
    st, out = style(recipe), []
    m = plan.get("motif") or {}
    if m.get("object"):
        at = m.get("at") or [0.5, 0.15]
        out.append({"id": "story_motif", "theme": "story", "kind": "asset", "z": m.get("z", "under"),
                    "region": "anywhere", "enabled": True, "riff": False, "seed": seed,
                    "note": f"story: {plan.get('story', '')}",
                    "params": {"prompt": st["motif_prompt"].format(object=m["object"]), "tint": True,
                               "color": st.get("motif_color", "#FDF6EC"), "opacity": 0.95,
                               "at": f"{float(at[0]):.3f},{float(at[1]):.3f}",
                               "width": float(m.get("width", 0.3)), "rotate": float(m.get("rotate", 0))}})
    bp = st["backdrop_prompt"]
    pal = plan.get("palette") or []
    if len(pal) == 2:      # this piece's own two colours replace the recipe's pink / teal
        for old, new in (("hot-pink", pal[0]), ("pink", pal[0]), ("teal-cyan", pal[1]), ("teal", pal[1])):
            bp = bp.replace(old, new)
    for i, scene in enumerate(plan.get("backgrounds") or [], 1):
        out.append({"id": f"story_bg_{i}", "theme": "story", "kind": "backdrop", "z": "under",
                    "region": "anywhere", "enabled": i == 1, "riff": False, "seed": seed + i,
                    "note": f"background: {scene}",
                    "params": {"prompt": bp.format(scene=scene, summary=recipe.get("summary", "")),
                               "literal": True, "bg_seed": seed + i, "opacity": 1.0,
                               "mess": float(st.get("backdrop_mess", 0))}})
    return out


def apply(piece, plan, recipe, render=True):
    d = Path(piece) if "/" in str(piece) else PIECES / piece
    f = d / "piece.json"
    P = json.loads(f.read_text())
    P["layers"] = [L for L in P["layers"] if not L["id"].startswith("story_")]
    new = layers(plan, recipe, int(P.get("seed", 1)) % 1000)
    bgs = [L for L in new if L["kind"] == "backdrop"]
    first_under = next((i for i, L in enumerate(P["layers"]) if L.get("z") == "under"), len(P["layers"]))
    P["layers"][first_under:first_under] = bgs           # backgrounds at the very bottom of the stack
    for L in new:
        if L["kind"] != "backdrop":
            grp = [i for i, x in enumerate(P["layers"]) if x.get("z") == L["z"] and x["kind"] != "drop_shadow"]
            P["layers"].insert(grp[-1] + 1 if grp else len(P["layers"]), L)
    P["story"] = plan
    P.setdefault("decisions", []).append({"t": time.strftime("%F %T"), "story": plan})
    f.write_text(json.dumps(P, indent=2))
    if render:
        subprocess.run([PY, str(WF / "layer_compose.py"), "render", str(d)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose"); p.add_argument("photo"); p.add_argument("--vibe", required=True)
    p.add_argument("--recipe", required=True); p.add_argument("--model-name", default="her")
    a2 = sub.add_parser("apply"); a2.add_argument("piece"); a2.add_argument("--plan")
    a2.add_argument("--propose", action="store_true"); a2.add_argument("--vibe")
    a2.add_argument("--no-render", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(WF / "forensic"))
    from forensic_recipe import load_recipe
    if a.cmd == "propose":
        print(json.dumps(propose(a.photo, a.vibe, load_recipe(a.recipe), a.model_name), indent=2))
        return
    d = Path(a.piece) if "/" in a.piece else PIECES / a.piece
    P = json.loads((d / "piece.json").read_text())
    R = load_recipe(P["recipe"])
    if a.plan:
        plan = json.loads(Path(a.plan).read_text()) if Path(a.plan).exists() else json.loads(a.plan)
    else:
        import vibes
        fj = json.loads((d / "forensic.json").read_text()) if (d / "forensic.json").exists() else {}
        orig = fj.get("orig") or fj.get("photo") or P["photo"]
        model = fj.get("model") or vibes.model_of(orig) or d.name.split("_")[0]
        vibe = a.vibe or (vibes.get(model, orig) or {}).get("vibe")
        if not vibe:
            sys.exit(f"NO VIBE for {model} — ask the owner, then: vibes.py set --model {model} --vibe '...'")
        plan = propose(P["photo"], vibe, R, model)
    apply(d, plan, R, render=not a.no_render)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
