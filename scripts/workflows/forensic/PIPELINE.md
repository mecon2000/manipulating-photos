# Forensic recipes

Two moments:

## A. Make a recipe: **"forensic recipe <ref>"**
One reference produces one recipe (e.g. "pastel colored mosaics"). The ref path is
relative to `shared/refs/`.

1. **style.json (Claude, no Gemini).** Follow `EXTRACT.md` and save
   `<ref stem> style.json` next to the ref. Each ref gets its own measured palette.
2. **Choose 1-3 enhancement layers.** They should push the style past the ref, always
   in `$palette` colours, and go in a JSON list (layer_compose schema):
   | Style trait | Enhancement |
   |---|---|
   | dramatic / high-contrast / dark | `ink_smear` (`$accent2`, low opacity) behind her, `splatter` `$accent`, `rim_light` `$accent` |
   | grunge / screen-print | `scratches`, `grain`, `dry_brush` in `$ink` |
   | soft / light polarity | `wash` or `haze` in `$key`, no splatter |
   | graphic / poster | `line_screen`, `torn_strip`, `grunge_frame` |
   Rules: respect the style's own `never_do` (e.g. "red only as an accent" means no big
   flat red smear). No `scribbles` as an enhancement: it doodles random faces. Never over the eyes, no torn edges on the subject, sizes are
   fractions of the frame.
3. `forensic_recipe.py create "<ref>" --name "<descriptive name>" --enhance enh.json --summary "..."`
   - The recipe goes to git: `scripts/workflows/recipes/<slug>.json` + `.style.json` + `.ref.jpg`.
     **Commit and push them.**
   - It is installed into `shared/deconstruct/recipes/` (the ref is used as the
     thumbnail), so it appears in **/compose → New**.
   - Palette roles available to layers: `$ink $bg $smoke $ghost $skin $mid $key $accent $accent2`.

## B. Make a piece: recipe × photo
From /compose → New (pick the recipe + photo), or from the conversation ("red blue
dramatic paint on Nastia, 3 pieces"). Each piece:

1. **Request to Instinct.** `forensic_recipe.py piece <slug> --photo P [--name N] [--n 2]`
   stages `shared/send-to-instinct/forensic/<piece>/`: `photo.jpg`, `ref.jpg`,
   `style.json` and `REQUEST.md` ("restyle this photo, keep the person, pose and
   framing"). **Every piece has its own folder**, so several pieces go to Instinct at
   once. Instinct writes `result_N.jpg` + `DONE`; its standing instructions are in
   `send-to-instinct/forensic/README.md`.
2. **Wait.** `piece` blocks until DONE (default timeout 2h). From the conversation, run
   it with `--stage-only` for each piece, then wait for all the DONE files with one
   Monitor until-loop.
3. **Review.** Claude scores the results against `must_preserve` / `never_do` and
   identity, then picks one. From the conversation, read them yourself and pass
   `build <piece> --pick result_N.jpg`. If none passes, edit `REQUEST.md` and re-stage
   (max 2 rounds).
   `piece --story "..."` = what the piece says: one clear visual idea, sent to Instinct and to the riffs.
   `--sfw` = Instagram clothing rules. When several folders wait, list them in `forensic/INSTRUCTIONS.md`.
   Instinct tends to ignore the story's object (crown, wings...). Add it as an `asset` layer instead:
   `layer_compose.py add PIECE --id own_crown --kind asset --z under|over --param "prompt=..." tint=true color=#FDF6EC at=0.5,0.1 width=0.3 rotate=-7`
   (`at` = exact centre, as fractions of the frame; placed drawings never fade out at the margins).
   **Story step (vibe → one visual idea).** The owner gives a model's *vibe* per session
   ("freedom, a powerful woman who kicks her way up"). It lives in the photo catalog
   (`vibes.py get/set/list`, table `vibes`: per model + session, NULL session = her default).
   `piece` looks it up (`--orig` = the original photo when `--photo` is a prepared copy); with no
   vibe it exits 3: **ask the owner**, then `--vibe "..."` (saved). `story.py propose` turns the vibe
   into a plan (one object + 3 background scenes + where the colour split runs); the story text goes
   to Instinct; `build` then adds `story_motif` (the object, drawn the recipe's way: recipe
   `"story": {motif_prompt, motif_color, backdrop_prompt}`) and `story_bg_1..3` (themed painted
   backgrounds, first on). Re-plan an existing piece: `story.py apply PIECE --propose` or
   `--plan plan.json`. Watch out: anything in the ORIGINAL background (a bench she leans on,
   cigarette smoke) vanishes under a story background — keep `story_bg_*` off there.
3a. **Size check** (automatic). Instinct sends the native size and is told NOT to upscale (its upscales were poor); `build`
   Real-ESRGANs anything under `upscale_here_to_px` (`up_<result>.jpg`, Replicate, ~$0.005).
3b. **Real face back** (`face_restore.py`, automatic, free). Generators "beautify" her into
   someone else, so her real face is warped (468-point mesh) onto the generated head. Base
   tones are matched to the painting, while her own fine detail and the painting's grain are
   kept. Colour is replaced from the painting (none of her skin tone survives), and the result
   is blended through a Laplacian pyramid. Hard checks: head angle (yaw/pitch), contrast ratio,
   colour bleed, hair over the face, seam. Then a strict Claude review must say "accept".
   **Any failure keeps the generated face.** Report: `face_restore_<result>/report.json` +
   `sheet.jpg` (and `rejected.jpg` when it failed). `build --no-face` skips it.
4. **Layers.** `forensic_recipe.py build <piece>` runs `layer_compose init` on the
   picked image. Layers: background plate (the restyled image's own BG with her filled
   in) → enhancement layers (under) → subject cut → enhancement layers (over) →
   random riff layers (`--wildness`, default 0.4). Add extra separations (sky, text)
   only when the image has them.
   In /compose the **background** row can be switched off (plain paper in the palette's `$bg`) and has
   blur / visibility / brightness sliders. `model_shadow` (her drop shadow) is in every forensic
   recipe. Picking another palette repaints the whole picture (`palette_shift` in layer_compose.py).
   **Her vs. the background** (`bg_contrast.py`): every forensic recipe carries 13 one-axis contrast
   layers, off unless `create --contrast bg_cool,her_warm` turns them on: bg_cutout (simple), bg_mess,
   bg_smear (moving), bg_mosaic (low-res), bg_mono, bg_cool, bg_dim, bg_faded, bg_dots (pattern),
   bg_grain, bg_counterlight, her_warm, her_lines. Pick 1-2 that oppose what SHE is in that style
   (halftone her -> big dots behind; orange her -> cold background), not more.
5. **Show it.** The piece is in /compose (`/compose/p/<piece>`), with every layer
   toggleable, movable and re-seedable. Send `final.jpg` to the user.

/compose → New does steps 1-4 by itself (the background job waits for Instinct; Claude
reviews via `claude -p`).

## Costs
style.json and review: Claude subscription. Instinct: whatever Instinct uses. Layers:
local, plus BiRefNet (~$0.001) and any Flux brush assets (~$0.003, cached).
