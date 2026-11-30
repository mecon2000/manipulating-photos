# Forensic recipe pipeline

**Trigger:** Ronnie says **"forensic recipe"** and gives a reference image
(e.g. `forensic recipe: red blue dramatic paint.jpeg`, path relative to `shared/refs/`).
Output: a layer recipe in `shared/deconstruct/recipes/<slug>.json` that can be applied
to any photo through Studio `/compose`, or with `forensic_recipe.py try`.

Script: `scripts/workflows/forensic/forensic_recipe.py` (subcommands below).

## Steps

1. **style.json (Claude, no Gemini).** Follow `EXTRACT.md`. Save it as
   `<ref stem> style.json` next to the ref. Show Ronnie the palette table plus the 40-word
   seed, then carry on without waiting.

2. **Ask Instinct for a sample image.**
   `forensic_recipe.py request "<ref>" [--name slug] [--n 2] [--subject "..."]`
   This stages `shared/send-to-instinct/forensic/<slug>/` with `ref.*`, `style.json`,
   `REQUEST.md` (prompt, negative prompt, aspect, delivery contract) and `request.json`.
   Instinct watches that folder, generates the images, and writes `result_N.jpg` + `DONE`
   (or `NOTES.md` if it got stuck). Instinct's standing instructions are in
   `shared/send-to-instinct/forensic/README.md`.
   - Default subject: a woman in the ref's pose, non-explicit. Override `--subject`
     for non-portrait refs.
   - Check with `forensic_recipe.py status <slug>`. While waiting, use a Monitor until-loop
     on the `DONE` file. Don't poll it by hand.

3. **Review the samples (Claude).** Read every `result_*`. Score each one against
   `must_preserve` / `never_do`. If none passes, rewrite the prompt in `REQUEST.md`
   (delete the `DONE` file) and send it again, at most twice. Then pick the 1-2 best.

4. **Split into layers + build the recipe.**
   `forensic_recipe.py finish <slug> --pick result_1.jpg [--enhance enh.json]`
   - Runs `deconstruct.py` on the picked samples **together with the original ref**, so
     the layer stack is based on what they share: subject_cut, backdrop/background,
     texture layers, accents. Add text or sky layers only when they're actually there.
     Don't split further than the image calls for.
   - Installs the style.json palette as the recipe's first named palette `style`
     (roles: ink, bg, smoke, ghost, skin, mid, key, accent, accent2), so every `$accent`,
     `$key`, ... in the layers uses the measured colours. It also embeds the whole
     style.json as `recipe.style` and records the sources under `recipe.forensic`.
   - **Enhancement layers** (`--enhance`, a JSON list, tagged `enhance: true`): 1-3
     layers that *push* the style further than the ref does, always in palette colours.
     Choose them from the style.json:
     | Style trait | Enhancement |
     |---|---|
     | dramatic / high-contrast / dark polarity | `ink_smear` or `scrape_streaks` in `$accent` behind her, `splatter` `$accent` |
     | grunge / screen-print texture | `scratches`, `grain`, `dry_brush` in `$ink` |
     | rim light in the palette | `rim_light` `$accent` on the side away from the key |
     | soft / light polarity | `wash` or `haze` in `$key`, no splatter |
     | graphic / poster | `line_screen`, `torn_strip`, `grunge_frame` |
     Rules: never over the eyes, never a torn edge on the subject cut (`edge_dissolve 0`),
     sizes are fractions of the frame, never fixed pixels.
   - The usual random layers are *not* stored in the recipe. They're `riff.py` layers that
     each piece adds at apply time through `--wildness`.

5. **Try it.** `forensic_recipe.py try <slug> --photo PHOTO [--wildness 0.4]` creates
   a compose piece in `shared/deconstruct/pieces/`. Show Ronnie `final.jpg` plus the
   breakdown sheet. After that, iterate in Studio `/compose` (choice cards, pins,
   Fav ★) and apply the recipe to more photos from there.

## Costs
style.json: free (Claude subscription). Instinct: whatever Instinct uses. Deconstruct:
`claude -p` on the subscription (free, ~35s). Compose: free locally, plus a one-time
Flux call for any generated assets (~$0.003 each).
