# Forensic style extraction: reference image → `<name> style.json`

How to turn one reference image into a style.json: a description of the look with
the subject matter taken out, specific enough that a generator (or a person) can
make the look again on any subject. This is Claude's job, done from Claude's own reading of
the image (no Gemini). The infographic this came from is `shared/refs/instructions.jpeg`.

## Rules
1. **Strip ALL subject matter.** No people, objects, brands, poses, clothing, or text
   content. Describe light, colour, surface and layout, never *who* or *what*. ("Upturned
   face" is allowed only inside `focal_hierarchy`, as a placement.)
2. **Concrete and measurable only.** Use hex codes, percentages, angles, focal-length feel
   and counts. Never write "modern", "clean", "aesthetic", "beautiful", "moody" on their own.
3. **Null if absent.** If something isn't in the image (e.g. no text), the field is
   `null`. Never guess.

## Steps
1. **Measure the palette**, don't eyeball it:
   `~/openclaw-venv/bin/python3 scripts/workflows/forensic/style_palette.py REF.jpg`
   prints k-means clusters (hex, % of frame, lightness, chroma). Merge near-duplicate
   clusters, then give each one a role (ground / surface / primary_ink / secondary_ink /
   accent). The `dominance_pct` values must add up to ~100.
2. **Look at the image** (Read it) and fill in the 7 layers below. Zoom into crops when
   you need to see texture (grain, brush, halftone).
3. **banned_hues**: list the hue families that are *absent*, and also anything a model
   would likely add by default (warm skin, white highlights, green foliage...). These bans
   stop a generator from inventing colours.
4. **must_preserve / never_do**: 5 each. Each one must be checkable by looking at an
   output ("red under 6% of the frame", not "keep the mood").
5. **style_prompt_seed**: one dense paragraph of **exactly ~40 words**, with no subject
   in it, ready to put in front of any prompt. Count the words.
6. Validate: `python3 -m json.tool "<file>"`. Save it next to the ref as
   `<ref name> style.json`.

## Schema (exact keys)
```json
{
  "medium": {
    "classification": "photo | 3d | vector | editorial | ui | mixed",
    "rendering_technique": "exact finish, lens/brush/engine look, sharpness",
    "era_or_movement": "specific design or photographic lineage"
  },
  "palette": {
    "polarity": "light | dark | high-contrast",
    "temperature": "cool | neutral | warm",
    "colors": [{"role": "ground | surface | primary_ink | secondary_ink | accent",
                "hex": "#000000", "dominance_pct": 0}],
    "saturation_ceiling": "muted | balanced | vivid",
    "banned_hues": ["colors explicitly absent from this style"]
  },
  "lighting_and_atmosphere": {
    "key_light_direction": "angle and hardness (soft diffused vs hard directional)",
    "shadows": "density, softness, edge falloff, and tint",
    "highlights_and_glow": "specular intensity, rim light, bloom, or strictly flat",
    "texture_and_grain": "paper tooth, film grain, noise, halftone, or smooth digital"
  },
  "composition_and_camera": {
    "aspect_ratio": "detected framing",
    "layout_grammar": "grid, symmetry, centered, or asymmetric",
    "focal_hierarchy": "exact eye path from primary anchor to secondary details",
    "depth_and_lens": "flat 2D vs depth-of-field, focal length feel, camera angle",
    "negative_space_ratio": "tight | balanced | generous + edge margin feel"
  },
  "materials_and_geometry": {
    "surfaces": "matte, glossy, glass, paper, metal, or flat vector",
    "shapes_and_edges": "corner radius feel, border weight, hairline vs bold",
    "icon_and_line_style": "stroke weight, caps, filled vs outline, recurring motifs"
  },
  "typography": {
    "primary_font_feel": "category, weight, casing, tracking",
    "secondary_and_mono": "body/label pairing and size contrast ratio",
    "text_treatment": "alignment, highlights, pills, underlines, or null"
  },
  "reproduction_guardrails": {
    "must_preserve": ["5 non-negotiable traits that make this style unmistakable"],
    "never_do": ["5 things that immediately break the style"],
    "style_prompt_seed": "one dense 40-word paragraph ready to prepend to any new generation"
  }
}
```
`typography` as a whole is `null` when the image has no text.

## House notes (portrait / boudoir refs)
- Keep wording SFW and clinical even when the ref is NSFW ("skin lit cyan", never body
  description). The seed goes to image generators that check their input prompts.
- Treat a non-natural skin colour as a palette fact (it is often the whole style).
- Worked example: `shared/refs/red blue dramatic paint style.json`.
