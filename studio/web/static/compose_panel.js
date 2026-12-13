// compose_panel.js — layer panel: one drag-sortable list (shown top→bottom),
// "subject" as a drag-through divider (crossing it flips under/over), per-row
// on/off, 🎲 variant roll with seed chips, notes on tap.

const RIFF_TIP = "riff = added by the wildness step, not in the reference — based on this photo/model";

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

// ctx: {layers (bottom→top), overrides {id: seed}, rolling Set, openNotes Set,
//       onToggle(L, on), onReorder(ids), onRoll(L), onChip(L, seed), onUse(L, seed), onNote(id)}
export function renderPanel(body, ctx) {
  body.innerHTML = "";
  const top = ctx.layers.slice().reverse();
  const fixedTop = top.filter((L) => L.z === "finish");
  const fixedBottom = top.filter((L) => L.z === "base");
  const movable = top.filter((L) => !["finish", "base"].includes(L.z) && !L.removed);
  const removed = top.filter((L) => L.removed);

  fixedTop.forEach((L) => body.appendChild(fixedRow(L, ctx)));
  const list = el("div", "drag-list");
  movable.forEach((L) => {
    const wrap = el("div", "drag-item");
    wrap.dataset.id = L.id;
    if (L.id === "subject" || L.z === "subject") {
      wrap.dataset.id = "subject";
      wrap.appendChild(el("div", "layer-row subject-row", "— SUBJECT —  (drag layers across)"));
    } else {
      layerRows(wrap, L, ctx, list);
    }
    list.appendChild(wrap);
  });
  body.appendChild(list);
  fixedBottom.forEach((L) => body.appendChild(fixedRow(L, ctx)));
  if (removed.length) body.appendChild(removedSection(removed, ctx));
  body.appendChild(el("div", "panel-legend", `top of the list = top of the stack · ${RIFF_TIP}`));
}

let removedOpen = false;   // survives panel re-renders
function removedSection(removed, ctx) {
  const det = el("details", "removed-sec");
  det.open = removedOpen;
  det.ontoggle = () => { removedOpen = det.open; };
  det.appendChild(el("summary", "removed-head", `Removed (${removed.length})`));
  removed.forEach((L) => {
    const row = el("div", "layer-row removed-row");
    const n = el("span", "layer-name", pretty(L.id));
    n.title = `${L.id} · ${L.kind || ""}`;
    const back = el("button", "btn btn-small", "restore");
    back.title = "put it back in the stack where it was";
    back.onclick = () => ctx.onRestore(L);
    row.append(n, back);
    det.appendChild(row);
  });
  return det;
}

// Sliders per layer kind: [param, label, min, max, step, default]. Released → one quick-set.
const SLIDERS = {
  embers: [["saturation", "colour", 0, 1, 0.02, 0.12], ["opacity", "visibility", 0, 1, 0.02, 0.55],
           ["spread", "spread", 0.05, 0.8, 0.01, 0.3], ["chaos", "wind wildness", 0, 1, 0.02, 0.45],
           ["count", "amount", 40, 800, 10, 160], ["size", "spark size", 0.4, 3, 0.05, 1],
           ["trail", "trail length", 0, 2, 0.05, 0.5], ["inside", "into her outline", 0, 0.3, 0.005, 0.025]],
  motion_smear: [["strength", "strength", 0, 5, 0.1, 1], ["length", "length", 0, 0.6, 0.01, 0.25],
                 ["opacity", "visibility", 0, 1, 0.02, 0.8]],
  ghost: [["strength", "strength", 0, 5, 0.1, 1], ["opacity", "visibility", 0, 1, 0.02, 0.4],
          ["offset", "offset", 0, 0.2, 0.005, 0.05]],
  light_leak: [["opacity", "visibility", 0, 1, 0.02, 0.5], ["width", "width", 0.1, 2, 0.05, 1]],
  haze: [["opacity", "visibility", 0, 1, 0.02, 0.5]],
  vignette: [["opacity", "visibility", 0, 1, 0.02, 0.6]],
  studio_arcs: [["opacity", "visibility", 0, 1, 0.02, 0.85], ["count", "arcs", 1, 4, 1, 2],
                ["size", "size", 0.2, 0.9, 0.01, 0.55], ["thickness", "thickness", 0.005, 0.08, 0.001, 0.03],
                ["softness", "blur", 0, 0.04, 0.001, 0.008], ["sweep", "arc length", 60, 360, 5, 180]],
  depth_trail: [["opacity", "visibility", 0, 1, 0.02, 1], ["depth", "how far behind", 0, 0.9, 0.01, 0.5],
                ["defocus", "defocus", 0, 1, 0.02, 0.6], ["haze", "fade into backdrop", 0, 1, 0.02, 0.6],
                ["darks", "darks dominate", 0, 1, 0.02, 0.85], ["steps", "smoothness", 8, 64, 1, 40]],
  shutter_drag: [["strength", "strength", 0, 1, 0.02, 0.8], ["hair", "hair", 0, 1, 0.02, 0],
                 ["body", "body", 0, 1, 0.02, 0], ["edges", "edges", 0, 1, 0.02, 0],
                 ["hands", "hands", 0, 1, 0.02, 0],
                 ["keep_side", "sharp zone ← mid →", -1, 1, 0.05, 0], ["keep_width", "sharp zone width", 0, 1.2, 0.02, 0],
                 ["face_keep", "face sharp", 0, 1, 0.02, 0.8], ["length", "length", 0, 0.4, 0.01, 0.12],
                 ["angle", "rotation", 0, 40, 0.5, 8], ["spread", "spread", 0, 2, 0.05, 0.6]],
  pen_outline: [["opacity", "visibility", 0, 1, 0.02, 0.9], ["weight", "line weight", 0.5, 3, 0.1, 1],
                ["detail", "inner lines", 0, 1, 0.02, 0.5], ["repeat", "gone over", 0, 1, 0.02, 0.5],
                ["wobble", "wobble", 0, 1, 0.02, 0.5], ["gaps", "gaps", 0, 1, 0.02, 0.3]],
  motif_shards: [["opacity", "visibility", 0, 1, 0.02, 0.95], ["count", "amount", 2, 40, 1, 14],
                 ["size", "size", 0.05, 0.5, 0.01, 0.2], ["shadow", "shadows", 0, 1, 0.02, 0.5],
                 ["outline_only", "outline only", 0, 1, 0.02, 0.3], ["weight", "line weight", 0.3, 3, 0.05, 1],
                 ["rough", "torn edges", 0, 1, 0.02, 0.6], ["avoid_subject", "keep off her", 0, 1, 0.02, 0.6]],
  shards: [["opacity", "visibility", 0, 1, 0.02, 0.95], ["coverage", "amount", 0, 1.5, 0.02, 0.5],
           ["size", "size", 0.05, 0.6, 0.01, 0.25], ["paint", "painted paper", 0, 1, 0.02, 0.45],
           ["shadow", "shadows", 0, 1, 0.02, 0.5], ["rough", "torn edges", 0, 1, 0.02, 0.7],
           ["hatch", "hatched", 0, 1, 0.02, 0.3]],
  spike_burst: [["opacity", "visibility", 0, 1, 0.02, 0.95], ["count", "spikes", 3, 50, 1, 18],
                ["length", "length", 0.1, 1.2, 0.01, 0.55], ["width", "spike width", 0.03, 0.4, 0.01, 0.12],
                ["core", "core", 0, 1.5, 0.02, 0.5], ["dry", "dry brush", 0, 1, 0.02, 0.6],
                ["angle", "direction", 0, 360, 1, 90], ["spread", "fan width", 30, 360, 5, 220]],
  torn_strip: [["speed", "tear speed", 0, 1, 0.05, 0.7], ["rough", "raggedness", 0, 1.5, 0.05, 0.5],
               ["rim", "white paper edge", 0, 3, 0.1, 1],
               ["shadow", "shadow", 0, 1, 0.05, 0.6], ["shadow_dist", "shadow distance", 0, 0.03, 0.001, 0.007],
               ["shadow_soft", "shadow softness", 0, 0.02, 0.0005, 0.005], ["shadow_angle", "shadow direction", 0, 360, 5, 115], ["halftone", "dot size", 0.003, 0.02, 0.0005, 0.007],
               ["height", "height (auto only)", 0.3, 2, 0.05, 0.75], ["tilt", "tilt (auto only)", -45, 45, 1, 0]],
  wash: [["opacity", "visibility", 0, 1, 0.02, 0.85], ["size", "size", 0.1, 1.2, 0.02, 0.45],
         ["angle", "angle", 0, 180, 1, 25], ["streak", "streaky", 0, 1, 0.02, 0.5]],
  drop_shadow: [["opacity", "darkness", 0, 1, 0.02, 0.55], ["distance", "distance", 0, 0.15, 0.002, 0.03],
                ["angle", "direction", 0, 360, 1, 135], ["blur", "softness", 0, 0.06, 0.001, 0.012],
                ["spread", "grow", 0, 0.03, 0.001, 0]],
  subject_fill: [["opacity", "amount", 0, 1, 0.02, 0.3], ["soft", "soft edge", 0, 0.01, 0.0005, 0.0015]],
  hair_tone: [["opacity", "visibility", 0, 1, 0.02, 1], ["strands", "strands", 0, 1, 0.02, 0.5],
              ["soft", "soft edge", 0, 0.01, 0.0005, 0.002]],
  line_screen: [["opacity", "visibility", 0, 1, 0.02, 0.6], ["period", "line spacing", 0.002, 0.02, 0.0005, 0.006],
                ["angle", "angle", 0, 180, 1, 45]],
  cracks: [["opacity", "visibility", 0, 1, 0.02, 0.9], ["count", "cracks", 1, 15, 1, 4],
           ["length", "length", 0.05, 0.8, 0.01, 0.35], ["branch", "branching", 0, 1, 0.02, 0.5]],
  paper_scraps: [["opacity", "visibility", 0, 1, 0.02, 0.9], ["count", "amount", 1, 40, 1, 8],
                 ["shadow", "shadows", 0, 1, 0.02, 0.4]],
  finish: [["grain", "grain amount", 0, 0.6, 0.01, 0.06]],
  background: [["blur", "blur", 0, 0.08, 0.001, 0], ["opacity", "visibility", 0, 1, 0.02, 1],
               ["brightness", "brightness", 0.2, 1.6, 0.02, 1]],
  // her vs. the background (bg_contrast.py)
  bg_tone: [["opacity", "visibility", 0, 1, 0.02, 1], ["brightness", "brightness", 0.2, 1.8, 0.02, 1], ["contrast", "contrast", 0, 2, 0.02, 1],
            ["saturation", "colour", 0, 2, 0.02, 1], ["temperature", "cold ← → warm", -1, 1, 0.02, 0]],
  her_tone: [["opacity", "visibility", 0, 1, 0.02, 1], ["brightness", "brightness", 0.2, 1.8, 0.02, 1], ["contrast", "contrast", 0, 2, 0.02, 1],
            ["saturation", "colour", 0, 2, 0.02, 1], ["temperature", "cold ← → warm", -1, 1, 0.02, 0]],
  bg_grain: [["opacity", "visibility", 0, 1, 0.02, 0.8], ["amount", "amount", 0, 2, 0.05, 1], ["size", "grain size", 0.0005, 0.006, 0.0001, 0.0016]],
  bg_pattern: [["opacity", "visibility", 0, 1, 0.02, 0.6], ["period", "pattern size", 0.005, 0.06, 0.001, 0.014], ["angle", "angle", -90, 90, 1, 20]],
  her_pattern: [["opacity", "visibility", 0, 1, 0.02, 0.5], ["period", "pattern size", 0.004, 0.04, 0.001, 0.009], ["angle", "angle", -90, 90, 1, -35],
                ["reach", "how far into the light", 0.1, 1.2, 0.02, 0.6]],
  bg_mess: [["opacity", "visibility", 0, 1, 0.02, 1], ["amount", "mess", 0, 1.5, 0.02, 0.5], ["scale", "swirl size", 0.01, 0.25, 0.005, 0.06],
            ["slabs", "torn into slabs", 0, 1, 0.02, 0.5], ["angle", "slab angle", -90, 90, 1, 12]],
  bg_smear: [["opacity", "visibility", 0, 1, 0.02, 1], ["length", "length", 0.01, 0.8, 0.01, 0.18], ["angle", "direction", -90, 90, 1, 0],
             ["radial", "burst from her head", 0, 1, 1, 0]],
  bg_cutout: [["opacity", "visibility", 0, 1, 0.02, 1], ["colors", "colours", 2, 12, 1, 5], ["simplify", "simpler shapes", 0.002, 0.06, 0.001, 0.02]],
  bg_mosaic: [["opacity", "visibility", 0, 1, 0.02, 1], ["size", "tile size", 0.01, 0.2, 0.005, 0.045]],
  backdrop: [["opacity", "visibility", 0, 1, 0.02, 1], ["mess", "spilled paint (from the original)", 0, 1, 0.05, 0]],
  bg_counterlight: [["opacity", "visibility", 0, 1, 0.02, 0.7], ["width", "width", 0.02, 0.3, 0.005, 0.09]],
  asset: [["opacity", "visibility", 0, 1, 0.02, 0.9], ["coverage", "size", 0.01, 0.08, 0.002, 0.06],
          ["shadow", "shadow", 0, 1, 0.02, 0.6]],
};
const GENERIC_SLIDERS = [["opacity", "visibility", 0, 1, 0.02, 0.8]];   // every layer gets at least this
const PLACED = [["opacity", "visibility", 0, 1, 0.02, 0.95], ["x", "left ↔ right", 0, 1, 0.005, 0.5],
                ["y", "up ↕ down", 0, 1, 0.005, 0.15], ["width", "size", 0.05, 1.4, 0.01, 0.3],
                ["rotate", "rotate", -45, 45, 1, 0]];
const placed = (L) => L.kind === "asset" && L.params && (L.params.at || L.params.x != null);
const atXY = (L) => String(L.params.at || "0.5,0.15").split(",").map(Number);
const slidersFor = (L) => (typeof L === "string" ? SLIDERS[L] : placed(L) ? PLACED : SLIDERS[L.kind || L.id])
  || GENERIC_SLIDERS;
const openSliders = new Set();   // survives panel re-renders

function sliderBox(L, ctx) {
  const box = el("div", "layer-sliders");
  const P = L.params || (L.params = {});
  if (placed(L)) {                       // the story drawing: x / y start from its "at"
    const [ax, ay] = atXY(L);
    if (P.x == null) P.x = ax;
    if (P.y == null) P.y = ay;
  }
  for (const [k, label, lo, hi, step, def] of slidersFor(L)) {
    const row = el("label", "slider-row");
    const val = el("span", "slider-val");
    const r = el("input");
    r.type = "range"; r.min = lo; r.max = hi; r.step = step;
    r.value = P[k] ?? def;
    // the value the current layer PNG was made with (kept until the next manifest replaces L)
    L._baked = L._baked || {};
    if (!(k in L._baked)) L._baked[k] = Number(P[k] ?? def);
    val.textContent = r.value;
    r.oninput = () => {
      val.textContent = r.value;
      if ((k === "opacity" || L.id === "background" || L.id === "finish") && ctx.onPreview) ctx.onPreview(L, k, Number(r.value));   // instant
      else if (ctx.onPeek) ctx.onPeek(L, k, r.value);       // low-res redraw of this layer
    };
    // while a finger is on the slider the page must not rebuild the panel (a rebuild
    // replaces the input and the drag dies — the 6s poll / render updates did that)
    r.addEventListener("pointerdown", () => { _sliding = true; });
    const end = () => { _sliding = false; };
    r.addEventListener("pointerup", end);
    r.addEventListener("pointercancel", end);
    r.addEventListener("blur", end);
    r.onchange = () => { end(); P[k] = Number(r.value); ctx.onParam(L, k, Number(r.value)); };
    row.append(el("span", "slider-label", label), r, val);
    box.appendChild(row);
  }
  return box;
}

function label(L) {           // story layers read as what they are, not story_bg_2
  const m = /^background: (.*)/.exec(L.note || "");
  if (L.id.startsWith("story_bg") && m) return "background: " + m[1].split(",")[0].slice(0, 38);
  if (L.id === "story_motif") return "story drawing";
  return pretty(L.id);
}

function pretty(id) {
  return String(id).replace(/_/g, " ");
}

function fixedRow(L, ctx) {
  const isBg = L.id === "background";         // the picture's own background: on/off + blur
  const isBase = L.z === "base" && !isBg;
  const row = el("div", "layer-row fixed-row" + (isBase || L.enabled ? "" : " off"));
  row.appendChild(el("span", "drag-handle dim", "·"));
  if (!isBase) {                  // grain & scratches can be switched off; paper can't
    const cb = el("input");
    cb.type = "checkbox";
    cb.checked = !!L.enabled;
    cb.title = isBg ? "show / hide the background (off = plain paper)" : "film grain over the whole picture";
    cb.onchange = () => ctx.onToggle(L, cb.checked);
    row.appendChild(cb);
  }
  const n = el("span", "layer-name", isBase ? "paper" : isBg ? "background" : "film grain");
  n.title = isBase ? "blank paper, under everything" : isBg ? "the picture's own background, with her painted out" : "fine film grain over the whole picture, like a print — subtle by default, ⚙ for the amount";
  row.appendChild(n);
  if (isBase) return row;
  const tune = el("button", "seedbtn" + (openSliders.has(L.id) ? " active" : ""), "⚙");
  tune.title = isBg ? "blur, visibility, brightness" : "how much grain";
  tune.onclick = () => {
    openSliders.has(L.id) ? openSliders.delete(L.id) : openSliders.add(L.id);
    ctx.onRefresh();
  };
  row.appendChild(tune);
  const wrap = el("div", "bg-item");
  wrap.appendChild(row);
  if (openSliders.has(L.id)) wrap.appendChild(sliderBox(L, ctx));
  return wrap;
}

function layerRows(wrap, L, ctx, list) {
  const row = el("div", "layer-row" + (L.enabled ? "" : " off"));
  const handle = el("span", "drag-handle", "≡");
  handle.title = "drag to reorder";
  wireDrag(handle, wrap, list, ctx);
  const cb = el("input");
  cb.type = "checkbox";
  cb.checked = !!L.enabled;
  cb.onchange = () => ctx.onToggle(L, cb.checked);
  // one readable name; the generator type + blend live in the tooltip
  const name = el("button", "layer-name", label(L));
  name.title = `${L.id} · ${L.kind || ""}${L.blend && L.blend !== "normal" ? " · " + L.blend : ""} — tap for the note`;
  if (L.ink != null && L.ink < 0.003 && L.enabled) {
    const f = el("span", "riff-badge faint-badge", "faint");
    f.title = "this layer barely shows — toggling it changes almost nothing. Raise its visibility in ⚙ or remove it.";
    name.appendChild(f);
  }
  if (L.riff) {
    const b = el("span", "riff-badge", "riff");
    b.title = RIFF_TIP;
    name.appendChild(b);
  }
  name.onclick = () => ctx.onNote(L.id);
  const roll = el("button", "seedbtn", ctx.rolling.has(L.id) ? "" : "🎲");
  roll.title = "roll a variant (new random layout)";
  if (ctx.rolling.has(L.id)) { roll.appendChild(el("span", "spin")); roll.disabled = true; }
  roll.onclick = () => ctx.onRoll(L);
  row.append(handle, cb, name);
  wrap.appendChild(row);
  const rm = el("button", "rmbtn", "✕");
  rm.title = "remove (goes to Removed at the bottom — restorable)";
  rm.onclick = () => ctx.onRemove(L);

  const seeds = [L.seed, ...(L.variants || []).filter((s) => s !== L.seed)];
  let chipLine = null;
  if (seeds.length > 1) {
    const chips = el("span", "seed-chips");   // inline, on the layer's own line
    const active = ctx.overrides[L.id] ?? L.seed;
    seeds.forEach((s, i) => {
      const c = el("button", "seed-chip" + (s === active ? " active" : "") + (s === L.seed ? " current" : ""),
                    String(i + 1));
      c.title = s === L.seed ? `seed ${s} (in use)` : `seed ${s}`;
      c.onclick = () => ctx.onChip(L, s);
      chips.appendChild(c);
    });
    chipLine = el("div", "seed-line");    // own line under the layer: never pushes ⚙ 🎲 ✕ off-screen
    chipLine.append(el("span", "seed-line-label", "versions"), chips);
  }
  {
    const tune = el("button", "seedbtn" + (openSliders.has(L.id) ? " active" : ""), "⚙");
    tune.title = "sliders: colour, visibility, spread …";
    tune.onclick = () => {
      openSliders.has(L.id) ? openSliders.delete(L.id) : openSliders.add(L.id);
      ctx.onRefresh();
    };
    row.appendChild(tune);
  }
  const paint = el("button", "seedbtn" + ((L.params || {}).paint_mask ? " active" : ""), "🖌");
  paint.title = (L.params || {}).paint_mask ? "painted mask (tap to repaint)" : "paint where this layer shows";
  paint.onclick = () => ctx.onPaint && ctx.onPaint(L);
  row.appendChild(paint);
  if (L.kind !== "torn_strip" && L.kind !== "grain" && L.kind !== "wash") {   // move / scale / rotate
    const mv = el("button", "seedbtn" + ((L.params || {}).tf ? " active" : ""), "⤧");
    mv.title = "move / scale / rotate this layer on the picture";
    mv.onclick = () => ctx.onMove && ctx.onMove(L);
    row.appendChild(mv);
  }
  if (L.kind === "torn_strip") {          // free transform of the strip (corners / bend / move / rotate)
    const sh = el("button", "seedbtn" + ((L.params || {}).shape ? " active" : ""), "✥");
    sh.title = "move / rotate / scale / skew / bend the tear on the picture";
    sh.onclick = () => ctx.onShape && ctx.onShape(L);
    row.appendChild(sh);
  }
  row.appendChild(roll);
  row.appendChild(rm);
  if (chipLine) wrap.appendChild(chipLine);
  if (openSliders.has(L.id)) wrap.appendChild(sliderBox(L, ctx));
  if (ctx.openNotes.has(L.id)) {
    wrap.appendChild(el("div", "layer-note", L.note || "(no note)"));
  }
}

// Re-place `item` before `before` (null = end) by moving the OTHER rows around it:
// removing the dragged node itself from the DOM would drop its pointer capture.
function placeAt(list, item, sibs, before) {
  const k = before ? sibs.indexOf(before) : sibs.length;
  sibs.slice(0, k).forEach((n) => list.insertBefore(n, item));
  sibs.slice(k).forEach((n) => list.appendChild(n));
}

// True while a row is being dragged — the page must not rebuild the list then
// (a rebuild destroys the dragged node and silently ends the drag).
let _dragging = false;
let _sliding = false;
export const isDragging = () => _dragging || _sliding;

function scrollerOf(node) {
  for (let n = node.parentElement; n; n = n.parentElement) {
    const oy = getComputedStyle(n).overflowY;
    if ((oy === "auto" || oy === "scroll") && n.scrollHeight > n.clientHeight) return n;
  }
  return document.scrollingElement;
}

// Pointer-based (touch-safe) drag: the item follows the finger by being
// re-inserted among its siblings at the midpoint it crosses. Holding near the
// top/bottom edge of the scrolling panel keeps scrolling (rAF), even without moving.
function wireDrag(handle, item, list, ctx) {
  handle.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    handle.setPointerCapture(e.pointerId);
    _dragging = true;
    item.classList.add("dragging");
    const startOrder = [...list.children].map((c) => c.dataset.id).join(",");
    const sc = scrollerOf(list);
    let y = e.clientY, raf = 0;
    const place = () => {
      const sibs = [...list.children].filter((c) => c !== item);
      let before = null;
      for (const s of sibs) {
        const r = s.getBoundingClientRect();
        if (y < r.top + r.height / 2) { before = s; break; }
      }
      if (before !== item.nextSibling) {
        const keep = sc.scrollTop;              // scroll anchoring would shift it a row —
        placeAt(list, item, sibs, before);      // only our edge tick may scroll
        sc.scrollTop = keep;
      }
    };
    // Edge auto-scroll, speed ∝ how far the finger is pulled toward/past the edge:
    // inside the thin edge band it creeps (after a ~350ms rest); past the edge it
    // speeds up with distance (pointer capture keeps reporting outside the panel).
    let edgeSince = 0, lastT = 0, carry = 0;
    const tick = (t) => {
      raf = 0;
      const r = sc === document.scrollingElement
        ? { top: 0, bottom: window.innerHeight } : sc.getBoundingClientRect();
      const zone = Math.min(28, (r.bottom - r.top) / 6);
      let d = 0;                                   // px into the band / past the edge
      if (y < r.top + zone) d = -(r.top + zone - y);
      else if (y > r.bottom - zone) d = y - (r.bottom - zone);
      if (!d) { edgeSince = 0; lastT = 0; carry = 0; return; }
      if (!edgeSince) edgeSince = t;
      const past = Math.abs(d) - zone;             // >0 once outside the panel
      if (past > 0 || t - edgeSince > 350) {
        // px/s: 30 creeping in the band → 150 max once ~120px past the edge.
        // Time-based with a fractional carry so it's frame-rate independent.
        const pxs = past > 0 ? Math.min(150, 30 + past) : 30;
        const dt = lastT ? Math.min(50, t - lastT) : 16;
        carry += Math.sign(d) * pxs * dt / 1000;
        const step = Math.trunc(carry);
        carry -= step;
        lastT = t;
        if (step) {
          const before = sc.scrollTop;
          sc.scrollTop += step;
          if (sc.scrollTop === before) { lastT = 0; carry = 0; return; }
          place();
        }
      } else lastT = 0;
      raf = requestAnimationFrame(tick);
    };
    const move = (ev) => {
      y = ev.clientY;
      place();
      if (!raf) raf = requestAnimationFrame(tick);
    };
    const up = () => {
      handle.removeEventListener("pointermove", move);
      handle.removeEventListener("pointerup", up);
      handle.removeEventListener("pointercancel", up);
      if (raf) cancelAnimationFrame(raf);
      _dragging = false;
      item.classList.remove("dragging");
      const ids = [...list.children].map((c) => c.dataset.id);
      if (ids.join(",") !== startOrder) ctx.onReorder(ids.reverse()); // → bottom→top
      else ctx.onDragEnd?.();
    };
    handle.addEventListener("pointermove", move);
    handle.addEventListener("pointerup", up);
    handle.addEventListener("pointercancel", up);
  });
}
