# RoPE lecture — ManimGL redesign

## Intent

Astarag presents RoPE on a YouTube video, pressing → to reveal one chunk at a time and talking
over each. The first version (`yt-videos/video-1/rope_slides.py`, ManimCE) was rejected:

- it **jumps around**: hard cuts between steps, layouts rebuilt from scratch every step;
- it **isn't clean**: 480p preview renders, text-heavy slides;
- it has **too little animation**: ~10 of 15 steps are "write a formula, write a sentence";
  you can't *watch* what changes.

What he wants: **the equations and the vectors on screen together**, so every press changes
the math and the geometry at the same moment and the viewer sees how one drives the other.

## Goals

- One persistent picture per lesson (plane with q and k arrows, or the d-dim vector), never
  rebuilt between presses; the equation beside it transforms term by term (TransformMatchingTex),
  not re-written.
- Every press = one operation, shown in both places at once (equation term highlights in the
  same colour as the arrow / numbers it moves).
- Real numbers everywhere, computed in `toy.py`, never typed by hand.
- Section joins are invisible (same frame before and after; checked with `join_check.py`).
- Renders at screen resolution, fast, only changed sections re-render.

## Non-goals

- No code-on-screen lesson (formulas + visuals only; the implementation is shown as the
  elementwise formula animated on numbers).
- No narration/voice-over, no exported single video.

## Anti-goals (fails even if it "works")

- A slide whose only change is a new paragraph of text appearing.
- Anything on screen that disagrees with the maths (sign of the offset, m − n vs n − m).
- Layout that moves between presses when nothing conceptually moved.

## Approaches (chosen: 1)

1. **ManimGL + manim-slides via the manim-lecture skill scaffold — chosen.** Same machinery as
   the earlier lectures (lazy beats so sections join seamlessly, render.py with per-section
   caching + parallel + auto screen resolution, reveal.js page with contents sidebar,
   join_check). Full rewrite, but the redesign rewrites every step anyway.
2. ManimCE redesign — keeps the current per-step parallel render, but seamless joins would
   have to be rebuilt by hand and CE renders slower.
3. One long ManimCE scene — continuity for free, but full re-render on every edit (the original
   complaint).

## Decided (Astarag)

- Option 1. Equations and vectors visible together.

## Builder's calls (Claude's proposals — correct any)

- **Location / names:** app `yt-videos/video-1/rope-manim/` (own uv venv, scaffold from
  `../YT-videos/ml-scaling-yt-videos/.claude/skills/manim-lecture`), make targets `rope-manim`,
  `rope-manim-html`, `-qt`, `-render`, `-test`, `-clean`. The old `rope-slides` targets,
  `rope_slides.py` and `render.py` in `video-1/` are deleted once the new lecture renders.
- **Colour code:** q blue, k orange, offset / angle between them gold, rotation matrix R teal,
  position index m on q's colour, n on k's colour; pair i in the d-dim lessons gets its own
  colour (4 pairs, d = 8). Applied via `TEX_COLORS` so equation symbols match the arrows.
- **Toy numbers (toy.py):** θ = 30°, q = (1.0, 0.5), k = (0.8, −0.2) (non-trivial, so the score
  isn't just cos); positions (m, n) = (3, 1) → (5, 3) → (9, 7) same offset, then (4, 1).
  d = 8 example: base 10000, θ_i = base^(−2i/d) = 1, 0.1, 0.01, 0.001; fixed 8-dim q, k.
- **Step size:** one press per operation (rotate q, rotate k, collapse Rᵀ R, …).
- **Quality:** default `auto` (screen size), `Q=-l` for fast 480p while editing.

## Lesson plan (each row ≈ 2–5 presses; ▸ = roadmap slide before it)

**L1 · Attention can't see order**
- ▸ `scores`: tokens the/cat/sat → q, k arrows on a plane; 3×3 score grid fills from qᵀk.
- `shuffle`: swap tokens → the grid's rows and columns swap with them (same numbers, moved).
- ▸ `absolute`: x + p drawn head-to-tail on the plane; (x+p)ᵀA(x+p) expands into 4 coloured
  terms; the two cross terms light up: "content and position tangled".
- `goal`: ⟨f(q,m), f(k,n)⟩ = g(q, k, m − n) boxed; "what keeps dot products but changes the
  vector? rotation."

**L2 · Rotate by position (d = 2)**
- ▸ `matrix`: q as a column of numbers next to its arrow; R(mθ) appears; the matrix-vector
  product animates row by row, result numbers land and the arrow swings to them.
- `positions`: m = 0 → 4: arrow sweeps 30° per press, ghost trail, |q| readout constant.
- `both`: k joins at n; both arrows rotate; the angle arc between them is labelled (m − n)θ.

**L3 · Why only m − n survives** (the core)
- ▸ `derive`: left the plane with R(mθ)q and R(nθ)k, right the equation chain. Each press
  morphs one line *and* moves the picture:
  1. (R(mθ)q)ᵀ(R(nθ)k) — both rotated arrows, score readout.
  2. → qᵀR(mθ)ᵀR(nθ)k — highlight transpose moves.
  3. Rᵀ(mθ) = R(−mθ): **both arrows rotate back by mθ**; q returns to its unrotated position,
     k ends at (n − m)θ from its own start. Score readout does not change.
  4. → qᵀR((n − m)θ)k boxed: only the relative rotation is left on screen.
- `shift`: (3,1) → (5,3) → (9,7): both arrows sweep, the gold arc and score stay fixed; each
  press adds a row to a table built from the readouts.
- `change`: (4,1): arc widens, score changes, table row in red.

**L4 · The complex-number view**
- ▸ `complex`: same plane relabelled Re/Im; q = |q|e^{iφ_q}; multiplying by e^{imθ} adds mθ
  to the angle (arc grows); score = Re[q k̄ e^{i(m−n)θ}] = |q||k|cos(φ_q − φ_k + (m−n)θ) with
  each angle term drawn as its own arc that sum up.

**L5 · Many dimensions, many frequencies**
- ▸ `pairs`: 8-dim q as a coloured column; it splits into 4 pairs, each flies to its own small
  plane; R_m appears as block-diagonal with each block in its pair's colour.
- `ladder`: θ_i = base^(−2i/d) computed live for the 4 pairs.
- `clocks`: m advances 0 → 10 → 100 → 1000; the 4 pair arrows spin at their speeds, m counter.
- `ambiguity`: one frequency: offsets 2 and 14 land on the same angle (two arrows overlap);
  with 4 pairs the fingerprints differ (bars of 4 per-pair scores side by side).
- `sum`: score = Σ pair dot products: 4 bars stack into the total; shift both positions → all
  4 bars unchanged.

**L6 · In practice**
- ▸ `elementwise`: on the 8-dim numbers: x ⊙ cos + rotate(x) ⊙ sin — rotate(x) built by
  swapping each pair and negating; elementwise products animate column by column; result equals
  R_m x (check marks against the block-diagonal result).
- `facts`: applied to q, k (not v), every layer, no parameters — as 3 icons on the attention
  diagram, not bullets.
- ▸ `decay`: the bound on |score| vs |m − n| plotted from toy.py; line grows point by point.
- `recap`: the L3 picture returns: "absolute rotation in, relative offset out".

## Verification

- `tests/test_toy.py`: score invariance under (m, n) → (m + s, n + s) for 2-D and d = 8;
  elementwise form == block-diagonal matmul; R(a)ᵀ = R(−a), R(a)R(b) = R(a + b); table values.
- Per lesson: render at `-l`, contact sheet of last frames, read every tile; no SAFE-AREA lines.
- `join_check.py` SSIM ≥ 0.98 at every non-roadmap join; final render twice ("0 to render").

## Left to the builder

Exact layout coordinates, timings, caption wording (≤ 6 words), roadmap labels.
