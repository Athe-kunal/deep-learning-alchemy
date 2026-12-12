# RoPE ManimGL Lecture Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the RoPE deck as a ManimGL + manim-slides lecture where every → press changes the equation and the vectors together.

**Architecture:** App folder from the manim-lecture scaffold (`style.py` Lesson with lazy beats, `render.py` per-section cached parallel renders, `sidebar.py`). `toy.py` computes every number; `stage.py` holds the persistent plane widget (q/k arrows, angle arc, live score) with `build`/`restore` so sections join invisibly. One file per lesson.

**Tech Stack:** manimgl 1.7.2, manim-slides 5.7 (pyqt6), numpy, pytest, uv.

**Spec:** `docs/superpowers/specs/2026-12-10-rope-manim-design.md`

## Global Constraints

- App dir `yt-videos/video-1/rope-manim/`, own uv venv (never a root workspace member).
- Make targets `rope-manim`, `rope-manim-html`, `rope-manim-qt`, `rope-manim-render`, `rope-manim-test`, `rope-manim-clean`; default quality `auto`, `Q=-l` for 480p.
- Colours: q blue, k orange, offset/angle gold, R teal; pairs (d = 8) one colour each; via `TEX_COLORS`.
- Toy values: θ = 30°, q = (1.0, 0.5), k = (0.8, −0.2); (m, n) = (3,1), (5,3), (9,7), then (4,1); d = 8, base 10000, θ_i = 1, 0.1, 0.01, 0.001.
- Captions ≤ 6 words; no `self.wait()`; no section named `setup`; gotchas in the skill's `references/gotchas.md`.
- Score convention: ⟨R(mθ)q, R(nθ)k⟩ = qᵀR((n − m)θ)k = Re[q k̄ e^{i(m−n)θ}].

## Review Focus

- Sign of the offset: on-screen arc/labels say the angle from k to q is (m − n)θ; test pins `score(m, n) == q @ rot((n - m) θ) @ k`.
- Live readouts crossing zero show `0.00`, never `-0.00` (round + 0.0).
- Section joins: the first frame of a continuing section equals the last frame of the previous one (join_check SSIM ≥ 0.98).
- Nothing outside the 16:9 frame (no SAFE-AREA lines in any render).
- Re-running the render with no edits renders 0 sections.

---

### Task 1: Scaffold + toy maths

**Files:** Create `yt-videos/video-1/rope-manim/` via `new_lecture.sh`; `toy.py`; `tests/test_toy.py`; Makefile block.

**Interfaces — Produces (toy.py):** `THETA: float` (π/6), `Q, K: np.ndarray` (2,), `rot(a) -> (2,2)`, `rope2(v, pos) -> (2,)`, `score2(m, n) -> float`, `angle(v) -> float`, `PAIRS_THETA: np.ndarray` (4,), `Q8, K8: np.ndarray` (8,), `block_diag_R(m) -> (8,8)`, `rope8(v, m) -> (8,)` (elementwise form), `rotate_half_pairs(v) -> (8,)` (−x2, x1, …), `score8(m, n)`, `pair_scores(m, n) -> (4,)`, `decay_bound(max_dist) -> np.ndarray`.

- [ ] Tests: `rot(a).T ≈ rot(-a)`; `rot(a) @ rot(b) ≈ rot(a + b)`; `score2(m,n) ≈ Q @ rot((n-m)*THETA) @ K`; `score2(3,1) == score2(5,3) == score2(9,7)` and `!= score2(4,1)`; `norm(rope2(Q, m)) ≈ norm(Q)`; `rope8(v, m) ≈ block_diag_R(m) @ v`; `pair_scores(m+s, n+s) ≈ pair_scores(m, n)`; `PAIRS_THETA ≈ [1, .1, .01, .001]`; `decay_bound` non-increasing on average (first 10 mean > last 10 mean).
- [ ] Run `make rope-manim-test` → FAIL; implement; → PASS. Commit.

### Task 2: Stage widget + smoke render

**Files:** `style.py` (colours, `TEX_COLORS`), `stage.py`.

**Interfaces — Produces:** `Plane2(scale, center)` with `.q_arrow`, `.k_arrow`, `.arc` (gold, k→q), `.score` live readout, `set_positions(m, n)` (instant), `anim_to(m, n, run_time)` → Animation driving ValueTrackers `m`, `n`; `vec_column(values, color)` column of numbers in brackets.

- [ ] Throwaway smoke scene with every widget, render `-l`, read last frame. Commit.

### Task 3: L3 Why only m − n survives (core) — sections `derive`, `shift`, `change`
### Task 4: L2 Rotate by position — `matrix`, `positions`, `both`
### Task 5: L1 Attention can't see order — `scores`, `shuffle`, `absolute`, `goal`
### Task 6: L4 Complex view — `complex`
### Task 7: L5 Many dimensions — `pairs`, `ladder`, `clocks`, `ambiguity`, `sum`
### Task 8: L6 In practice — `elementwise`, `facts`, `decay`, `recap`

Each lesson task: write the lesson per the spec's lesson plan (every beat changes the equation and the picture together, numbers from toy.py) → `uv run python render.py L<N> --quality=-l` → `sheet.sh` contact sheet → read every tile (state matches caption, no overlaps, no SAFE-AREA) → fix → add to `render.LESSONS` → commit.

### Task 9: Finish

- [ ] `join_check.py` SSIM ≥ 0.98 at every non-roadmap join.
- [ ] `make rope-manim-render` twice: second says `0 to render`.
- [ ] Delete `video-1/rope_slides.py`, `video-1/render.py`, old `slides/` + `media/`, old `rope-slides` make targets. Commit.
