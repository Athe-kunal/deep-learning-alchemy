# Predictions log

Each prediction is written down **before** the run finishes, then scored against the result. The point is
to train intuition, so wrong calls stay in the table.

- **Loss** = final validation loss.
- **Who:** "me" = my own prediction; "Claude" = Claude's prediction.
- **Verdict:**
  - ✅ right
  - 🟡 partly right
  - ❌ wrong
  - ⏳ pending
- **Sources:**
  - `report.md`
  - `quiz-assignments.md`
  - `experiments/summary/results/p2_scaling_law.csv`

## Summary

| # | Date | Experiment | Who | Prediction | Result | Verdict |
|---|---|---|---|---|---|---|
| 1 | 2026-12-16 | Quiz P1 easy: rank A (bs64 lr3e-3), B (bs128 lr1e-3), C (bs128 lr9e-3) | me | A best (2.927); C beats B; B worst | A 2.927 < C ≈2.95 < B **3.024** | ✅ |
| 2 | 2026-12-16 | Same quiz: loss of B | Claude | 3.00–3.03 | **3.024** | ✅ |
| 3 | 2026-12-17 | Dropout 0.2 at large depth (d20) | me | d20 is overparameterized, so dropout regularizes and gets close to the baseline | Penalty shrinks +0.170 (d5) → +0.105 (d10), then +0.106 (d11). Dropout never beats the baseline. | 🟡 |
| 4 | 2026-12-17 | Baseline d10, d11 from the d4–d9 fit | Claude | d10 **2.844**, d11 2.813 | d10 **2.849** (+0.005), d11 **2.810** (−0.003) | ✅ |
| 5 | 2026-12-17 | Dropout d10, d11 from the d4–d9 fit | Claude | d10 2.947, d11 2.899 | 2.954 (+0.007), 2.916 (+0.017) | 🟡 |
| 6 | 2026-12-17 | lr 3e-2 d10, d11 from the d4–d9 fit | Claude | d10 2.985, d11 2.969 | 2.962 (−0.022), 2.928 (−0.041) | ❌ |
| 7 | 2026-12-17 | b1: lr = 3e-3·8/depth | Claude | Steeper slope, still a clean power law | α 0.240 → 0.233; every depth within 0.006 of baseline | ❌ |
| 8 | 2026-12-17 | c1: 38M tokens × 16 epochs | Claude | Curve bends upward with size | Best at d5 (3.346), rising to 3.519 at d8 | ✅ |
| 9 | 2026-12-17 | c2: no QK-norm, lr 1e-2 | Claude | Larger models spike or diverge first | d4–d5 fine (3.300, 3.259), then d6 3.815 → d8 4.165 | ✅ |
| 10 | 2026-12-17 | c3: bs 1024, lr 1.2e-2 | Claude | Gap to baseline changes with depth | Gap grows from +0.158 (d4) to +0.297 (d8) | ✅ |
| 11 | 2026-12-18 | c5: repeated data + dropout 0.2 | me | Won't beat the baseline, but beats c1 (no dropout) as overfitting grows | Above the baseline at every depth. vs c1: +0.074 (d4), +0.010 (d5), −0.103 (d6), −0.237 (d7), −0.367 (d8) | ✅ |
| 12 | 2026-12-18 | c5: repeated data + dropout 0.2 | Claude | Above the baseline at every depth. Beats c1 at d6–d8 but not at d4. val − train at d8 < 0.5 (c1: 1.05). | All three held. val − train at d8 = 0.146. | ✅ |
| 13 | 2026-12-18 | c6: no QK-norm, lr 3e-3 | me | With QK-norm (the baseline) scales better with depth, so c6 falls behind it more as depth grows. lr 3e-3 causes few spikes, though, so no blow-up like c2, and QK-norm may barely matter at this lr. | Gap to baseline: +0.011, +0.021, +0.027, +0.018, +0.024 (d4–d8). No blow-up. | 🟡 |
| 14 | — | Quiz P1 medium: lr 9e-3, wd 1.0; A wsd0.2/0% warmup, B wsd0.2/20%, C linear/10% | me | **C < B < A.** wd 1.0 is too strong for all three. Warmup protects against jumping straight to a high LR, so A (no warmup) is worst. Linear decay beats holding the peak LR, so C is best. | — | ⏳ |
| 15 | 2026-12-18 | P3: weight-init seed only (4 seeds, deterministic): SD of final val loss | me | *(0.0001 / 0.001 / 0.01?)* | — | ⏳ |
| 16 | 2026-12-18 | P4a: flip one token at load: final-loss gap vs reference | me | *(write yours)* | — | ⏳ |
| 17 | 2026-12-18 | P4b: weight noise 1e-6 / 1e-4 / 1e-2 at T=1000; 1e-4 at T=1000 / 4000 / 8000 | me | *(which kicks still show at the end, and does later = bigger or smaller final gap?)* | — | ⏳ |
| 18 | 2026-12-18 | c8: epochs (4, 16, 64) × dropout (0, 0.2, 0.4) at d8 | me | *(does the best dropout rise with epochs?)* | — | ⏳ |

## Notes on each verdict

**#1, quiz easy.**
- The ranking was right. One part of the reasoning was off: C (9e-3) is **3×** the base lr, not √2× it. The √ rule puts the best bs128 lr at 4.2e-3.
- Lesson: at a fixed token budget, a too-low lr costs about 2× more than a too-high lr at the same distance.

**#3, dropout at d20.**
- The direction was right through d10: the penalty narrowed.
- The reason was wrong. Every run sees each token once, so there is nothing to overfit: baseline val − train ≈ +0.03 at every depth.
- d20 trains on only about 1.3 tokens per parameter, which is data-starved, not overparameterized. #11/#12 test the real version of this idea: dropout once there *is* overfitting.

**#5, #6, fits that missed.**
- The dropout fit's floor ε ≈ 0.07 was implausible to begin with.
- The lr 3e-2 fit read the flattening at d8–d9 as a floor, but the bigger models did better than predicted.
- Lesson: a mistuned recipe gives a fit that reflects the mistuning.

**#7, b1.** lr 3e-3 is already close to optimal across d4–d9, so scaling lr with width barely moved anything.

**#11, #12, c5: dropout on repeated data.**
- Both predictions held, and the result went further than either: with dropout, loss **falls with depth again** (3.468 at d4 → 3.151 at d8), so dropout brings back a working scaling law on repeated data. Without dropout (c1) the best depth was d5.
- At d4, dropout still hurts (+0.074). That model barely overfits, so dropout only removes capacity. Dropout pays off once val − train is large: the crossover is at d5–d6, where c1's gap is about 0.36–0.56.
- Caveat on val − train: the c5 train loss is measured with dropout on, so it is inflated and the gap looks smaller than it is. The val-loss comparison is the reliable one.

**#13, c6: no QK-norm at lr 3e-3.**
- Right: no blow-up. Removing QK-norm costs only 0.01–0.03 at lr 3e-3.
- Only partly right: the cost grows from d4 (+0.011) to d6 (+0.027), then stays flat (+0.018, +0.024). That is not a clear "falls further behind with depth".
- So c2's collapse came from the **combination** of no QK-norm and high lr, not from removing QK-norm alone. At lr 1e-2, d8, removing QK-norm costs +1.215. c7 (QK-norm at lr 1e-2, d4–d7) will show where that cost begins.

**#9, c2.** This run changed two things at once: no QK-norm and lr 1e-2. #13 (c6) separates them.

## Reference numbers for scoring (blank = pending)

c5 vs c1 vs baseline. The prediction is about the c5 row.

| Depth | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|
| baseline (fresh data) | 3.291 | 3.154 | 3.057 | 2.985 | 2.926 |
| c1 (repeated, no dropout) | 3.394 | 3.346 | 3.364 | 3.429 | 3.519 |
| c1 val − train | +0.217 | +0.361 | +0.557 | +0.791 | +1.054 |
| **c5 (repeated + dropout 0.2)** | 3.468 | 3.355 | 3.261 | 3.192 | 3.151 |
| **c5 val − train** | −0.069 | −0.026 | +0.025 | +0.079 | +0.146 |

c6 vs c2 vs baseline:

| Depth | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|
| baseline (QK-norm, lr 3e-3) | 3.291 | 3.154 | 3.057 | 2.985 | 2.926 |
| c2 (no QK-norm, lr 1e-2) | 3.300 | 3.259 | 3.815 | 3.987 | 4.165 |
| **c6 (no QK-norm, lr 3e-3)** | 3.302 | 3.175 | 3.084 | 3.002 | 2.950 |
| **c7 (QK-norm, lr 1e-2)** | | | | | 2.950 (p1 lr-tuning-v1) |

Quiz P1 medium (#14), lr 9e-3, wd 1.0:

| Run | Schedule | Warmup | Loss |
|---|---|---|---|
| A | wsd0.2 | 0% | |
| B | wsd0.2 | 20% | |
| C | linear | 10% | |
