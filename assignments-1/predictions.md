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
  - — no prediction written down before the run (result recorded only)
- **Sources:**
  - `report.md`
  - `quiz-assignments.md`
  - `experiments/summary/results/p2_scaling_law.csv`
  - `experiments/summary/results/p3_p4.csv`

## Scorecard (as of 2026-12-20)

| Who | ✅ | 🟡 | ❌ | Scored |
|---|---|---|---|---|
| me | 4 (#1, #11, #14, #20) | 3 (#3, #13, #26) | 2 (#21, #22) | 9 |
| Claude | 6 (#2, #4, #8, #9, #10, #12) | 1 (#5) | 2 (#6, #7) | 9 |

Four rows (#15–#18) have results but no prediction. c7 is queued with no prediction yet.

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
| 14 | 2026-12-18 | Quiz P1 medium: lr 9e-3, wd 1.0; A wsd0.2/0% warmup, B wsd0.2/20%, C linear/10% | me | **C < B < A.** wd 1.0 is too strong for all three. Warmup protects against jumping straight to a high LR, so A (no warmup) is worst. Linear decay beats holding the peak LR, so C is best. | C **3.058** < B **3.209** < A **3.358** | ✅ |
| 15 | 2026-12-18 | P3: weight-init seed only (4 seeds, deterministic): SD of final val loss | me | *(not recorded before the runs)* | SD **0.0028** (2.9240, 2.9272, 2.9281, 2.9309; range 0.007) | — |
| 16 | 2026-12-18 | P4a: flip one token at load: final-loss gap vs reference | me | *(not recorded before the runs)* | **−0.0004** (2.9268 vs 2.9272): about 1/7 of the init-seed SD | — |
| 17 | 2026-12-18 | P4b: weight noise 1e-6 / 1e-4 / 1e-2 at T=1000; 1e-4 at T=1000 / 4000 / 8000 | me | *(not recorded before the runs)* | Every kick shows, but small. At T=1000, all sizes leave the same −0.0002 to −0.0003. At T=4000 and 8000: −0.00001. **Later = smaller.** | — |
| 18 | 2026-12-18 | c8: epochs (4, 16, 64) × dropout (0, 0.2, 0.4) at d8 | me | *(not recorded before the runs)* | **Yes.** Best dropout: 0 at 1–4 epochs, 0.2 at 16, 0.4 at 64. 64 ep without dropout: val 9.87 | — |
| 19 | 2026-12-19 | c7: QK-norm at lr 1e-2, d4–d7 (completes the QK-norm × lr 2×2) | me | *(not recorded before the runs)* | Same as the baseline at d4–d5 (−0.003, −0.002); falls behind from d6: +0.009, +0.013, +0.024 (d8). No blow-up at any depth. | — |
| 20 | 2026-12-19 | P3: data order only (data seeds 1–3, deterministic) vs init seed only (SD 0.0028) | me | Won't spread much more than init. It depends on what share of the data points the order changes. | Data-order SD **0.0014** (n=4) vs init SD 0.0028: no larger, if anything half. | ✅ |
| 21 | 2026-12-19 | P3: init + data seed varied together (seeds 4–13, standard recipe) vs init seed only | me | **Bigger** spread than init alone. | SD **0.0028** (n=10), exactly the init-only SD (0.0028, n=4). | ❌ |
| 22 | 2026-12-19 | P3 quiz: which change more than doubles the seed SD (lr 0.009 or bs 16)? | me | **bs 16: yes**, since 4× more steps gives more room for the runs to drift apart. **lr 0.009: no.** | bs 16: **1.21×** (SD 0.0034). lr 0.009: **2.10×** (SD 0.0059). The reverse of the prediction. | ❌ |
| 23 | 2026-12-19 | P5 quiz: lr 0.009 (3× the default) at d8, terminal loss vs standard | me | *(not recorded before the run)* | **2.9485, +0.022** over standard: bin (a) ≤ +0.05. Early curve sits above standard, then catches up during the decay. | — |
| 24 | 2026-12-20 | P3(c): seed SD at d6 and d10 (n=8 each) vs d8 (0.0028, n=10). Does the spread shrink for bigger, lower-loss models? | me | *(write yours before the runs finish)* | — | ⏳ |
| 25 | 2026-12-20 | P4(a): delete / insert / replace one sequence (of 600k), deterministic. Final gap vs reference: bigger or smaller than the 1-token flip (−0.0004)? Which mode moves it most? | me | *(write yours)* | — | ⏳ |
| 26 | 2026-12-20 | P7: no QK-norm at lr 1e-2 (4.165). Rank A warmup 10%, B clip 0.1, C β2 0.99, D lr 6e-3; which end below 3.0? | me | **D > B > A > C** (best → worst). C worst: too-fast updates. | A **2.948** < D 3.578 < B 4.146 < C 4.328. Only A below 3.0. Seed-1 control also blows up (4.131). | 🟡 |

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

**#9, c2.** This run changed two things at once: no QK-norm and lr 1e-2. #13 (c6) separates them.

**#11, #12, c5: dropout on repeated data.**
- Both predictions held, and the result went further than either: with dropout, loss **falls with depth again** (3.468 at d4 → 3.151 at d8), so dropout brings back a working scaling law on repeated data. Without dropout (c1) the best depth was d5.
- At d4, dropout still hurts (+0.074). That model barely overfits, so dropout only removes capacity. Dropout pays off once val − train is large: the crossover is at d5–d6, where c1's gap is about 0.36–0.56.
- Caveat on val − train: the c5 train loss is measured with dropout on, so it is inflated and the gap looks smaller than it is. The val-loss comparison is the reliable one.

**#13, c6: no QK-norm at lr 3e-3.**
- Right: no blow-up. Removing QK-norm costs only 0.01–0.03 at lr 3e-3.
- Only partly right: the cost grows from d4 (+0.011) to d6 (+0.027), then stays flat (+0.018, +0.024). That is not a clear "falls further behind with depth".
- So c2's collapse came from the **combination** of no QK-norm and high lr, not from removing QK-norm alone. At lr 1e-2, d8, removing QK-norm costs +1.215. c7 (QK-norm at lr 1e-2, d4–d7) will show where that cost begins.

**#14, quiz medium.**
- The ranking was right, and the gaps are large: 0.15 between each run, about 50× the run-to-run SD.
- Even the best run (C, 3.058) is +0.13 behind the default recipe, because wd 1.0 is far too strong at lr 9e-3 (lr × wd × steps ≈ 84).
- A's curve spikes repeatedly early on. Zero warmup at a high LR destabilizes training, which fits your warmup reasoning.

**#19, c7: QK-norm at lr 1e-2.**
- With QK-norm, lr 1e-2 is safe at every depth: no spikes, no blow-up. It only costs a little at larger depths (+0.024 at d8, about 8 init-seed SDs).
- So the 2×2 reads: QK-norm alone costs 0.01–0.03 (c6), high lr alone costs 0–0.02 (c7), **both together** cost up to +1.2 (c2). The failure is an interaction, not a sum.
- c6 and c7 land on almost the same curve (d8: 2.950 and 2.950).

**#20, data order.** Right: data order spread final loss *less* than init (SD 0.0014 vs 0.0028). With n=4, each SD is only good to about ±40%, so "no larger" is the safe reading, not "half".
- The reshuffle changes 100% of the batch order but 0% of the content. Each run still sees the same 614M tokens once, and averaged over 9,375 steps the order mostly cancels out.

**#21, all sources together.** Wrong: SD 0.0028, identical to init alone.
- Independent sources add as variances: √(0.0028² + 0.0014²) = 0.0031. That is only 11% above init alone, well inside the ±25% uncertainty of a 10-seed SD. So "bigger" could not show up at this n even if it is true.
- Lesson: spread from a second, smaller source is nearly invisible. The biggest source dominates.

**#22, P3 quiz: which change doubles the SD.** Wrong both ways: lr 0.009 is the one at 2.10×; bs 16 is at 1.21×.
- Why bs 16 does not: more steps, but each step is a smaller, noisier move at the same lr, and those noises average out over 4× as many updates. More steps ≠ more divergence.
- Why lr 0.009 does: P4 showed that a perturbation grows more when the LR is high. A recipe that runs near the edge of stability amplifies every seed difference, and in panel C of `seed_spread.png` the lr 0.009 spread stays about 2× above standard for the whole second half of training.
- Caveat: 2.10× is right on the threshold, and a 10-seed SD is uncertain by ±25%. The direction (lr ≫ batch size) is solid; "exactly more than double" is not.

**#26, P7: rescuing no-QK-norm at lr 1e-2.** C worst and D ahead of B were right; A (warmup) was placed third but is the only full rescue (2.948, same as QK-norm at lr 1e-2). Clipping does nothing because Adam normalizes the update; β2 0.99 reacts late to gradient spikes. #24 and #25 are predicted live in the UI.

**#23, P5 quiz.** lr 0.009 ends only +0.022 behind standard. 3× the best lr costs very little here, consistent with #1: a too-high lr is cheaper than a too-low lr (lr 3e-4, 10× too low: +0.221).

**#15–#18: no predictions were written down before these runs,** so these rows record results only. For next time, the noise floor is now measured:
- Different init seeds: SD ≈ 0.003.
- Same seed, tiny perturbation: ≈ 0.0003.
- So differences below ~0.005 between two single runs are not meaningful.

## Earlier verdicts re-checked against the noise floor

P3 measured how much a single run varies with the init seed alone: SD ≈ **0.003**. A gap between two single runs is only meaningful well above that (rule of thumb: > 0.005–0.01). Data-order and hardware noise are not yet measured, so the true floor is at least this.

| # | Gap the verdict relies on | Above noise? | Effect on the verdict |
|---|---|---|---|
| 4 | d10 error +0.005, d11 −0.003 | No, inside noise | ✅ holds even more strongly: the prediction is as good as a rerun |
| 5 | dropout d11 error +0.017 | Yes (~6 SD) | 🟡 holds |
| 6 | lr 3e-2 errors −0.022, −0.041 | Yes | ❌ holds |
| 7 | b1 vs baseline ≤ 0.006 | No | ❌ holds: no measurable effect at all |
| 13 | c6 vs baseline +0.011 to +0.027 | Yes at d5–d8; borderline at d4 | 🟡 holds. "Grows with depth" (d4 → d6) is about 5 SD, the flattening after d6 is within noise. |
| 1, 14 | gaps 0.05–0.15 | Yes (15–50 SD) | ✅ holds |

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
| **c7 (QK-norm, lr 1e-2)** | 3.288 | 3.152 | 3.066 | 2.998 | 2.950 (p1 lr-tuning-v1) |

Quiz P1 medium (#14), lr 9e-3, wd 1.0:

| Run | Schedule | Warmup | Loss |
|---|---|---|---|
| A | wsd0.2 | 0% | 3.358 |
| B | wsd0.2 | 20% | 3.209 |
| C | linear | 10% | 3.058 |

P3: init seed (deterministic, data order fixed):

| Init seed | 42 | 1 | 2 | 3 | SD |
|---|---|---|---|---|---|
| Final val loss | 2.9272 | 2.9240 | 2.9309 | 2.9281 | 0.0028 |

P4: one perturbation vs the seed-42 reference (2.9272):

| Perturbation | Final val − reference |
|---|---|
| 1 token flipped at load | −0.00044 |
| noise 1e-6 at step 1000 | −0.00035 |
| noise 1e-4 at step 1000 | −0.00031 |
| noise 1e-2 at step 1000 | −0.00023 |
| noise 1e-4 at step 4000 | −0.00001 |
| noise 1e-4 at step 8000 | −0.00001 |

Epochs × dropout at d8 (614M tokens trained in every run):

| Epochs (unique tokens) | dropout 0 | dropout 0.2 | dropout 0.4 |
|---|---|---|---|
| 1 (614M) | **2.926** | 3.062 | — |
| 4 (154M) | **2.965** | 3.072 | — |
| 16 (38M) | 3.519 | **3.151** | 3.272 |
| 64 (9.6M) | 9.870 | 3.796 | **3.491** |

### P3: spread of final val loss across seeds

| Group | What varies | n | Mean | SD | SD / standard |
|---|---|---|---|---|---|
| init only (deterministic) | model seed | 4 | 2.9276 | 0.0028 | 1.01 |
| data only (deterministic) | data order | 4 | 2.9269 | 0.0014 | 0.50 |
| standard | both seeds + kernel nondeterminism | 10 | 2.9305 | 0.0028 | 1.00 |
| lr 0.009 | both seeds + kernels | 10 | 2.9498 | 0.0059 | **2.10** |
| batch 16 | both seeds + kernels | 10 | 2.9325 | 0.0034 | 1.21 |

### P5 quiz: terminal loss vs standard (2.926)

| Option | Final val | Gap |
|---|---|---|
| A standard d8 | 2.9261 | +0.000 |
| B batch size 256 | 3.0169 | +0.091 |
| C lr 3e-4 | 3.1473 | +0.221 |
| D lr 9e-3 | 2.9485 | +0.022 |

