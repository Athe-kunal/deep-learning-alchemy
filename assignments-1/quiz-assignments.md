# Quiz practice: A1 Basics

Worked answers to the example quiz questions in `a1_basics.pdf`, with the
reasoning steps and the runs that back them up. Run numbers come from
`report.md` and `experiments/summary/plots/`.

---

## Problem 1, example question (easy, p. 6)

### Question

Starting from the d8 recipe, rank three configurations by final loss, from
lowest to highest:

- **A:** lr 0.003, batch 64 (the default recipe)
- **B:** lr 0.001, batch 128
- **C:** lr 0.009, batch 128

### Reasoning

1. **A is the default recipe.** Its final validation loss is **2.927**.
2. **Doubling the batch halves the number of optimizer steps.** The token budget
   is fixed, so batch 128 gets 4,687 steps instead of 9,375. Fewer steps need a
   higher learning rate to cover the same ground.
3. **The √ rule gives the best learning rate at batch 128:**
   3e-3 × √2 ≈ **4.2e-3**. The rule gives the location of the best learning
   rate, not the cost of missing it.
4. **Measure each config's distance from that best learning rate:**
   - B (1e-3) is about **4× too low**.
   - C (9e-3) is about **2× too high**. It is not on the √ rule; even linear
     scaling would give only 6e-3.
5. **The two sides of the best learning rate are not equally costly.** At
   batch 64, with the same 3× distance on each side:
   - Too low (lr 1e-3): 2.977 − 2.927 = **+0.050**
   - Too high (lr 1e-2): 2.950 − 2.927 = **+0.023**

   A too-low learning rate costs about twice as much.
6. **Why the low side is worse:** with a fixed token budget, a too-low learning
   rate never travels far enough, and nothing later recovers that. A too-high
   learning rate adds noise, but linear decay to zero removes most of it at the
   end. This only holds while training stays stable: lr 3e-2 already costs
   +0.086, and lr 3e-1 diverges.
7. **Estimate C** from the batch 128 runs around it:

   | bs 128 lr | 4e-3 | 6e-3 | **9e-3 (C)** | 1e-2 |
   |---|---|---|---|---|
   | loss | 2.935 | 2.939 | **≈ 2.95** (interpolated) | 2.956 |

8. **Estimate B:** two effects add up.
   - B is 4× too low, on the costly side.
   - Batch 128 has only half the steps, so a low learning rate covers even less
     ground. At lr 3e-3, going from batch 64 to batch 128 already costs +0.025
     (2.927 → 2.952).

   So B should be worse than batch 64 at lr 1e-3 (2.977) and better than
   batch 64 at lr 3e-4 (3.147). Predicted: **≈ 3.00–3.03**.
9. **Check against noise:** the gaps (0.02 and 0.05) are 10× or more the
   run-to-run noise at these learning rates (about 0.002), so the ranking is
   reliable.

### Answer

**A (2.927) < C (≈ 2.95) < B (≈ 3.01)**

### Check run

- **Run:** `model-d8-lr0.001-bs128-tok614M-quiz-check-v1` (tag `quiz-check-v1`)
- **Defined in:** `experiments/a1_basics/p1_hyperparameters.py`
- **Config:** batch 128, lr 1e-3, 1% warmup
- **Measured B: 3.024**, inside the predicted 3.00–3.03 range.
- **Verdict:** the ranking **A (2.927) < C (≈ 2.95) < B (3.024)** holds. B is
  0.098 worse than A and about 0.07 worse than C.
- **What B confirms:** at batch 128, lr 1e-3 (4× too low) costs 0.089 against
  the best batch 128 run (lr 4e-3, 2.935). At batch 64, lr 1e-3 (3× too low)
  cost 0.050. Fewer steps make a too-low learning rate even more expensive.

### Takeaway

1. **With a fixed token budget, a too-low learning rate is the expensive
   mistake.**
2. **A too-high learning rate is forgiving, but only until training becomes
   unstable.**
3. **When the batch size changes, place the best learning rate with the √ rule,
   then use the shape of the curve to judge how costly each miss is.**

---

## Problem 1, example question (medium, p. 7)

**Status:** open, waiting for your ranking.

### Question

Start from the d8 recipe with peak **lr 0.009** and **weight decay 1.0**, and
keep the 600,000-sequence budget. Rank these three runs by final validation
loss:

| Run | schedule | warmup |
|---|---|---|
| A | wsd0.2 | 0% |
| B | wsd0.2 | 20% |
| C | linear | 10% |

### Questions to reason through

1. **Is weight decay 1.0 too high at lr 9e-3?** Compute lr × wd × steps
   (9,375 steps) and compare it with the 3–10 range that worked in panel F.
2. **What does warmup protect against, and does it matter more at high learning
   rate?** At lr 3e-2, warmup 1% scored 3.013, 3% scored 2.992, and 9% scored
   2.967.
3. **wsd0.2 spends 80% of training at peak learning rate.** At lr 1e-2, wsd0.2
   scored 2.997 while linear scored 2.950. What does that suggest at 9e-3?
