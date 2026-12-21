# Experiment Report

## LR tuning (`lr-tuning-v1`): why activations rise and gradients fall with LR

Setup: d8 model, 600k sequences × 1024 tokens, AdamW, linear decay, weight
decay 0.1, LRs 1e-4 to 3e-2. Plot:
`experiments/lr_tuning/plots/lr-tuning-v1_loss_summary.png`. RMS metrics come
from `module_rms_logging.py` (`logging/rms/...` in TensorBoard). Gradients are
measured before clipping.

**Observation:** as the learning rate increases, `rms/global/activation` goes
up while `rms/global/gradient` goes down.

**Explanation:** higher learning rates make the weights grow larger, and that
does two things:

- The activations being logged scale up with the weights.
- The next RMSNorm divides that scale back out, so the loss barely depends on
  how large the weights are. When scaling a weight doesn't change the loss, its
  gradient has to shrink as the weight grows.

So both curves are driven by one thing, weight size, with opposite signs.

### Step 1: higher learning rate → larger weights

AdamW divides each update by the gradient's recent size, so each step changes
every weight by roughly the learning rate, whatever the gradient's size. Larger
steps push the weights further from where they started. The weight decay that
would pull them back is also proportional to the learning rate, and at 1e-4 it
is too weak to act within one run.

| LR | weight RMS (end) | activation RMS (end) | gradient RMS (end) |
|---|---|---|---|
| 1e-4 | 0.042 (≈ starting value) | 1.38 | 2.4e-4 |
| 1e-3 | 0.052 | 1.85 | 3.7e-5 |
| 3e-3 | 0.089 | 2.58 | 2.3e-5 |
| 1e-2 | 0.174 | 3.87 | 1.6e-5 |
| 3e-2 | 0.403 | 8.29 | 1.3e-5 |

At 1e-4 the weights end almost exactly where they started (0.0420 vs 0.0422).
At 3e-2 they're about 10× larger.

### Step 2: larger weights → larger activations

The logger's `global/activation` metric pools the outputs of every layer that
has its own weights. Most of those are linear layers (`q_proj`, `up_proj`, …),
and each one's input comes from an RMSNorm, so its input has a fixed size. Its
output therefore grows in step with its weight matrix. That's why activations
rise with the learning rate: they're tracking weight size.

### Step 3: larger weights → smaller gradients

Every block starts with an RMSNorm, and queries and keys get their own norm
(`qk_norm=True`). For a weight `W` whose output is normalized before it's used:

- Scaling the weight doesn't change the loss: `loss(c·W) = loss(W)` for any
  `c > 0`.
- Differentiating that gives `∇loss(c·W) = ∇loss(W) / c`.

So if a weight grows c times larger, its gradient becomes c times smaller.
Geometrically, the loss only depends on the direction of `W`. The gradient
measures how fast the loss changes as `W` moves, and a long vector has to move
further to change direction by the same angle.

The check is that the product of the weight's size and the gradient's size
should stay roughly constant across learning rates, even while each factor
changes a lot. `layers.4.mlp.up_proj`, whose output passes through the next
RMSNorm:

| LR | weight | gradient | weight × gradient |
|---|---|---|---|
| 1e-3 | 0.050 | 2.40e-5 | 1.20e-6 |
| 3e-3 | 0.083 | 1.34e-5 | 1.11e-6 |
| 1e-2 | 0.129 | 9.04e-6 | 1.17e-6 |
| 3e-2 | 0.167 | 6.68e-6 | 1.12e-6 |

The weight grows 3.3× and the gradient shrinks 3.6×, while the product stays
within about 8%. `q_proj` behaves the same way through most of the range. Its
output feeds the query norm, so this invariance holds exactly for it.

**The output layer is a useful counter-example.** `lm_head` feeds the softmax
directly, with no norm after it. Making it larger makes the predictions more
confident, so its size does change the loss. Its gradient drops only 2× while
its weight grows 3×, and the product rises steadily (3.8e-6 → 5.4e-6). The
opposite trend appears only where a norm sits after the weight.

### Two smaller effects

- **Low learning rates also mean higher loss, which means bigger gradients.**
  At 1e-4 the model is much less trained (loss 3.48 vs 2.93) and still far from
  a minimum, so its gradients are larger for that reason too. That's why the
  overall weight × gradient product is noticeably higher at 1e-4 (9.9e-6 vs
  about 2e-6). Weight size and how trained the model is both push the gradient
  the same way here.
- **The activation spike at 3e-2 is a separate problem.** Activation RMS hit
  1355 at step 100, then settled to about 8 by the end. That's an early
  training instability, not the steady effect above, and it matches the 3e-2
  loss curve doing badly early on.

### What this means for training

Under AdamW the real step size for a normalized weight is the update size
relative to the weight's size, roughly `lr / ‖W‖`. Weights grow faster at high
learning rates, which partly slows their own effective step size, so the loss
is fairly forgiving across 1e-3 to 1e-2. Weight decay matters here as more than
regularization: it keeps `‖W‖` from growing without limit and so controls that
effective step size. That makes the weight decay × learning rate interaction
worth testing.

## Summary of all runs so far (as of 2026-12-16)

Figure: `experiments/summary/plots/all_experiments.png`. Regenerate with
`uv run python -m experiments.summary.plot_all_experiments`. All runs train
d8 on the same 614M tokens. "Default" = bs 64, lr 3e-3, linear decay, 1%
warmup, weight decay 0.1 (final val loss 2.926).

Interaction figure: `experiments/summary/plots/interactions.png`
(`uv run python -m experiments.summary.plot_interactions`). It lays out every
finished run by hyperparameter value instead of by experiment: (A) loss vs
LR per batch size, (B) LR × weight decay, (C) LR × warmup, (D) schedule × LR,
(E) schedule × weight decay, (F) loss vs lr × wd × steps. Untried grid cells
are hatched.

**Best so far: lr 1e-2 with 9% warmup (bs 64, wd 0.1, linear): 2.915
(−0.011 vs default).** Next: wd 0.2 at lr 3e-3 (2.918) and wsd0.4 (2.921).
The assignment sweeps (parts a–c) are analyzed in their own section below.

### Run-to-run noise

Two configs were accidentally run twice:

| config | run 1 | run 2 | difference |
|---|---|---|---|
| default (bs 64, lr 3e-3, linear) | 2.9261 | 2.9276 | 0.0015 |
| bs 128, lr 3e-2, ~93 warmup steps | 3.0233 | 3.0410 | 0.018 |

At the default learning rate, differences under about 0.005 aren't meaningful.
At high learning rates the spread is about 10× larger (the lr 3e-2 bs 128 run
also showed a loss spike around 450M tokens), so single high-LR runs are weak
evidence. Each row is one pair, so these are rough guides.

### LR schedule (bs 64, lr 3e-3)

| schedule | final val loss | vs default |
|---|---|---|
| linear | 2.928 | ≈ 0 |
| wsd0.2, 20% warmup | 2.931 | +0.005 |
| cosine | 2.934 | +0.008 |
| wsd0.2, 1% warmup | 2.936 | +0.010 |
| constant, 1% warmup | 3.097 | +0.171 |
| constant, **no warmup** | 3.181 | +0.255 |

- Any schedule that decays to zero lands within about 0.01 of linear. The wsd
  runs trail for most of training and catch up in the final 20% decay phase.
- The first constant run differed in two ways: `ConstantScheduler` used to
  ignore `warmup_percent` and start at full LR on step 0, so its +0.255
  combined "no decay" with "no warmup". After fixing the scheduler, the rerun
  with 1% warmup (`constant-lr-warmup-v1`) scored 3.097. So of the +0.255,
  about **0.08 came from missing warmup and about 0.17 from not decaying**.
- With warmup, the constant run tracks linear almost exactly until about
  100M tokens. After that linear pulls ahead as its LR shrinks. Decay is
  where most of the late-training gain comes from.

### Learning rate

| lr | bs 64 | bs 128 |
|---|---|---|
| 1e-4 | 3.483 | |
| 3e-4 | 3.147 | |
| 1e-3 | 2.977 | |
| 3e-3 | **2.926** | 2.952 |
| 4e-3 | | **2.935** |
| 5e-3 | | 2.936 |
| 6e-3 | | 2.939 |
| 1e-2 | 2.950 | 2.956 |
| 3e-2 | 3.024 | 3.023 / 3.041 |
| 1e-1 | | 3.089 |
| 3e-1 | | 3.386 |

The bs 64 values use 1% warmup. The bs 128 values use about 93 warmup steps,
except lr 3e-3 (1% warmup). The bs 128 points come from different sweeps, so
warmup isn't identical across them.

At bs 128 the best is **lr 4e-3 (2.935)**, matching the √(batch ratio) scaling
rule for Adam (3e-3 × √2 ≈ 4.2e-3). The optimum is flat: 4e-3, 5e-3 and 6e-3
are within 0.004, about the noise level. With the right LR, bs 128 is only
+0.009 behind bs 64 while taking half the optimizer steps (vs +0.025 at the
untuned 3e-3). Half that remaining gap is within noise, so bs 128 at lr 4e-3 is
a reasonable choice when step time matters.

#### The √(batch) learning-rate scaling rule for Adam

When the batch size is multiplied by *k*, multiply the learning rate by √*k*.
From the best bs 64 learning rate (3e-3), doubling to bs 128 (k = 2) gives:

    lr(bs 128) ≈ 3e-3 × √2 ≈ 3e-3 × 1.414 ≈ 4.2e-3

**Why √k:**

- A batch gradient is the true gradient plus sampling noise. The noise variance
  falls like 1/B, so its standard deviation falls like 1/√B: doubling the batch
  makes each gradient estimate about 1.41× less noisy.
- Adam divides each update by a running estimate of the gradient's size, so
  each step moves about `lr` per parameter regardless of the raw gradient size.
- With a cleaner gradient you can take a √2 larger step and keep the same
  random jitter per step. Modelling Adam as a noisy continuous process gives
  exactly the √k factor (Malladi et al., 2022).

**Compare plain SGD:** SGD's step scales with the raw gradient, and the usual
rule there is linear: k× batch → k× learning rate (Goyal et al., 2017). For us
that would predict 6e-3.

| rule | predicted lr | measured loss at nearest lr |
|---|---|---|
| √k (Adam) | 4.2e-3 | 2.935 (at 4e-3) |
| linear (SGD) | 6e-3 | 2.939 |

The best run is at 4e-3, consistent with the √ rule. But 4e-3 and 6e-3 differ
by only 0.004, which is within run-to-run noise, so this sweep supports the
rule rather than proving it.

**Where it stops working:** the rule assumes the batch is below the critical
batch size, where more samples per step still meaningfully reduce noise. Past
that point bigger batches just mean fewer steps and no LR rule recovers the
loss, as seen at bs 512 and 1024. The bs 256 run at lr 6e-3 (3e-3 × √4) in
the next-experiments list tests whether the rule holds one doubling further.

### Batch size (fixed 614M tokens, so larger batch = fewer steps)

| batch | lr 3e-3, 1% warmup | lr 3e-2, ~93 warmup steps |
|---|---|---|
| 128 | **2.952** | 3.023 |
| 256 | 3.017 | 3.074 |
| 512 | 3.273 | **3.244** |
| 1024 | 4.439 | |

- bs 128 costs only +0.025 with half the optimizer steps; bs 256 and above get
  steadily worse (see the batch-size discussion above: fewer steps, plus warmup
  collapsing to a few steps when it's a percentage).
- Raising LR 10× to 3e-2 overshot at bs 128 and 256 and only helped slightly at
  512. The best LR per batch size is probably between the two columns.
- **bs 256 at the √-scaled lr 6e-3 (~93 warmup steps): 2.962**, vs 3.017 at
  3e-3 and 3.074 at 3e-2. The √ rule recovered most of the gap: bs 256 is now
  +0.036 behind bs 64 instead of +0.091. The best LR rises with batch size
  (bs 64: 3e-3, bs 128: 4e-3, bs 256: ≥6e-3), and the remaining gap grows
  with batch size, so bs 256 is likely near or past the useful batch size
  for 614M tokens.

### Weight decay (`weight-decay-learning-rate-v1`, bs 64, linear)

| wd | lr 3e-3 | final weight RMS | final activation RMS |
|---|---|---|---|
| 0.1 | 2.927 (mean of 3) | 0.089 | 2.58 |
| **0.2** | **2.918** | 0.066 | 1.89 |
| 0.3 | 2.920 | 0.058 | 1.66 |
| 0.4 | 2.924 | 0.054 | 1.54 |

The same tag also reran the wd 0.1 LR points (1e-3 to 3e-2). Those were
exact repeats of `lr-tuning-v1`, which gives a noise estimate:

| lr | lr-tuning-v1 | rerun | difference |
|---|---|---|---|
| 1e-3 | 2.9765 | 2.9767 | 0.0002 |
| 3e-3 | 2.9261 | 2.9276 | 0.0015 |
| 1e-2 | 2.9501 | 2.9509 | 0.0008 |
| 3e-2 | 3.0245 | 3.0007 | **0.024** |

What we learned:

1. **More weight decay helps, a little: wd 0.2–0.3 beats 0.1 by about 0.008.**
   That's 5× the spread of the three wd 0.1 repeats at this LR (0.0015), so it
   is very likely real, though it's still one run per wd value. The curve is
   flat between 0.2 and 0.3 and starts to turn up at 0.4.
2. **Weight decay sets the size of the weights, as AdamW theory predicts.**
   Each Adam step adds about `lr` of random-walk growth to each weight, and
   decoupled decay removes `lr·wd·W`. They balance at ‖W‖ ∝ √(lr / wd). The
   measured weight RMS follows this closely: doubling wd from 0.1 to
   0.2 shrank it by 0.74× (predicted 0.71×), and raising lr 3.3× from 3e-3 to
   1e-2 grew it by 1.95× (predicted 1.83×). Runs at lr 1e-4 and 3e-4 never get
   there; they stay at the init norm (~0.042) because lr·wd·steps is too small.
3. **Smaller weights → smaller activations, larger gradients.** The same scale
   invariance as in the LR section: with pre-norm and QK-norm, the gradient
   scales like 1/‖W‖, so gradient RMS rose from 2.2e-5 (wd 0.1) to 4.9e-5
   (wd 0.4) while activations fell from 2.6 to 1.5.
4. **Weight decay and LR interact, but are not interchangeable.** Because
   the effective (angular) step is lr/‖W‖ ∝ √(lr·wd), raising wd speeds up
   learning in the same direction as raising lr. Does only the product
   matter? At similar lr × wd (~1e-3), wd 0.3 at lr 3e-3 gives
   2.920 but lr 1e-2 at wd 0.1 gives 2.951. Getting the faster effective step
   from wd is better than from lr: a larger raw lr also makes each step
   noisier, while wd only shrinks the weights.
5. **High-LR runs are noisy.** Repeats agree to within 0.002 up to lr 1e-2 but
   differ by 0.024 at lr 3e-2 (and 0.018 at bs 128, lr 3e-2). Don't rank
   configs by single runs at lr ≥ 3e-2.

Weight decay was only varied at lr 3e-3 here. The full LR × wd grid from
part (b) below shows that the best wd does shift with LR.

## Assignment sweeps: parts (a), (b), (c) (as of 2026-12-16)

41 runs, tags `a-sweeps-v1`, `b-*-v1` and `c-*-v1`
(`experiments/a1_basics/p1_hyperparameters.py`), combined with the earlier
runs. Figure: `experiments/summary/plots/interactions.png`. All runs are
single seeds. Repeats differ by ≤0.002 at lr ≤ 1e-2 but by up to 0.024 at
lr 3e-2, so differences under ~0.005 are not conclusive.

### (a) One hyperparameter at a time (×3 log steps around the default)

| hyperparameter | values (loss) | ×3 below / above default | full range |
|---|---|---|---|
| learning rate | 3e-4 3.147, 1e-3 2.977, **3e-3 2.927**, 1e-2 2.950, 3e-2 3.013 | +0.050 / +0.024 | 0.22 |
| batch size (fixed tokens, lr 3e-3) | **64 2.927**, 128 2.952, 256 3.017, 512 3.273, 1024 4.439 | — / +0.025 (×2) | 1.5 |
| weight decay | 0.01 2.947, 0.033 2.940, 0.1 2.927, **0.2 2.918**, 0.3 2.920, 0.4 2.924, 1.0 2.962 | +0.013 / −0.007 | 0.044 |
| warmup (% of steps) | 0.1% 2.997, 0.33% 2.941, 1% 2.927, 3% 2.927, **9% 2.922** | +0.014 / 0.000 | 0.075 |

- **Valid ranges** (within ~0.05 of the best): LR 1e-3 to 1e-2; batch ≤ 128
  at a fixed LR (≤ 256 once LR is re-tuned); weight decay 0.01 to 1.0 (all
  within 0.045); warmup ≥ 0.33% (~30 steps).
- **Shapes:** LR, batch size and weight decay are U-shaped on a log axis.
  Warmup is a floor, not a U: too short hurts a lot (0.1% = 9 steps costs
  +0.07), but from 1% to 9% it's flat or slightly better.
- **What matters most:** batch size (at a fixed token budget, because it
  sets the number of steps) and learning rate, then warmup (only when too
  short), then weight decay.
- **How I'd grid-search:** LR on a ×3 log grid first, because it is the most
  sensitive and its optimum moves whenever anything else changes. Set warmup
  generously (≥ 3%) instead of tuning it. Pick batch size for throughput
  (≤ 128 here), then re-tune LR with the √ rule. Tune weight decay last,
  together with LR, using the lr × wd × steps rule from (b).

### (b) Hyperparameters that co-vary

**LR × batch size** (panel A, wd 0.1, ~93 warmup steps):

| bs | 3e-3 | 4e-3 | 5e-3 | 6e-3 | 1e-2 | 3e-2 | best LR | √ rule | gap to bs 64 |
|---|---|---|---|---|---|---|---|---|---|
| 64 | **2.927** | | | | 2.950 | 3.013 | 3e-3 | 3e-3 | — |
| 128 | 2.952 | **2.935** | 2.936 | 2.939 | 2.956 | 3.032 | 4e-3 | 4.2e-3 | +0.008 |
| 256 | 3.017* | | | **2.962** | 2.990 | 3.074 | 6e-3 | 6e-3 | +0.035 |
| 512 | 3.273* | | | **3.021** | 3.041 | 3.244 | 6e-3 | 8.5e-3 | +0.094 |

\* 1% warmup, so only 23 and 12 warmup steps.

**Added later (quiz check, `quiz-check-v1`, 1% warmup): bs 128 at lr 1e-3
scored 3.024.** That is 0.089 worse than the bs 128 best (lr 4e-3, 2.935),
while at bs 64 a similar miss (lr 1e-3, 3× too low) cost 0.050. With half the
steps, a too-low LR is even more expensive. This was option B of the handout's
easy example question (p. 6); see `quiz-assignments.md`.

The best LR follows √(batch) through bs 256. At bs 512 the best tested LR is
6e-3, but 8e-3 wasn't tried, so the rule may still hold there. The gap that
re-tuning LR can't close grows quickly with batch size (+0.008, +0.035,
+0.094). At 614M tokens, the useful batch size for d8 is about 128.

**LR × weight decay** (panel B, bs 64):

| wd | lr 1e-3 | lr 3e-3 | lr 1e-2 |
|---|---|---|---|
| 0.033 | 2.990 | 2.940 | 2.966 |
| 0.1 | 2.977 | 2.927 | **2.950** |
| 0.2 | | **2.918** | |
| 0.3 | **2.949** | 2.920 | 2.993 |

The best weight decay falls as LR rises: 0.3 (or higher; untested) at 1e-3,
0.2 at 3e-3, 0.1 at 1e-2. Weight decay can largely rescue a bad LR:
lr 1e-3 goes from 2.977 to 2.949 with wd 0.3, as good as lr 1e-2 at wd 0.1.

**Batch size × weight decay** (bs 256, lr 6e-3): wd 0.1 2.962, 0.2 2.954,
**0.4 2.943**. Larger batches want more weight decay, and 0.4 may not be the
end.

**The rule that ties LR, weight decay and batch size together** (panel F):
`1 / (lr × wd)` is the number of steps over which AdamW "forgets" old
updates (the weights behave like an exponential moving average of recent
updates with that timescale; Wang & Aitchison, 2024). Multiply by the number
of steps to get how many timescales fit in training. The best weight decay
puts that product at about 3–10:

| config | best wd | lr × wd × steps |
|---|---|---|
| bs 64, lr 1e-3 | 0.3 (edge of grid) | 2.8 |
| bs 64, lr 3e-3 | 0.2 | 5.6 |
| bs 64, lr 1e-2 | 0.1 | 9.4 |
| bs 256, lr 6e-3 | 0.4 (edge of grid) | 5.6 |

So when LR goes up, weight decay should go down; and when batch size goes up
(fewer steps), weight decay should go up. A practical default is
`wd ≈ 5 / (lr × steps)`.

**LR × warmup** (panel C, bs 64, wd 0.1):

| warmup | lr 3e-3 | lr 1e-2 | lr 3e-2 |
|---|---|---|---|
| 1% | 2.927 | 2.950 | 3.013 |
| 3% | 2.927 | 2.922 | 2.992 |
| 9% | 2.922 | **2.915** | 2.967 |

Longer warmup helps more the higher the LR (−0.005 at 3e-3, −0.035 at 1e-2,
−0.046 at 3e-2). With 9% warmup, the best LR moves from 3e-3 to 1e-2, and
that combination is the best run so far. Warmup and LR must be tuned
together: the default 1% warmup was what held the LR optimum at 3e-3.

**Batch size × warmup** (bs 256, lr 6e-3): 23 steps (1%) **3.086**, 93 steps
(4%) 2.962, 280 steps (12%) **2.950**. The same 1% that gives 94 steps at
bs 64 gives only 23 steps at bs 256, and that costs 0.12. Warmup should be
set in steps (at least ~100, more at high LR), not as a percentage.

**Hyperparameters to tune together:**

1. **LR and batch size:** scale LR by √(batch ratio); works up to bs 256.
2. **LR, weight decay and steps:** keep lr × wd × steps ≈ 5.
3. **LR and warmup:** higher LR needs longer warmup; with long warmup the
   best LR is about 3× higher.
4. **Batch size and warmup:** fix warmup in steps, not percent.
5. **Batch size and weight decay:** fewer steps → raise wd (rule 2).

### (c) Schedulers × the other hyperparameters

**Schedule × LR** (panel D, bs 64, wd 0.1, 1% warmup):

| schedule | lr 1e-3 | lr 3e-3 | lr 1e-2 | best LR |
|---|---|---|---|---|
| linear | 2.977 | **2.927** | 2.950 | 3e-3 |
| cosine | 2.983 | 2.934 | 2.948 | 3e-3, flat to 1e-2 |
| wsd0.2 | **2.950** | 2.936 | 2.997 | 3e-3, leaning lower |
| constant | 3.054 | 3.097 | 3.264 | ≤ 1e-3 |

The more time a schedule spends at peak LR, the lower its best peak LR.
The average LR over training is 0.5× peak for linear and cosine, 0.9× for
wsd0.2 and 1.0× for constant. At lr 1e-3, wsd0.2 is the best schedule
(more time at a too-low LR helps); at 1e-2 it is far behind linear and
cosine. Cosine is a bit more tolerant of high LR than linear.

**Schedule × weight decay** (panel E, bs 64, lr 3e-3):

| schedule | wd 0.033 | wd 0.1 | wd 0.2 | wd 0.3 |
|---|---|---|---|---|
| linear | 2.940 | 2.927 | **2.918** | 2.920 |
| wsd0.2 | **2.932** | 2.936 | | 2.967 |
| constant | **3.037** | 3.097 | | 3.226 |

The trends are opposite: linear wants more weight decay, wsd and constant
want less. Weight decay partly acts as an LR schedule. With low weight
decay the weights keep growing during training (final weight RMS 0.195 at
wd 0.033 vs 0.095 at wd 0.3 for constant), and since the effective step is
lr / ‖W‖, growing weights shrink the effective LR over time: an implicit
decay. A constant schedule has no other decay, so it benefits most. Linear
decay already anneals, so it can use stronger weight decay. When changing
the schedule, re-tune weight decay.

**Schedule × batch size** (bs 256, lr 6e-3): wsd0.2 2.956, linear 2.962,
cosine 2.974. Roughly the same order as at bs 64; wsd is slightly ahead at
large batch, cosine behind.

**Schedule × warmup** (lr 3e-3): cosine 1% 2.934 → 3% 2.932; wsd0.2 1% 2.936
→ 20% 2.931; linear 1% 2.927 → 9% 2.922. At lr 3e-3, warmup changes every
schedule by ≤ 0.005.

**Other hyperparameters:**

| knob | runs (loss) | effect |
|---|---|---|
| WSD decay fraction | 0.1 2.954, 0.2 2.936, **0.4 2.921** (linear: 2.927) | large: 0.033 from 0.1 to 0.4 |
| WSD decay shape | linear 2.936, cosine 2.941 | small (0.005) |
| Adam β2 at lr 1e-2 | 0.9 2.953, 0.95 2.950, **0.99 2.936** | 0.014 |
| Gradient clipping at lr 3e-2 | clip 1.0 3.001 / 3.024, none 3.029 | within noise at this LR |

- **WSD decay fraction is the key extra knob.** In a run this short, a 10–20%
  cooldown is too short. With 40% it slightly beats linear decay.
- **β2 0.99 helps at high LR:** a longer second-moment average gives
  steadier per-parameter step sizes. It was only tested at lr 1e-2.
- **Gradient clipping barely matters** even at lr 3e-2.

#### Why linear decay works well

Linear is not the winner everywhere. It wins at the default lr 3e-3, ties
cosine at 1e-2, and loses to wsd at 1e-3. Among schedules that decay to zero,
the gaps at each schedule's best LR are under 0.01. Constant is the only clear
loser, by 0.12–0.3. So the main finding is that **decaying to zero matters a
lot, and the shape of the decay matters a little.**

**Decaying removes the noise floor.** A useful picture:

    loss(t) ≈ progress made so far  +  noise term ∝ current LR

- **Progress** grows with the area under the LR curve: a high LR moves the
  weights far.
- **The noise term** comes from minibatch gradient noise. With a high LR the
  weights bounce around the valley floor instead of settling, and the bounce
  scales with the LR.

A constant LR never removes the noise term. In the curves, constant tracks
the other schedules for most of training, then stays flat while they drop
sharply at the end. Most of the final loss is earned during the decay phase.
The WSD sweep shows this directly: longer decay keeps helping, from 0.1
(2.954) to 0.2 (2.936) to 0.4 (2.921).

**Why linear in particular:** linear spends the most time annealing, since
every step has a slightly lower LR than the one before. That is the right
trade when the run is short compared with how long annealing takes.

- **Theory:** for SGD on convex problems, linear decay to zero minimizes the
  bound on the loss at the final step (Defazio et al., 2023, "When, Why and
  How Much? Adaptive Learning Rate Scheduling by Refinement"). Cosine and step
  schedules do worse in that bound.
- **Practice:** Bergsma et al. (2025, "Straight to Zero: Why Linearly Decaying
  the Learning Rate to Zero Works Best for LLMs") find that linear decay to
  zero beats cosine for LLM pretraining, with the gain growing for longer
  runs.
- **An averaging view (from Bergsma et al.):** with AdamW, the weights are
  roughly an exponential moving average of recent updates, over a window of
  about 1/(lr·wd) steps. As the LR decays the window grows, so the final
  weights average over a large share of late training. That works like
  checkpoint averaging, and linear decay does it smoothly over the whole run.

Cosine stays near the peak longer, then drops quickly at the end. That gives
it a shorter effective annealing phase, which is why it is slightly behind
linear at 3e-3.

**Why the ranking flips with LR:** the schedule and the peak LR trade off
through the area under the LR curve.

- **lr 1e-3 (too low):** more area is needed, and wsd sits at the peak for 80%
  of the run, so it wins.
- **lr 1e-2 (too high):** wsd's long stay at the peak is too aggressive
  (2.997). Linear and cosine start decaying right away, so they cope.
- **lr 3e-3 (about right):** what matters is how long you anneal, so linear
  (or wsd0.4) wins.

Weight decay adds a second effect (see schedule × weight decay above). Low wd
acts as a hidden decay, which helps constant and wsd. Linear already decays
explicitly, so it prefers higher wd (best at 0.2: 2.918).

**Caveats:**

- **Single runs:** noise at these LRs is about 0.002. Linear beating cosine by
  0.007 is probably real. Wsd0.4 beating linear by 0.006 is borderline.
- **Uneven grids:** wsd0.4 and the cosine run with 3% warmup were each tried at
  only one LR, so their best results are not known.

### Next experiments

1. **Combine the wins:** lr 1e-2, 9% warmup, β2 0.99, wd from the rule
   (5 / (1e-2 × 9375) ≈ 0.05), with linear and wsd0.4.
2. **Push warmup further at high LR:** lr 1e-2 and 3e-2 with 20% warmup.
3. **Constant and wsd with lower weight decay:** wd 0.01 and 0, to find
   where the implicit-decay effect peaks.
4. **β2 0.99 at lr 3e-3**, to see whether it helps without high LR.
5. **bs 512 at lr 8e-3**, and bs 256 with wd 0.4 plus 280 warmup steps.
6. **Seed repeats** of the top 5 configs before trusting differences under
   0.005.
7. **Longer WSD decays:** wsd0.6 and wsd0.8 at lr 3e-3. If the trend toward
   linear continues, the best decay fraction is near 100%, which is linear.
8. **Linear vs cosine at the best setting** (lr 1e-2, 9% warmup).
9. **Loss vs current LR during the decay phase:** if the loss falls roughly in
   proportion to the LR, that confirms the noise-floor picture.

## Scaling-law reliability: p2 (as of 2026-12-17)

Source: `experiments/a1_basics/p2_scaling_law_reliability.py`, 54 finished runs.

- **Final numbers:** `experiments/summary/results/p2_scaling_law.csv`, written by `experiments.summary.p2_results`.
- **Figures:**
  - `plots/scaling_law.png`: the original four recipes, d4–d9.
  - `plots/scaling_law_steps.png`: how the fit works.
  - `plots/scaling_law_p2.png`: the extension runs below.

All runs use width = 64·depth and 614M training tokens unless stated. Each fit is L = a·C^(−α) + ε, with C = (depth/8)³.

### (a) Pre-registered extrapolation to d10, d11

Fit on d4–d9, then train d10 and d11 and compare.

| Recipe | d10 measured | d10 predicted | d11 measured | d11 predicted | Error d10, d11 |
|---|---|---|---|---|---|
| baseline (lr 3e-3) | 2.849 | 2.844 | 2.810 | 2.813 | +0.005, −0.003 |
| dropout 0.2 | 2.954 | 2.947 | 2.916 | 2.899 | +0.007, +0.017 |
| lr 3e-2 | 2.962 | 2.985 | 2.928 | 2.969 | −0.022, −0.041 |

- **Baseline:** the d10 prediction (2.844) was written down before the run, and it held to within 0.005. This fits well inside the near-optimal ε band (2.25–2.45), so short extrapolations are safe even though ε itself is poorly pinned down.
- **Dropout:** its fit was already unreliable (ε ≈ 0.07, an implausible floor). It is now starting to under-predict the loss at d11.
- **lr 3e-2:** the fit read the d8–d9 flattening as an approaching floor (ε = 2.86). The bigger models then did better than predicted. A recipe that is mistuned at some sizes gives a fit that reflects the mistuning, not the scaling.

### Dropout penalty vs depth

| Depth | d4 | d5 | d6 | d7 | d8 | d9 | d10 | d11 |
|---|---|---|---|---|---|---|---|---|
| Dropout − baseline | +0.156 | +0.170 | +0.158 | +0.144 | +0.136 | +0.118 | +0.105 | +0.106 |

- The penalty shrinks from d5 to d10, then stalls at d11. One flat point is not yet a plateau.
- Dropout never helps here. Every run sees each token once, so there is no overfitting to fix: baseline val − train stays at about +0.03 at every depth.

### (b) Changes expected to bend the slope but keep a power law

- **Width-scaled LR (lr = 3e-3·8/depth):** α moves from 0.240 to 0.233, and loss changes by at most 0.006 at any depth. The fixed lr 3e-3 is already near-optimal across d4–d9, so this intervention barely changes the law.
- **Data scaling at d8 (38M → 614M fresh tokens):**
  - The fit gives L ≈ 0.09·(D/614M)^(−1.03) + 2.85.
  - The 38M run (586 steps, loss 4.40) dominates the fit, and the residuals reach 0.057. Treat β and ε as rough.
  - Halving the tokens from 614M to 307M costs 0.13 loss.

### (c) Interventions that break the law (d4–d8)

| Intervention | d4 | d5 | d6 | d7 | d8 | How it breaks |
|---|---|---|---|---|---|---|
| baseline | 3.291 | 3.154 | 3.057 | 2.985 | 2.926 | — |
| 38M tokens × 16 epochs | 3.394 | 3.346 | 3.364 | 3.429 | 3.519 | Best at d5, then larger is worse |
| no QK-norm, lr 1e-2 | 3.300 | 3.259 | 3.815 | 3.987 | 4.165 | Fine to d5, then instability jumps the loss |
| bs 1024, lr 1.2e-2 | 3.449 | 3.349 | 3.286 | 3.225 | 3.223 | Flattens at d7–d8 |

- **Repeated data:** val − train grows from +0.22 (d4) to +1.05 (d8), so bigger models memorise the 38M tokens faster. Data, not parameters, becomes the limit.
- **No QK-norm at high LR:** the small models hide the problem. The gap to baseline is +0.01 at d4 and +0.10 at d5, then +1.24 at d8.
- **bs 1024:** only 585 optimizer steps. The gap to baseline grows from +0.16 (d4) to +0.30 (d8): the step budget, not model size, sets the loss.

**Takeaway:** a small-model fit extrapolates well only if the recipe stays well-tuned and data-unconstrained at every size. Each of the breaking interventions looks harmless at d4–d5.

### Follow-ups: dropout on repeated data (c5), QK-norm at the baseline lr (c6) (2026-12-18)

Figure: `plots/scaling_law_p2.png`, panels F–I. Predictions are scored in `predictions.md` (#11–#13).

| Depth | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|
| baseline (fresh data, QK-norm, lr 3e-3) | 3.291 | 3.154 | 3.057 | 2.985 | 2.926 |
| c1: 38M × 16 epochs | 3.394 | 3.346 | 3.364 | 3.429 | 3.519 |
| c5: 38M × 16 epochs + dropout 0.2 | 3.468 | 3.355 | 3.261 | 3.192 | 3.151 |
| c5 − c1 | +0.074 | +0.010 | −0.103 | −0.237 | −0.367 |
| c6: no QK-norm, lr 3e-3 | 3.302 | 3.175 | 3.084 | 3.002 | 2.950 |
| c6 − baseline | +0.011 | +0.021 | +0.027 | +0.018 | +0.024 |
| c2: no QK-norm, lr 1e-2 | 3.300 | 3.259 | 3.815 | 3.987 | 4.165 |

- **Dropout fixes the broken law on repeated data.** With dropout, loss falls with depth again, while c1's best depth was d5. Dropout costs loss when there is little overfitting (d4) and pays off once c1's val − train gap is above about 0.4 (d6+). This is the setting where dropout belongs. On single-epoch data (panel E), it only ever cost loss.
- **QK-norm alone is a small effect at lr 3e-3:** 0.01–0.03 at every depth, with no instability. c2's collapse needs both no QK-norm and a high lr. QK-norm stops the attention logits from growing, and they grow faster with a higher lr and a wider model. c7 (QK-norm at lr 1e-2, d4–d7) completes the 2×2.

## Run-to-run variation (P3), amplification (P4), epochs × dropout (2026-12-19)

- **Figures:**
  - `plots/variation_amplification.png` (P3, P4)
  - `plots/scaling_law_p2.png`, panels J–K (epochs × dropout)
- **Numbers:**
  - `results/p3_p4.csv`
  - `results/p2_scaling_law.csv`
- **Runs:** all on d8, default recipe; P3/P4 runs are deterministic.

### Determinism

Two identical deterministic runs (`deterministic-reference-1`, `-2`) match **exactly**: zero difference in train and val loss at every step. Any difference below comes from the one thing that was changed.

### Weight initialization (P3)

| Init seed | 42 | 1 | 2 | 3 | SD |
|---|---|---|---|---|---|
| Final val loss | 2.9272 | 2.9240 | 2.9309 | 2.9281 | **0.0028** |

- Early in training, seeds differ by up to 0.03. By the end they settle within ±0.004.
- **Two single runs that differ by less than ~0.005 cannot be told apart.** This applies to several earlier comparisons:
  - b1 width-scaled LR (≤0.006)
  - c6 at d4 (+0.011)
  - the top of the P1 ranking: the best five runs span only 0.007
- Data order and the P3 quiz: see "Seed spread" below. Hardware variation is still unmeasured (needs a different GPU type).

### Amplification of tiny perturbations (P4)

Every run is identical to reference-1 except for one perturbation.

| Perturbation | Final val − reference |
|---|---|
| 1 token changed (of 614M), at load | −0.00044 |
| weight noise 1e-6 × RMS at step 1000 | −0.00035 |
| weight noise 1e-4 × RMS at step 1000 | −0.00031 |
| weight noise 1e-2 × RMS at step 1000 | −0.00023 |
| weight noise 1e-4 × RMS at step 4000 | −0.00001 |
| weight noise 1e-4 × RMS at step 8000 | −0.00001 |
| weight noise 1e-4 × RMS at step 100 *(added 2026-12-19)* | −0.00033 |
| weight noise 1e-4 × RMS at step 6000 *(added)* | −0.00002 |
| weight noise 1e-2 × RMS at step 8000 *(added)* | +0.00003 |

- **The size of the kick does not matter.**
  - Even a 1e-6 relative kick changes the next step's loss by ~1e-4, the same as a 1e-2 kick. Most likely, any change flips bf16 roundings throughout the network at once.
  - The gap then grows to a ~1e-3 plateau in train loss by about 1,000 steps later.
  - Any perturbation, however small, ends up as a full "different run" at that point.
- **Timing matters.**
  - A kick at step 4000 or 8000 plateaus 10–20× lower.
  - Its final gap is ~25× smaller than a kick at step 1000.
  - Later kicks meet a smaller LR (linear decay) and have fewer steps left to grow.
- **The amplified gap is still ~10× below the init-seed SD.** A single changed token sets the run on a different path. That path ends within ~0.0004 of the original, while a different init lands up to 0.007 away. Chaos makes runs differ, but how far they end up apart depends on where they started.

### Epochs × dropout (d8, 614M training tokens in every run)

| Epochs (unique tokens) | dropout 0 | dropout 0.2 | dropout 0.4 |
|---|---|---|---|
| 1 (614M) | **2.926** | 3.062 | — |
| 4 (154M) | **2.965** | 3.072 | — |
| 16 (38M) | 3.519 | **3.151** | 3.272 |
| 64 (9.6M) | 9.870 | 3.796 | **3.491** |

- **The best dropout rate rises with repetition:**
  - 0 at 1 and 4 epochs
  - 0.2 at 16 epochs
  - at least 0.4 at 64 epochs (0.4 was the highest tested, so the optimum may be higher)
- 4 epochs costs only +0.04 vs fresh data, and dropout still hurts there. Moderate repetition is nearly free.
- 64 epochs without dropout memorizes the data: train loss 0.26, val loss 9.87.

### Quiz P1 medium (lr 9e-3, wd 1.0)

| Run | Schedule | Warmup | Final val loss |
|---|---|---|---|
| C | linear | 10% | **3.058** |
| B | wsd0.2 | 20% | 3.209 |
| A | wsd0.2 | 0% | 3.358 |

- Ranking: C < B < A, as predicted.
- With no warmup, A spikes repeatedly early in training.
- Even C is +0.13 behind the default recipe, because wd 1.0 at lr 9e-3 is far too strong (lr × wd × steps ≈ 84).

## Seed spread (P3 quiz), loss-curve quiz (P5), QK-norm × lr (c7), activation statistics (P6) (2026-12-19, second batch)

- **Figures:**
  - `plots/seed_spread.png` (P3)
  - `plots/variation_amplification.png`, now with data-order runs and P4 kicks at steps 100, 6000, and 8000 (1e-2)
  - `plots/loss_curve_quiz.png` (P5)
  - `plots/scaling_law_p2.png`, panels H–I (c7)
  - `plots/p6_stats.png` (P6)
- **Numbers:** `results/p3_seed_spread.csv`, `results/p3_p4.csv`, `results/p2_scaling_law.csv`
- 44 runs on GPUs 1–3, about 9.5 h.

### Seed spread (P3)

| Group | What varies | n | SD of final val loss | ÷ standard |
|---|---|---|---|---|
| init only (deterministic) | model seed | 4 | 0.0028 | 1.01 |
| data only (deterministic) | data order | 4 | 0.0014 | 0.50 |
| standard recipe | both seeds, normal kernels | 10 | 0.0028 | 1.00 |
| lr 0.009 | both seeds, normal kernels | 10 | **0.0059** | **2.10** |
| batch size 16 | both seeds, normal kernels | 10 | 0.0034 | 1.21 |

- **Init dominates.** Data order alone spreads the final loss about half as much as the init seed. Every run sees the same tokens once, so the order mostly averages out.
- **Sources add as variances, so the biggest one dominates.** Varying everything gives the same SD as init alone: √(0.0028² + 0.0014²) = 0.0031 is only 11% more, below what 10 seeds can resolve (±25%).
- **Quiz answer: lr 0.009 roughly doubles the spread; bs 16 does not.**
  - A high LR amplifies differences, the same mechanism as in P4 where kicks grew more under a high LR. The lr 0.009 spread stays about 2× the standard one through the whole second half of training.
  - bs 16 takes 4× more steps, but each one is a smaller, noisier move whose noise averages out. More steps does not mean more divergence.
  - 2.10× sits right on the threshold, so "lr ≫ batch size" is solid but "more than double" is not decisive at n = 10.
- **Updated noise floor:** SD ≈ 0.003 for the default recipe, ≈ 0.006 at lr 0.009. A single-run gap needs to be above ~2√2·SD ≈ 0.008 (default) to be trusted.

### P4 additions

- A 1e-4 kick at step 100 ends like one at step 1000 (−0.00033 vs −0.00031). Its train-loss gap plateaus higher (~2e-3), because the LR is at its peak right after warmup.
- Kicks at steps 4000, 6000, and 8000 all end at |gap| ≤ 3e-5.
- **At step 8000, a 1e-2 kick is no worse than a 1e-4 kick** (+0.00003 vs −0.00001). It spikes higher right after the kick, then settles to the same plateau. Size does not matter late either; only timing does.

### Loss-curve quiz (P5)

| Option | Final val | Gap vs standard |
|---|---|---|
| A standard d8 | 2.9261 | — |
| B batch size 256 | 3.0169 | +0.091 |
| C lr 3e-4 (10× too low) | 3.1473 | +0.221 |
| D lr 9e-3 (3× too high) | 2.9485 | +0.022 |

- D starts above A, then closes the gap during the LR decay. 3× too high costs 10× less than 10× too low.
- B looks *best* per step early on (each step sees 4× more tokens), but it gets only 2,343 steps, so it ends behind. Reading curves by step instead of by token is misleading across batch sizes.

### QK-norm × learning rate, completed (c7)

| Depth | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|
| QK-norm, lr 3e-3 (baseline) | 3.291 | 3.154 | 3.057 | 2.985 | 2.926 |
| no QK-norm, lr 3e-3 (c6) | 3.302 | 3.175 | 3.084 | 3.002 | 2.950 |
| QK-norm, lr 1e-2 (c7) | 3.288 | 3.152 | 3.066 | 2.998 | 2.950 |
| no QK-norm, lr 1e-2 (c2) | 3.300 | 3.259 | 3.815 | 3.987 | 4.165 |

- With QK-norm, lr 1e-2 is safe at every depth. It matches the baseline at d4–d5 and falls slightly behind from d6 (+0.024 at d8).
- Each change alone costs at most ~0.03. Together they cost up to **+1.2**. The blow-up in c2 is an interaction: QK-norm is what makes a high LR safe in deeper models.

### Activation, gradient, and parameter statistics (P6)

Default run (start → middle → end of training):

- **Block-output activations grow with depth**, about 4–5× from layer 1 to layer 8 at every point. They grow ~15× from init to mid-training, then shrink ~40% during the LR decay (weight decay pulls the weights back).
- **mlp.down_proj gradients** are 6.5× larger in layer 1 than in layer 8 at init. After training starts they are flat across layers (~1–3e-5), except layer 3, which stays ~1.7× higher.
- **mlp.down_proj weights** start equal at every layer (0.023), grow ~4× by mid-training, then shrink ~12% by the end. Deeper layers end slightly larger.

Moving the global statistics (P6c):

| Run | Final val | Act. RMS (end) | Grad RMS (end) | Param RMS (end) |
|---|---|---|---|---|
| default (wd 0.1, warmup 1%, clip 1.0) | 2.926 | 2.58 | 2.3e-5 | 0.089 |
| weight decay 0 | 2.950 | **7.29** | **1.3e-5** | **0.163** |
| warmup 30% | 2.919 | 2.68 | 2.1e-5 | 0.093 |
| grad clip 0.1 | 2.926 | 2.60 | 2.2e-5 | 0.089 |

- **Weight decay controls the scale.** Without it, the parameters end 1.8× larger, activations 2.8× larger, gradients ~half, and the loss is +0.024 worse.
- **Warmup only delays growth.** Parameters and activations rise more slowly, then end at about the default values. The final loss is 0.007 better, which is only ~2.5 SD and should not be trusted from one run.
- **Clipping at 0.1 changes nothing.** Adam divides each update by a running gradient magnitude, so scaling the whole gradient down mostly cancels out. Clipping only matters for single outlier steps.


## Loss-curve micro-structure and shape (P5 b, c) (2026-12-20)

- **Figure:** `plots/loss_smoothness.png`. **Numbers:** `results/p5_smoothness.csv` (134 finished d8 runs).
- **Script:** `experiments/summary/plot_loss_smoothness.py`. No new runs.
- Two kinds of step-to-step noise, separated by comparing runs that saw **the same batches**:
  - *sampling noise*: SD of the train loss around its 51-step moving average (steps 40–60%).
  - *optimizer noise*: SD of the de-trended difference to a reference run on the same batches (bs 64, data order 42, lr 3e-3). Batch difficulty cancels in the difference.

### (b) What makes the curve smooth or noisy

- **The wiggles are the batches, not the optimizer.** Two runs on the same data order have 99.3–99.6% correlated wiggles, even at 10× different learning rates. A different data order: r ≈ 0.
- **Batch size sets the visible noise, ∝ 1/√B:**

  | Batch size | 16 | 64 | 128 | 256 | 512 |
  |---|---|---|---|---|---|
  | Sampling noise (median) | 0.078 | 0.039 | 0.027 | 0.020 | 0.014 |

  This is pure averaging: 4× more sequences per step halves the noise. At bs 64, every LR, schedule, warmup and weight-decay setting gives 0.039–0.040. (At bs 1024 the healthy run, lr 1.2e-2, gives 0.012, near the line's 0.010. The lr 3e-3 run, 586 steps and still falling steeply, reads 0.024 because the moving average can't follow its curve.)
- **The optimizer's own noise is about 10× smaller and depends on the LR** (bs 64, mid-training):
  - Floor (same recipe, independent run): **0.0031**. Since that includes both runs' noise, one run contributes ~0.002.
  - lr 1e-3: 0.0034 · 3e-3: 0.0031 · 1e-2: 0.0042 · 3e-2: **0.0070**.
  - Weight decay acts like a higher effective LR: at lr 3e-3, wd 0.4 → 0.0040, wd 1.0 → 0.0062.
  - Grad clip 0.1, β2 0.9/0.99, wd 0 and removing QK-norm at lr 3e-3: no change.
- **LR decay smooths the curve.** In the last 15% of training, constant LR is at 0.0057 and linear decay at 0.0025. wsd 0.2 stays noisy (~0.004) until its decay starts at 80%, then drops. The noise follows the *current* LR.
- So, to the question "is batch size the only knob?": it is the only knob for what you *see*. LR (and LR × wd) controls a second, 10× smaller layer that becomes visible only once batch difficulty is subtracted, or as spikes.

### (c) Past runs that changed the shape

Spikes were counted as steps where the loss is > 0.1 above the same-batch reference: 68 of 76 comparable runs have none.

| Run | Spikes | Shape |
|---|---|---|
| lr 9e-3, wd 1.0, **no warmup**, wsd (quiz medium A) | 480 | Repeated spikes for the whole stable phase; recovers only during the decay. |
| lr 1e-2, **no QK-norm** (c2) | 104 | Slow, noisy descent that stalls around 4.5 and ends at 4.1. |
| lr 1e-2, wd 0.3 | 9 | Occasional spikes. |
| lr 3e-2 (two repeats; warmup 3%; no clip) | 1–7 | A noisy, slow middle; catches up during the decay. |
| lr 3e-3, **constant** | 0 | No spikes, but a plateau: it never gets the end-of-training drop and ends 0.17 higher. |

- **Mental model:**
  - Healthy: a fast early drop, then a straight decline on a log-token axis, then a visible extra drop in the last ~20% as the LR decays.
  - Too-high effective LR (LR, LR × wd, no warmup, no QK-norm): spikes, each followed by a slow recovery. Clipping does not prevent them, because Adam rescales clipped gradients anyway.
  - Too-low LR: smooth but slow, still falling steeply at the end.
  - No decay: smooth, but flattens out early.
- Every spiky run has peak lr ≥ 9e-3. Warmup and QK-norm are what keep a high LR stable (see c7 and P1(b)).
