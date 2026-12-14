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

## Summary of all runs so far (as of 2026-12-14)

Figure: `experiments/summary/plots/all_experiments.png`. Regenerate with
`uv run python -m experiments.summary.plot_all_experiments`. All runs train
d8 on the same 614M tokens. "Default" = bs 64, lr 3e-3, linear decay, 1%
warmup (final val loss 2.926).

**Nothing has beaten the default recipe yet.**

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
| constant, **no warmup** | 3.181 | +0.255 |

- Any schedule that decays to zero lands within about 0.01 of linear. The wsd
  runs trail for most of training and catch up in the final 20% decay phase.
- The constant run differs in two ways. `ConstantScheduler` used to ignore
  `warmup_percent` and start at full LR on step 0, so +0.255 combines "no
  decay" with "no warmup". The scheduler now applies warmup; the rerun
  (`constant-lr-warmup-v1` in `p1_hyperparameters.py`) separates the two.

### Learning rate

| lr | bs 64 | bs 128 |
|---|---|---|
| 1e-4 | 3.483 | |
| 3e-4 | 3.147 | |
| 1e-3 | 2.977 | |
| 3e-3 | **2.926** | **2.952** |
| 1e-2 | 2.950 | 2.956 |
| 3e-2 | 3.024 | 3.023 / 3.041 |
| 1e-1 | | 3.089 |
| 3e-1 | | 3.386 |

The bs 64 values use 1% warmup. The bs 128 values use about 93 warmup steps,
except lr 3e-3 (1% warmup). At bs 128 the best is between 3e-3 and 1e-2, close
to the √(batch ratio) scaling rule for Adam (3e-3 × √2 ≈ 4.2e-3); try 4e-3–6e-3
next. The bs 128 points come from different sweeps, so warmup isn't identical
across them.

### Batch size (fixed 614M tokens, so larger batch = fewer steps)

| batch | lr 3e-3, 1% warmup | lr 3e-2, ~93 warmup steps |
|---|---|---|
| 128 | **2.952** | 3.023 |
| 256 | **3.017** | 3.074 |
| 512 | 3.273 | **3.244** |
| 1024 | 4.439 | |

- bs 128 costs only +0.025 with half the optimizer steps; bs 256 and above get
  steadily worse (see the batch-size discussion above: fewer steps, plus warmup
  collapsing to a few steps when it's a percentage).
- Raising LR 10× to 3e-2 overshot at bs 128 and 256 and only helped slightly at
  512. The best LR per batch size is probably between the two columns.

### Next experiments

1. bs 128 with lr 4e-3–6e-3.
2. Constant LR with 1% warmup (queued) to isolate the effect of decay.
3. Repeat the top few configs with a different `model_seed` to measure noise
   properly before reading anything into differences under about 0.01.
