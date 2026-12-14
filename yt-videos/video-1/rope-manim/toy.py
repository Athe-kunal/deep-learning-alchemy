"""Single source of truth for every number on screen (RoPE).

Convention: q sits at position m, k at position n.
    score(m, n) = <R(mθ) q, R(nθ) k> = qᵀ R((n − m)θ) k = Re[q k̄ e^{i(m − n)θ}]
"""
import numpy as np

# ---------------------------------------------------------------- d = 2
THETA = np.pi / 6                    # 30° per position
THETA_DEG = 30
Q = np.array([1.0, 0.5])
K = np.array([0.8, -0.2])
SAME_OFFSET = [(3, 1), (5, 3), (9, 7)]   # m − n = 2 three times
OTHER_OFFSET = (4, 1)                    # m − n = 3


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def rope2(v, pos):
    return rot(pos * THETA) @ v


def score2(m, n):
    return float(rope2(Q, m) @ rope2(K, n))


def angle(v):
    return float(np.arctan2(v[1], v[0]))


def r2(x, nd=2):
    """Rounded for display: never '-0.00'."""
    return round(float(x), nd) + 0.0


# ---------------------------------------------------------------- d = 8
D = 8
BASE = 10000
PAIRS_THETA = BASE ** (-2 * np.arange(D // 2) / D)          # 1, 0.1, 0.01, 0.001
Q8 = np.array([1.0, 0.5, -0.6, 0.9, 0.8, 0.3, 0.4, -0.7])
K8 = np.array([0.8, -0.2, 0.7, 0.6, -0.5, 0.9, 0.6, 0.2])


def block_diag_R(m, thetas=PAIRS_THETA):
    R = np.zeros((2 * len(thetas), 2 * len(thetas)))
    for i, t in enumerate(thetas):
        R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = rot(m * t)
    return R


def cos_sin(m, thetas=PAIRS_THETA):
    """Per-dimension cos / sin tables, each angle repeated for both dims of its pair."""
    a = np.repeat(m * thetas, 2)
    return np.cos(a), np.sin(a)


def rotate_half_pairs(v):
    """(x1, x2, x3, x4, …) → (−x2, x1, −x4, x3, …)."""
    out = np.empty_like(v)
    out[0::2], out[1::2] = -v[1::2], v[0::2]
    return out


def rope8(v, m):
    c, s = cos_sin(m)
    return v * c + rotate_half_pairs(v) * s


def pair_scores(m, n):
    a, b = rope8(Q8, m), rope8(K8, n)
    return (a * b).reshape(-1, 2).sum(axis=1)


def score8(m, n):
    return float(pair_scores(m, n).sum())


# ---------------------------------------------------------------- long-range decay (RoFormer §3.4.3)
def decay_bound(max_dist, d=128, base=BASE):
    """Relative upper bound (2/d) Σ_j |Σ_{i<j} e^{i r θ_i}| for r = 0 … max_dist − 1."""
    th = base ** (-2 * np.arange(d // 2) / d)
    r = np.arange(max_dist)[:, None]
    S = np.cumsum(np.exp(1j * r * th), axis=1)
    return np.abs(S).mean(axis=1)


# ---------------------------------------------------------------- L1: attention without positions
TOKENS = ["the", "cat", "sat"]
TOK_Q = {"the": np.array([0.2, 0.9]), "cat": np.array([1.0, 0.3]), "sat": np.array([0.6, -0.7])}
TOK_K = {"the": np.array([0.1, 0.8]), "cat": np.array([0.9, 0.5]), "sat": np.array([-0.4, 0.6])}
SHUFFLED = ["sat", "cat", "the"]


def score_grid(order):
    """grid[i][j] = q(token i) · k(token j) — depends only on the words, not on i, j."""
    return np.array([[TOK_Q[a] @ TOK_K[b] for b in order] for a in order])


# absolute position embedding: x + p, drawn head to tail
ABS_X = np.array([0.9, 0.35])
ABS_P = np.array([-0.25, 0.65])

# ---------------------------------------------------------------- L5
AMBIG = (2, 14)           # offsets that one 30° hand cannot tell apart
SLOW_DEG = 3              # a second, slow hand: 3° per position
SUM_POS = [(3, 1), (8, 6)]
CLOCK_M = [10, 100, 1000]

# ---------------------------------------------------------------- L6
M_ELEM = 1                # position used for the elementwise walkthrough
DECAY_D = 128
DECAY_R = [0, 10, 40, 200]            # offsets shown in the phasor chain


def phasor_chain(r, d=DECAY_D, base=BASE):
    """Cumulative sum of e^{i r θ_i} over the d/2 pairs, scaled so r = 0 has length 1 (complex array)."""
    th = base ** (-2 * np.arange(d // 2) / d)
    return np.concatenate([[0], np.cumsum(np.exp(1j * r * th))]) / (d // 2)


def phasor_mag(rs, d=DECAY_D):
    """|Σ_i e^{i r θ_i}| / (d/2): the score when every pair contributes equally (q = k)."""
    return np.array([abs(phasor_chain(r, d)[-1]) for r in rs])
