"""Every number shown in the lecture comes from toy.py; these pin the maths the visuals rely on."""
import numpy as np
import toy

A, B = 0.7, -1.9


def test_rotation_facts():
    assert np.allclose(toy.rot(A).T, toy.rot(-A))
    assert np.allclose(toy.rot(A) @ toy.rot(B), toy.rot(A + B))


def test_score_is_relative_rotation():
    for m, n in [(3, 1), (4, 1), (0, 5), (9, 7)]:
        assert np.isclose(toy.score2(m, n), toy.Q @ toy.rot((n - m) * toy.THETA) @ toy.K)
        assert np.isclose(toy.score2(m, n), toy.rope2(toy.Q, m) @ toy.rope2(toy.K, n))


def test_same_offset_same_score():
    s = [toy.score2(m, n) for m, n in toy.SAME_OFFSET]
    assert np.allclose(s, s[0])
    assert not np.isclose(toy.score2(*toy.OTHER_OFFSET), s[0])


def test_rotation_keeps_length():
    for m in range(6):
        assert np.isclose(np.linalg.norm(toy.rope2(toy.Q, m)), np.linalg.norm(toy.Q))


def test_complex_form_matches():
    for m, n in [(3, 1), (4, 1)]:
        q, k = complex(*toy.Q), complex(*toy.K)
        z = (q * np.exp(1j * m * toy.THETA)) * np.conj(k * np.exp(1j * n * toy.THETA))
        assert np.isclose(z.real, toy.score2(m, n))
        assert np.isclose(toy.score2(m, n), abs(q) * abs(k) *
                          np.cos(toy.angle(toy.Q) - toy.angle(toy.K) + (m - n) * toy.THETA))


def test_frequency_ladder():
    assert np.allclose(toy.PAIRS_THETA, [1, 0.1, 0.01, 0.001])


def test_elementwise_equals_block_diag():
    for m in [0, 1, 7, 100]:
        assert np.allclose(toy.rope8(toy.Q8, m), toy.block_diag_R(m) @ toy.Q8)
    assert np.allclose(toy.rotate_half_pairs(np.arange(1, 9.0)), [-2, 1, -4, 3, -6, 5, -8, 7])


def test_pair_scores_sum_and_shift():
    for m, n in [(3, 1), (40, 12)]:
        ps = toy.pair_scores(m, n)
        assert np.isclose(ps.sum(), toy.score8(m, n))
        assert np.allclose(toy.pair_scores(m + 5, n + 5), ps)


def test_single_frequency_is_ambiguous():
    # θ = 30°: offsets 2 and 14 differ by 12·30° = 360°
    assert np.allclose(toy.rot(2 * toy.THETA), toy.rot(14 * toy.THETA))


def test_decay_bound_shrinks():
    b = toy.decay_bound(256)
    assert b[:10].mean() > b[-50:].mean()


def test_shuffle_only_permutes_scores():
    g, s = toy.score_grid(toy.TOKENS), toy.score_grid(toy.SHUFFLED)
    perm = [toy.TOKENS.index(t) for t in toy.SHUFFLED]
    assert np.allclose(s, g[np.ix_(perm, perm)])


def test_slow_hand_separates_ambiguous_offsets():
    a, b = toy.AMBIG
    assert (a * toy.THETA_DEG) % 360 == (b * toy.THETA_DEG) % 360
    assert (a * toy.SLOW_DEG) % 360 != (b * toy.SLOW_DEG) % 360


def test_phasor_sum_shrinks_with_distance():
    mag = toy.phasor_mag(np.arange(0, 256))
    assert np.isclose(mag[0], 1.0)
    assert mag[150:].mean() < 0.5 * mag[:10].mean()
    q, k = toy.phasor_mag([toy.DECAY_R[0]])[0], toy.phasor_mag([toy.DECAY_R[-1]])[0]
    assert k < q
