"""Lesson 6 · In practice: x ⊙ cos + rotate(x) ⊙ sin on real numbers, where it sits, long-range decay, recap."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from stage import Plane2, chip_m
import toy

TH = toy.THETA


def col8(values, colors=None, size=26):
    c = DecimalMatrix(np.array(values, float).reshape(-1, 1), num_decimal_places=2,
                      decimal_config=dict(font_size=size), v_buff=0.42)
    for i, e in enumerate(c.get_entries()):
        e.set_color(colors[i] if colors else PAIR_COLORS[i // 2])
    return c


class L6_Practice(Lesson):
    NUM, TITLE, SUB = 6, "In practice", "no matrix, just two elementwise products"
    SECTIONS = ["title", "elementwise", "where", "decay", "recap"]
    TOPICS = {"elementwise": "x ⊙ cos + rotate(x) ⊙ sin", "where": "where it sits in attention",
              "decay": "far tokens: scores shrink", "recap": "recap"}

    # ------------------------------------------------------------ elementwise
    def elementwise(self):
        m = toy.M_ELEM
        x = toy.Q8
        c, s = toy.cos_sin(m)
        rx = toy.rotate_half_pairs(x)
        out = toy.rope8(x, m)
        ref = toy.block_diag_R(m) @ x
        Y = -0.5
        top = M(r"R_m\,\mathbf{x} = \mathbf{x} \odot \cos(m\theta) \ +\ \mathrm{rot}(\mathbf{x}) \odot \sin(m\theta)", 38)
        top.move_to(UP * 3.2)
        X = col8(x).move_to([-5.6, Y, 0])
        C = col8(c, [DIM] * 8).move_to([-3.75, Y, 0])
        RX = col8(rx).move_to([-1.55, Y, 0])
        S = col8(s, [DIM] * 8).move_to([0.3, Y, 0])
        OUT = col8(out).move_to([2.55, Y, 0])
        REF = col8(ref).move_to([5.45, Y, 0])
        ops = [M(t, 40).move_to([xx, Y, 0]) for t, xx in
               [(r"\odot", -4.65), (r"+", -2.65), (r"\odot", -0.62), (r"=", 1.45)]]
        heads = [M(t, 30).next_to(cc, UP, buff=0.18) for t, cc in
                 [(r"\mathbf{x}", X), (r"\cos(m\theta_i)", C), (r"\mathrm{rot}(\mathbf{x})", RX),
                  (r"\sin(m\theta_i)", S), (r"R_m\mathbf{x}", OUT)]]
        self.play(FadeIn(top), FadeIn(X), FadeIn(heads[0]), run_time=0.8)
        self.say(f"x: 8 numbers = 4 pairs, at m = {m}")
        self.beat()

        self.play(FadeIn(ops[0]), FadeIn(C), FadeIn(heads[1]), run_time=0.8)
        self.say("cos of each pair's angle, twice")
        self.beat()

        # rot(x): swap within each pair, negate the first
        xe, re = X.get_entries(), RX.get_entries()
        for e in re:
            e.set_opacity(0)
        self.play(FadeIn(ops[1]), FadeIn(RX.get_brackets()), FadeIn(heads[2]), run_time=0.5)
        anims = []
        for j in range(8):
            src = j + 1 if j % 2 == 0 else j - 1
            tgt = re[j].copy().set_opacity(1)
            anims.append(TransformFromCopy(xe[src], tgt, path_arc=-PI / 3))
            re[j].become(tgt)
            re[j].set_opacity(0)
        self.play(LaggedStart(*anims, lag_ratio=0.08), run_time=1.8)
        for e in re:
            e.set_opacity(1)
        neg = VGroup(*[SurroundingRectangle(re[j], buff=0.04, stroke_color=BAD, stroke_width=2) for j in range(0, 8, 2)])
        self.play(ShowCreation(neg), run_time=0.5)
        self.say("swap each pair, negate the first", BAD)
        self.beat()

        self.play(FadeOut(neg), FadeIn(ops[2]), FadeIn(S), FadeIn(heads[3]), run_time=0.8)
        self.say("sin of each pair's angle")
        self.beat()

        oe = OUT.get_entries()
        for e in oe:
            e.set_opacity(0)
        self.play(FadeIn(ops[3]), FadeIn(OUT.get_brackets()), FadeIn(heads[4]), run_time=0.5)
        rows = []
        for j in range(8):
            hl = VGroup(*[SurroundingRectangle(col.get_entries()[j], buff=0.03, stroke_color=GOLD, stroke_width=1.5)
                          for col in (X, C, RX, S)])
            rows.append(hl)
        for j in range(8):
            self.play(FadeIn(rows[j]), oe[j].animate.set_opacity(1), run_time=0.22)
            self.play(FadeOut(rows[j]), run_time=0.12)
        self.say("multiply, add: the rotated vector")
        self.beat()

        rh = M(r"\text{full } R_m \text{ matmul}", 26, C_R).next_to(REF, UP, buff=0.18)
        checks = VGroup(*[M(r"\checkmark", 30, GREEN).next_to(e, RIGHT, buff=0.12) for e in REF.get_entries()])
        self.play(FadeIn(REF), FadeIn(rh), run_time=0.8)
        self.play(LaggedStartMap(FadeIn, checks, lag_ratio=0.08), run_time=0.8)
        self.say("same numbers, no 8×8 matrix", GREEN)
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ where
    def where(self):
        ys = {"q": 1.7, "k": 0.0, "v": -1.7}
        cols = {"q": C_Q, "k": C_K, "v": SOFT}
        xb = block("x", w=1.0, h=0.8, color=SOFT).move_to([-5.9, 0, 0])
        W = {t: block(f"W_{t}", w=1.3, h=0.7, color=cols[t]).move_to([-3.6, ys[t], 0]) for t in ys}
        outs = {t: M(rf"\mathbf{{{t}}}", 40).set_color(cols[t]).move_to([-1.9, ys[t], 0]) for t in ys}
        att = block("softmax(q·kᵀ) · v", w=2.6, h=4.2, color=GOLD).move_to([4.9, 0, 0])
        lines = VGroup()
        for t in ys:
            lines.add(arrow(xb.get_right(), W[t].get_left(), DIM, thick=2.5))
            lines.add(arrow(W[t].get_right(), outs[t].get_left(), DIM, thick=2.5))
        feed = {t: arrow(outs[t].get_right(), [att.get_left()[0], ys[t], 0], DIM, thick=2.5) for t in ys}
        self.play(FadeIn(xb), *[FadeIn(W[t]) for t in ys], FadeIn(lines), *[FadeIn(outs[t]) for t in ys],
                  run_time=1.0)
        self.play(*[GrowArrow(a) for a in feed.values()], FadeIn(att), run_time=0.8)
        self.say("one attention layer")
        self.beat()

        rope = {t: block("RoPE", w=1.4, h=0.65, color=C_R).move_to([0.9, ys[t], 0]) for t in ("q", "k")}
        for r in rope.values():
            r[0].set_fill(BG, 1)          # box hides the line behind it; the label stays on top
        self.play(*[FadeIn(rope[t], shift=0.4 * DOWN) for t in rope], run_time=0.8)
        no = T("no RoPE on v", 26, DIM).move_to([0.9, ys["v"] - 0.45, 0])
        self.play(FadeIn(no), run_time=0.5)
        self.say("rotate q and k, never v", C_R)
        self.beat()

        facts = VGroup(chip("no learned weights", C_R, 24, h=0.6),
                       chip("cos / sin tables: precomputed", C_R, 24, h=0.6),
                       chip("every layer, every head", C_R, 24, h=0.6)).arrange(RIGHT, buff=0.35)
        facts.move_to(DOWN * 2.75)
        self.play(LaggedStartMap(FadeIn, facts, shift=0.1 * UP, lag_ratio=0.25), run_time=1.0)
        self.say("cheap: O(d) per token", C_R)
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ decay
    def decay(self):
        r = ValueTracker(0.0)
        o = np.array([-6.0, -0.6, 0])
        sc = 4.0

        def chain():
            z = toy.phasor_chain(r.get_value())
            pts = np.stack([o + sc * np.array([p.real, p.imag, 0]) for p in z])
            v = VMobject(stroke_color=C_Q, stroke_width=2.5)
            v.set_points_as_corners(pts)
            return v
        ch = always_redraw(chain)
        res = always_redraw(lambda: arrow(o, o + sc * np.array([toy.phasor_chain(r.get_value())[-1].real,
                                                                  toy.phasor_chain(r.get_value())[-1].imag, 0]),
                                          GOLD, thick=4, buff=0, tip=0.12))
        axes = Axes(x_range=(0, 220, 50), y_range=(0, 1, 0.5), width=5.0, height=3.2)
        axes.move_to([3.9, -0.5, 0])
        xl = T("offset |m − n|", 24, DIM).next_to(axes, DOWN, buff=0.15)
        yl = T("score", 24, DIM).next_to(axes, UP, buff=0.1).align_to(axes, LEFT)
        rs = np.arange(0, 221)
        mags = toy.phasor_mag(rs)
        P_all = np.stack([axes.c2p(x, y) for x, y in zip(rs, mags)])

        def curve():
            k = max(2, int(r.get_value()) + 1)
            v = VMobject(stroke_color=GOLD, stroke_width=3)
            v.set_points_as_corners(P_all[:k])
            return v
        cv = always_redraw(curve)
        dot = always_redraw(lambda: Dot(axes.c2p(r.get_value(), float(toy.phasor_mag([r.get_value()])[0])),
                                        radius=0.07, fill_color=GOLD))
        top = M(r"\text{score} = \mathrm{Re}\Big[\sum_i h_i\, e^{i(m-n)\theta_i}\Big]", 40).move_to(UP * 3.1)
        note = T("(all h_i = 1: one arrow per pair, head to tail)", 24, DIM).next_to(top, DOWN, buff=0.2)
        self.play(FadeIn(top), FadeIn(note), ShowCreation(axes), FadeIn(xl), FadeIn(yl), run_time=1.0)
        self.fade_in_live(ch, res, cv, dot)
        self.say("offset 0: all 64 pair arrows line up", GOLD)
        self.beat()
        for target in toy.DECAY_R[1:]:
            self.play(r.animate.set_value(target), run_time=2.5, rate_func=linear)
            self.say(f"offset {target}: arrows fan out, sum {toy.phasor_mag([target])[0]:.2f}", GOLD)
            self.beat()
        self.say("far apart → weaker, never forced to 0", C_OFF)
        self.play(FlashAround(cv, color=C_OFF), run_time=0.8)
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ recap
    def recap(self):
        (m, n) = toy.SAME_OFFSET[0]
        P = Plane2()
        P.set(q=m * TH, k=n * TH)
        chips = chip_m(m, n).next_to(P.box, UP, buff=0.25)
        lines = VGroup(
            M(r"\mathbf{q} \to R(m\theta)\,\mathbf{q} \qquad \mathbf{k} \to R(n\theta)\,\mathbf{k}", 38),
            M(r"\text{score} = \mathbf{q}^{\top}\, R\big((n-m)\theta\big)\,\mathbf{k}", 40),
        ).arrange(DOWN, buff=0.6).move_to(RIGHT * 3.3 + UP * 1.3)
        tag = T("absolute rotation in,\nrelative offset out", 40, C_OFF).move_to(RIGHT * 3.3 + DOWN * 1.2)
        self.play(FadeIn(P.grid), FadeIn(chips), FadeIn(lines[0]), run_time=0.8)
        self.fade_in_live(*P.live())
        self.play(FadeIn(lines[1], shift=0.1 * DOWN), run_time=0.7)
        self.say("each token rotates by its own position")
        self.beat()

        tracker = ValueTracker(0)
        cm = always_redraw(lambda: chip_m(m + round(tracker.get_value()), n + round(tracker.get_value())).move_to(chips))
        self.remove(chips)
        self.add(cm)
        self.play(tracker.animate.set_value(9), P.qa.animate.set_value((m + 9) * TH), P.ka.animate.set_value((n + 9) * TH),
                  run_time=4.0, rate_func=linear)
        self.play(FadeIn(tag, shift=0.1 * UP), run_time=0.8)
        self.say("slide both: the score never moves", C_OFF)
        self.beat()


split_sections(L6_Practice, globals())
