"""Lesson 5 · Many dimensions, many frequencies: d = 8 → 4 pairs, each a 2-D arrow turning at its own speed."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from stage import Plane2, chip_m
import toy

TH8 = toy.PAIRS_THETA
XS = [-2.6, -0.15, 2.3, 4.75]          # centres of the 4 small planes (pairs view)


def small(i, x, y=1.1, unit=0.72, k=True):
    q = toy.Q8[2 * i:2 * i + 2]
    kk = toy.K8[2 * i:2 * i + 2]
    return Plane2(center=np.array([x, y, 0]), unit=unit, extent=1.25, q=q, k=kk,
                  label_size=24, arc_r=0.28, thick=3.0, deg_size=18)


def pair_col(values, size=28):
    col = DecimalMatrix(np.array(values, float).reshape(-1, 1), num_decimal_places=2,
                        decimal_config=dict(font_size=size), v_buff=0.48)
    for i, e in enumerate(col.get_entries()):
        e.set_color(PAIR_COLORS[i // 2])
    return col


class L5_Dims(Lesson):
    NUM, TITLE, SUB = 5, "Many dimensions, many speeds", "d = 8: four pairs, four clocks"
    SECTIONS = ["title", "pairs", "clocks", "ambiguity", "sum"]
    TOPICS = {"pairs": "split into pairs", "clocks": "each pair: its own speed",
              "ambiguity": "why more than one speed", "sum": "the score adds up the pairs"}

    # ------------------------------------------------------------ pairs
    def pairs(self):
        col = pair_col(toy.Q8).move_to(LEFT * 5.6 + UP * 0.3)
        lab = M(r"\mathbf{q} \in \mathbb{R}^8", 36).next_to(col, UP, buff=0.25)
        self.play(FadeIn(lab), FadeIn(col), run_time=0.8)
        self.say("a real head: d = 8 (or 128)")
        self.beat()

        ents = col.get_entries()
        boxes = VGroup(*[SurroundingRectangle(VGroup(ents[2 * i], ents[2 * i + 1]), buff=0.06,
                                              stroke_color=PAIR_COLORS[i]) for i in range(4)])
        planes = [small(i, x) for i, x in enumerate(XS)]
        frames = VGroup(*[p.box.copy().set_stroke(PAIR_COLORS[i], 2) for i, p in enumerate(planes)])
        tags = VGroup(*[M(rf"\mathbf{{q}}_{{({i})}}", 28).set_color(PAIR_COLORS[i]).next_to(frames[i], UP, buff=0.12)
                        for i in range(4)])
        self.play(ShowCreation(boxes), run_time=0.6)
        self.play(*[FadeIn(p.grid) for p in planes], FadeIn(frames), FadeIn(tags), run_time=0.8)
        for i, p in enumerate(planes):
            self.fade_in_live(p.q_arrow)
        self.play(*[TransformFromCopy(VGroup(ents[2 * i], ents[2 * i + 1]), tags[i].copy().set_opacity(0))
                    for i in range(4)], run_time=0.6)
        self.say("each pair is a 2-D arrow")
        self.beat()

        # block-diagonal R_m: one 2×2 rotation per pair
        s = 0.2
        grid = VGroup()
        for r in range(8):
            for c in range(8):
                blk = r // 2 == c // 2
                sq = Square(s, stroke_color=RULE, stroke_width=1,
                            fill_color=PAIR_COLORS[r // 2] if blk else BG, fill_opacity=0.8 if blk else 1)
                grid.add(sq.move_to([c * s, -r * s, 0]))
        grid.move_to(RIGHT * 2.6 + DOWN * 2.05)
        rm = M(r"R_m =", 36).next_to(grid, LEFT, buff=0.3)
        blabs = VGroup(*[M(rf"R(m\theta_{i})", 26).set_color(PAIR_COLORS[i]).next_to(frames[i], DOWN, buff=0.15)
                         for i in range(4)])
        zero = T("zeros elsewhere", 22, DIM).next_to(grid, RIGHT, buff=0.3)
        self.play(FadeIn(rm), LaggedStartMap(FadeIn, grid, lag_ratio=0.005), FadeIn(zero), run_time=1.0)
        self.play(LaggedStartMap(FadeIn, blabs, lag_ratio=0.15), run_time=0.8)
        self.say("one 2×2 rotation per pair", C_R)
        self.beat()

        formula = M(r"\theta_i = 10000^{-2i/d}", 36).move_to(LEFT * 0.5 + UP * 3.25)
        vals = VGroup(*[M(rf"\theta_{i} = {t:g}", 28).set_color(PAIR_COLORS[i]).move_to(blabs[i])
                        for i, t in enumerate(TH8)])
        self.play(FadeIn(formula, shift=0.1 * DOWN), run_time=0.6)
        self.play(*[Transform(blabs[i], vals[i]) for i in range(4)], run_time=0.9)
        self.say("each pair: its own speed θ_i")
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ clocks
    def clocks(self):
        planes = [small(i, x, y=0.5, unit=0.85) for i, x in enumerate(XS)]
        for p in planes:
            p.box.shift(0)
        heads = VGroup(*[M(rf"\theta_{i} = {t:g}", 30).set_color(PAIR_COLORS[i]).next_to(p.box, UP, buff=0.15)
                         for i, (p, t) in enumerate(zip(planes, TH8))])
        turns = []
        for i, p in enumerate(planes):
            d = DecimalNumber(0, num_decimal_places=1, font_size=28, color=PAIR_COLORS[i])
            tl = T("turns", 22, DIM)
            g = VGroup(d, tl)

            def upd(g, p=p, d=d, tl=tl):
                d.set_value(round(p.qa.get_value() / (2 * np.pi), 1) + 0.0)
                tl.next_to(d, RIGHT, buff=0.1).align_to(d, DOWN)
                g.next_to(p.box, DOWN, buff=0.2)
            g.add_updater(upd)
            upd(g)
            turns.append(g)
        mlab = T("m =", 40)
        mnum = DecimalNumber(0, num_decimal_places=0, font_size=44, group_with_commas=False)
        VGroup(mlab, mnum).arrange(RIGHT, buff=0.2).move_to(LEFT * 5.6 + UP * 0.5)
        mnum.add_updater(lambda d: d.set_value(round(planes[0].qa.get_value() / TH8[0])))
        frames = VGroup(*[p.box.copy().set_stroke(PAIR_COLORS[i], 2) for i, p in enumerate(planes)])
        self.play(*[FadeIn(p.grid) for p in planes], FadeIn(frames), FadeIn(heads), FadeIn(mlab), run_time=0.8)
        self.fade_in_live(*[p.q_arrow for p in planes], mnum, *turns)
        self.say("position m drives all four hands")
        self.beat()

        for m in toy.CLOCK_M:
            self.play(*[p.qa.animate.set_value(m * t) for p, t in zip(planes, TH8)],
                      run_time=3.0, rate_func=linear)
            fast = m * TH8[0] / (2 * np.pi)
            slow = np.degrees(m * TH8[3])
            self.say(f"m = {m}: fast {fast:.0f} turns, slow {slow:.0f}°")
            self.beat()
        self.say("fast: local detail · slow: long range", C_OFF)
        self.play(FlashAround(frames[0], color=PAIR_COLORS[0]), FlashAround(frames[3], color=PAIR_COLORS[3]),
                  run_time=0.8)
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ ambiguity
    def ambiguity(self):
        a, b = toy.AMBIG
        unit = np.array([1.0, 0.0])
        rows = [(toy.THETA_DEG, "fast hand: 30° per step", 1.15), (toy.SLOW_DEG, "slow hand: 3° per step", -1.55)]
        cols = [(-1.6, a), (2.6, b)]
        heads = VGroup(*[T(f"offset {r}", 34, C_OFF).move_to([x, 3.05, 0]) for x, r in cols])
        self.play(FadeIn(heads), run_time=0.5)
        prev_planes = []
        for row_i, (deg_step, label, y) in enumerate(rows):
            planes = [Plane2(center=np.array([x, y, 0]), unit=0.95, extent=1.05, q=unit, k=unit,
                             label_size=1, arc_r=0.3, thick=4.0) for x, _ in cols]
            lab = T(label, 28, SOFT).move_to([-5.3, y, 0])
            readouts = []
            for p, (x, r) in zip(planes, cols):
                d = DecimalNumber(0, num_decimal_places=0, font_size=30, color=C_Q)
                sym = T("°", 30, C_Q)
                g = VGroup(d, sym)

                def upd(g, p=p, d=d, sym=sym):
                    d.set_value(round(np.degrees(p.qa.get_value()) % 360.0001))
                    sym.next_to(d, RIGHT, buff=0.03).align_to(d, UP)
                    g.next_to(p.box, RIGHT, buff=0.25)
                g.add_updater(upd)
                upd(g)
                readouts.append(g)
            self.play(FadeIn(lab), *[FadeIn(p.grid) for p in planes], run_time=0.6)
            self.fade_in_live(*[p.q_arrow for p in planes], *readouts)
            self.play(*[p.qa.animate.set_value(np.radians(r * deg_step)) for p, (x, r) in zip(planes, cols)],
                      run_time=2.4)
            if row_i == 0:
                eq = M(r"=", 60, BAD).move_to([0.5, y, 0])
                self.play(FadeIn(eq, scale=1.4), run_time=0.5)
                self.say("one hand: offsets 2 and 14 look the same", BAD)
            else:
                ne = M(r"\neq", 60, GREEN).move_to([0.5, y, 0])
                self.play(FadeIn(ne, scale=1.4), run_time=0.5)
                self.say("add a slow hand: now they differ", GREEN)
            self.beat()
        self.clear_all()

    # ------------------------------------------------------------ sum
    def sum(self):
        (m, n), (m2, n2) = toy.SUM_POS
        xs = [-5.2, -2.75, -0.3, 2.15]
        planes = [small(i, x, y=1.0, unit=0.8) for i, x in enumerate(xs)]
        for p, t in zip(planes, TH8):
            p.set(q=m * t, k=n * t)
        frames = VGroup(*[p.box.copy().set_stroke(PAIR_COLORS[i], 2) for i, p in enumerate(planes)])
        top = M(r"\text{score} = \sum_i \mathbf{q}_{(i)}^{\top}\, R\big((n-m)\theta_i\big)\,\mathbf{k}_{(i)}", 38)
        top.move_to(RIGHT * 0.5 + UP * 3.15)
        chips = chip_m(m, n).move_to(RIGHT * 5.2 + UP * 1.9)
        base_y, sc = -0.95, 1.35
        base = Line([-6.3, base_y, 0], [6.6, base_y, 0], stroke_color=RULE, stroke_width=2)

        def bar(x, getter, color, w=0.6):
            def make():
                v = getter()
                h = max(abs(v) * sc, 0.01)
                r = Rectangle(width=w, height=h, stroke_width=0, fill_color=color, fill_opacity=0.85)
                return r.move_to([x, base_y + np.sign(v) * h / 2, 0])
            return always_redraw(make)

        def val(x, getter, color):
            d = DecimalNumber(0, num_decimal_places=2, font_size=28, color=color)
            d.add_updater(lambda d: d.set_value(toy.r2(getter())).move_to([x, -2.6, 0]))
            return d

        bars = [bar(x, lambda p=p: p.score(), PAIR_COLORS[i]) for i, (p, x) in enumerate(zip(planes, xs))]
        vals = [val(x, lambda p=p: p.score(), PAIR_COLORS[i]) for i, (p, x) in enumerate(zip(planes, xs))]
        total = lambda: sum(p.score() for p in planes)
        self.play(FadeIn(top), *[FadeIn(p.grid) for p in planes], FadeIn(frames), FadeIn(chips), ShowCreation(base),
                  run_time=0.8)
        self.fade_in_live(*[a for p in planes for a in (p.q_arrow, p.k_arrow, p.arc)])
        self.fade_in_live(*bars, *vals)
        self.say("each pair: its own dot product")
        self.beat()

        tb = bar(5.3, total, GOLD, w=0.9)
        tv = val(5.3, total, GOLD)
        plus = M(r"\sum =", 40).move_to([4.2, -2.6, 0])
        self.play(*[TransformFromCopy(b.copy().clear_updaters(), Rectangle(width=0.9, height=0.01).move_to([5.3, base_y, 0]))
                    for b in bars], FadeIn(plus), run_time=0.9)
        self.fade_in_live(tb, tv)
        self.say(f"score = sum of the pairs = {toy.score8(m, n):.2f}", GOLD)
        self.beat()

        self.play(Transform(chips, chip_m(m2, n2).move_to(chips)),
                  *[p.qa.animate.set_value(m2 * t) for p, t in zip(planes, TH8)],
                  *[p.ka.animate.set_value(n2 * t) for p, t in zip(planes, TH8)], run_time=2.5)
        self.say("shift both by 5: every bar stays", C_OFF)
        self.beat()
        self.clear_all()


split_sections(L5_Dims, globals())
