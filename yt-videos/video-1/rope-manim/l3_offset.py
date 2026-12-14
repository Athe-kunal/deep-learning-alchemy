"""Lesson 3 · Why only m − n survives: each equation step moves the arrows; the score never moves."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from stage import Plane2, chip_m
import toy

TH = toy.THETA
GAP0 = round(np.degrees(toy.angle(toy.Q) - toy.angle(toy.K)))   # 41°: q and k's own angle
EQ_X = 3.25          # centre of the equation column


def eq(s, size=38):
    return M(s, size)


class L3_Offset(Lesson):
    NUM, TITLE, SUB = 3, "Why only m − n survives", "rotate both, the angle between them stays"
    SECTIONS = ["title", "derive", "shift"]
    TOPICS = {"derive": "the algebra, moving the arrows", "shift": "same offset, same score"}

    # ------------------------------------------------------------ derive
    def derive(self):
        m, n = toy.SAME_OFFSET[0]
        P = Plane2()
        chips = chip_m(m, n).next_to(P.box, UP, buff=0.25)
        self.play(FadeIn(P.grid), run_time=0.6)
        self.fade_in_live(P.q_arrow, P.k_arrow, P.q_label, P.k_label, P.score_label, P.score_num,
                          P.arc, P.deg)
        self.say(f"q and k: {GAP0}° apart", C_OFF)
        self.beat()

        # 1 · rotate q by mθ
        # built as 3 pieces so each half appears with its own rotation (no stray brackets)
        l1 = VGroup(eq(r"\text{score} ="), eq(r"\big(R(m\theta)\,\mathbf{q}\big)^{\top}"),
                    eq(r"\big(R(n\theta)\,\mathbf{k}\big)")).arrange(RIGHT, buff=0.12)
        l1[2].align_to(l1[1], DOWN)
        l1.move_to(RIGHT * EQ_X + UP * 2.4)
        gq = P.ghost("q")
        self.add(gq)
        self.play(FadeIn(chips[0]), FadeIn(l1[:2]), run_time=0.6)
        self.play(*P.turn(q=m * TH), run_time=1.6)
        self.say(f"rotate q by mθ = {m * 30}°", C_Q)
        self.beat()

        # 2 · rotate k by nθ; the gap appears
        gk = P.ghost("k")
        self.add(gk)
        self.play(FadeIn(chips[1]), FadeIn(l1[2]), run_time=0.6)
        self.play(*P.turn(k=n * TH), run_time=1.2)
        self.say(f"gap: {GAP0}° + (m − n)·30° = {GAP0 + (m - n) * 30}°", C_OFF)
        self.beat()

        # 3 · transpose moves inside
        l2 = eq(r"= \mathbf{q}^{\top}\, R(m\theta)^{\top}\, R(n\theta)\,\mathbf{k}").next_to(l1, DOWN, buff=0.45)
        l2.align_to(l1[1], LEFT).shift(LEFT * 0.45)
        self.play(TransformMatchingShapes(l1[1:].copy(), l2), run_time=1.2)
        self.say("same score, rearranged")
        self.beat()

        # 4 · Rᵀ(mθ) = R(−mθ): undo q's rotation on both arrows
        fact = eq(r"R(a)^{\top} = R(-a)", 32).set_color(DIM).next_to(l2, RIGHT, buff=0.4)
        if fact.get_right()[0] > SAFE_X:
            fact.next_to(l2, DOWN, buff=0.25).align_to(l2, RIGHT)
        l3 = eq(r"= \mathbf{q}^{\top}\, R(-m\theta)\, R(n\theta)\,\mathbf{k}").next_to(l2, DOWN, buff=0.45)
        l3.align_to(l2, LEFT)
        if fact.get_bottom()[1] < l2.get_bottom()[1]:
            l3.next_to(fact, DOWN, buff=0.35).align_to(l2, LEFT)
        self.play(FadeIn(fact, shift=0.1 * LEFT), run_time=0.5)
        self.play(TransformMatchingTex(l2.copy(), l3), run_time=1.0)
        self.say("so both turn back by mθ")
        self.beat()
        self.play(*P.turn(q=0, k=(n - m) * TH), run_time=2.0)
        self.play(FlashAround(P.score_num, color=C_OFF), run_time=0.8)
        self.say("q is home, score unchanged", C_OFF)
        self.beat()

        # 5 · only the relative rotation is left
        l4 = eq(r"= \mathbf{q}^{\top}\, R\big((n-m)\theta\big)\,\mathbf{k}", 44).next_to(l3, DOWN, buff=0.5)
        l4.align_to(l3, LEFT)
        box = SurroundingRectangle(l4, buff=0.15, stroke_color=C_OFF)
        k_tag = M(r"R\big((n-m)\theta\big)\mathbf{k}", 30).next_to(P.k_label, DOWN, buff=0.1)
        self.play(TransformMatchingTex(l3.copy(), l4), run_time=1.2)
        self.play(ShowCreation(box), FadeIn(k_tag), run_time=0.6)
        self.say("only n − m is left", C_OFF)
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ shift
    def shift(self):
        P = Plane2()
        (m, n) = toy.SAME_OFFSET[0]
        P.set(q=m * TH, k=n * TH)
        top = eq(r"\text{score} = \mathbf{q}^{\top}\, R\big((n-m)\theta\big)\,\mathbf{k}", 38)
        top.move_to(RIGHT * EQ_X + UP * 2.55)
        chips = chip_m(m, n).next_to(P.box, UP, buff=0.25)

        # table: (m, n) | m − n | score
        xs = [1.35, 3.3, 5.3]
        head = VGroup(eq(r"(m,\ n)", 34), eq(r"m-n", 34), eq(r"\text{score}", 34))
        for h, x in zip(head, xs):
            h.move_to([x, 1.35, 0])
        rule = Line([0.5, 1.0, 0], [6.4, 1.0, 0], stroke_color=RULE, stroke_width=2)

        self.play(FadeIn(P.grid), FadeIn(chips), FadeIn(top), run_time=0.6)
        self.fade_in_live(*P.live())
        self.play(FadeIn(head), ShowCreation(rule), run_time=0.6)
        self.add_row(xs, 0, m, n, P)
        self.say("start at m = 3, n = 1")
        self.beat()

        prev = m
        for i, (m2, n2) in enumerate(toy.SAME_OFFSET[1:] + [toy.OTHER_OFFSET], start=1):
            other = (m2, n2) == toy.OTHER_OFFSET
            new = chip_m(m2, n2).move_to(chips)
            old = ghosts if i > 1 else VGroup()
            ghosts = VGroup(P.ghost("q", 0.2), P.ghost("k", 0.2))
            self.add(ghosts)
            self.play(Transform(chips, new), FadeOut(old), *P.turn(q=m2 * TH, k=n2 * TH), run_time=2.0)
            self.add_row(xs, i, m2, n2, P, bad=other)
            if other:
                self.say("new offset, new score", BAD)
            else:
                self.say(f"shift both by {m2 - prev}: same gap", C_OFF)
            prev = m2
            self.beat()
        self.clear_all()

    def add_row(self, xs, i, m, n, P, bad=False):
        y = 0.55 - 0.62 * i
        col = BAD if bad else INK
        s = toy.r2(toy.score2(m, n))
        row = VGroup(eq(rf"({m},\ {n})", 34), eq(rf"{m - n}", 34).set_color(C_OFF), eq(f"{s:.2f}", 34))
        for c, x in zip(row, xs):
            c.move_to([x, y, 0])
        row[0].set_color(col)
        row[2].set_color(BAD if bad else C_OFF)
        # the score value flies from the live readout into the table
        self.play(FadeIn(row[:2], shift=0.1 * DOWN), TransformFromCopy(P.score_num.copy().clear_updaters(), row[2]),
                  run_time=0.8)


split_sections(L3_Offset, globals())
