"""Lesson 4 · The complex view: multiplying by e^{imθ} adds mθ to the angle; the score's angles just add."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from stage import Plane2, chip_m
import toy

TH = toy.THETA
EQ_X = 3.2


def deg(v):
    return round(np.degrees(toy.angle(v)))


class L4_Complex(Lesson):
    NUM, TITLE, SUB = 4, "The complex view", "rotating = multiplying by a unit complex number"
    SECTIONS = ["title", "complex"]
    TOPICS = {}

    def polar_arc(self, P, getter, color, r):
        def make():
            a = toy.angle(getter())
            return Arc(start_angle=0, angle=a if abs(a) > 1e-3 else 1e-3, radius=r, arc_center=P.o,
                       stroke_color=color, stroke_width=4)
        return always_redraw(make)

    def complex(self):
        m, n = toy.SAME_OFFSET[0]
        P = Plane2()
        re_l = T("Re", 26, DIM).next_to(P.box, RIGHT, buff=0.1).set_y(P.o[1])
        im_l = T("Im", 26, DIM).next_to(P.box, UP, buff=0.1).set_x(P.o[0])
        q1, q2 = toy.Q
        e1 = M(rf"\mathbf{{q}} = q_1 + i\,q_2 = {q1:.2f} + {q2:.2f}\,i", 40).move_to(RIGHT * EQ_X + UP * 2.7)
        self.play(FadeIn(P.grid), FadeIn(re_l), FadeIn(im_l), FadeIn(e1), run_time=0.8)
        self.fade_in_live(P.q_arrow, P.q_label)
        self.say("q as one complex number", C_Q)
        self.beat()

        # polar form: length and angle
        aq = self.polar_arc(P, P.q, C_Q, 0.45)
        e2 = M(rf"\mathbf{{q}} = |\mathbf{{q}}|\,e^{{i\varphi_q}} = {np.linalg.norm(toy.Q):.2f}\,e^{{i\cdot {deg(toy.Q)}^\circ}}",
               40).next_to(e1, DOWN, buff=0.45)
        self.fade_in_live(aq)
        self.play(FadeIn(e2, shift=0.1 * DOWN), run_time=0.8)
        self.say(f"length 1.12, angle φ_q = {deg(toy.Q)}°", C_Q)
        self.beat()

        # × e^{imθ}: the angle grows by mθ, the length stays
        e3 = M(r"\mathbf{q}\,e^{im\theta} = |\mathbf{q}|\,e^{i(\varphi_q + m\theta)}", 40).next_to(e2, DOWN, buff=0.45)
        chips = chip_m(m, n).next_to(P.box, UP, buff=0.55)
        self.add(P.ghost("q"))
        self.play(FadeIn(e3, shift=0.1 * DOWN), FadeIn(chips[0]), run_time=0.7)
        self.play(*P.turn(q=m * TH), run_time=1.6)
        self.say(f"× e^(imθ): angle + {m * 30}°", C_Q)
        self.beat()

        # k the same way, at n
        ak = self.polar_arc(P, P.k, C_K, 0.32)
        e4 = M(r"\mathbf{k}\,e^{in\theta} = |\mathbf{k}|\,e^{i(\varphi_k + n\theta)}", 40).next_to(e3, DOWN, buff=0.4)
        self.fade_in_live(P.k_arrow, P.k_label, ak)
        self.add(P.ghost("k"))
        self.play(FadeIn(e4, shift=0.1 * DOWN), FadeIn(chips[1]), run_time=0.7)
        self.play(*P.turn(k=n * TH), run_time=1.2)
        self.say(f"k: φ_k = −{-deg(toy.K)}°, plus {n * 30}°", C_K)
        self.beat()

        # the score: conjugate subtracts angles
        old = VGroup(e1, e2, e3, e4)
        s1 = M(r"\text{score} = \mathrm{Re}\big[\,\mathbf{q}\,e^{im\theta}\ \overline{\mathbf{k}\,e^{in\theta}}\,\big]", 40)
        s1.move_to(RIGHT * EQ_X + UP * 2.6)
        s2 = M(r"= \mathrm{Re}\big[\,\mathbf{q}\,\bar{\mathbf{k}}\ e^{i(m-n)\theta}\,\big]", 40).next_to(s1, DOWN, buff=0.45)
        self.play(FadeOut(old, shift=0.2 * UP), FadeIn(s1, shift=0.2 * UP), run_time=0.9)
        self.fade_in_live(P.arc, P.deg, P.score_label, P.score_num)
        self.say("conjugate: k's angle gets subtracted", C_K)
        self.beat()
        self.play(TransformMatchingShapes(s1.copy(), s2), run_time=1.2)
        self.say("positions meet only as m − n", C_OFF)
        self.beat()

        s3 = M(r"= |\mathbf{q}|\,|\mathbf{k}|\,\cos\big(\varphi_q - \varphi_k + (m-n)\theta\big)", 40).next_to(s2, DOWN, buff=0.45)
        s3.align_to(s2, LEFT)
        if s3.get_right()[0] > SAFE_X:
            s3.shift(LEFT * (s3.get_right()[0] - SAFE_X + 0.1))
        gq, gk = deg(toy.Q), -deg(toy.K)
        nq, nk = np.linalg.norm(toy.Q), np.linalg.norm(toy.K)
        s4 = M(rf"= {nq:.2f}\cdot {nk:.2f}\cdot\cos({gq}^\circ + {gk}^\circ + {(m - n) * 30}^\circ) = {toy.score2(m, n):.2f}",
               34).next_to(s3, DOWN, buff=0.45)
        s4.align_to(s3, LEFT)
        if s4.get_right()[0] > SAFE_X - 0.3:
            s4.shift(LEFT * (s4.get_right()[0] - SAFE_X + 0.35))
        self.play(FadeIn(s3, shift=0.1 * DOWN), run_time=0.9)
        self.say("content angle + offset angle", C_OFF)
        self.beat()
        box = SurroundingRectangle(s4, buff=0.12, stroke_color=C_OFF)
        self.play(FadeIn(s4, shift=0.1 * DOWN), run_time=0.8)
        self.play(ShowCreation(box), FlashAround(P.score_num, color=C_OFF), run_time=0.8)
        self.say(f"{gq}° + {gk}° + 60° = {gq + gk + 60}°: the arc", C_OFF)
        self.beat()
        self.clear_all()


split_sections(L4_Complex, globals())
