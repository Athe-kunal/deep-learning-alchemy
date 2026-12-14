"""Lesson 2 · Rotate by position (d = 2): R(mθ)·q computed on numbers, then the arrow moves there."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from stage import Plane2, chip_m, live_column
import toy

TH = toy.THETA


def mat(rows, size=34, color=INK):
    return DecimalMatrix(np.array(rows, float), num_decimal_places=2, decimal_config=dict(font_size=size),
                         h_buff=0.55, v_buff=0.6).set_color(color)


class L2_Rotate(Lesson):
    NUM, TITLE, SUB = 2, "Rotate by position", "d = 2: turn q by m·θ"
    SECTIONS = ["title", "matrix", "positions"]
    TOPICS = {"matrix": "one rotation, on numbers", "positions": "m = 0, 1, 2, 3, 4"}

    # ------------------------------------------------------------ matrix
    def matrix(self):
        P = Plane2()
        f = M(r"f(\mathbf{q}, m) = R(m\theta)\,\mathbf{q}", 44).move_to(RIGHT * 3.4 + UP * 2.75)
        qcol = mat(toy.Q.reshape(-1, 1), color=C_Q)
        qlab = M(r"\mathbf{q} =", 40)
        VGroup(qlab, qcol).arrange(RIGHT, buff=0.2).move_to(RIGHT * 3.4 + UP * 0.6)
        self.play(FadeIn(P.grid), FadeIn(f), run_time=0.6)
        self.fade_in_live(P.q_arrow, P.q_label)
        self.play(FadeIn(qlab), TransformFromCopy(P.q_label, qcol), run_time=0.9)
        self.say("q: an arrow and two numbers", C_Q)
        self.beat()

        Rsym = M(r"R(m\theta) = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix}", 38)
        Rsym.move_to(RIGHT * 3.4 + UP * 1.0)
        self.play(VGroup(qlab, qcol).animate.move_to(RIGHT * 3.4 + DOWN * 1.2), FadeIn(Rsym, shift=0.1 * UP),
                  run_time=1.0)
        self.say("the rotation matrix", C_R)
        self.beat()

        # m = 1 → θ = 30°: numbers
        R1 = toy.rot(TH)
        Rn = mat(R1, color=C_R)
        qn = mat(toy.Q.reshape(-1, 1), color=C_Q)
        res = mat(toy.rope2(toy.Q, 1).reshape(-1, 1), color=C_Q)
        dot, eqs = M(r"\cdot", 44), M(r"=", 44)
        row = VGroup(Rn, dot, qn, eqs, res).arrange(RIGHT, buff=0.22).move_to(RIGHT * 2.85 + UP * 0.55)
        if row.get_right()[0] > SAFE_X:
            row.shift(LEFT * (row.get_right()[0] - SAFE_X + 0.1))
        m1 = M(r"m = 1:\ \ m\theta = 30^\circ", 36).next_to(row, UP, buff=0.5)
        for e in res.get_entries():
            e.set_opacity(0)
        self.play(FadeOut(Rsym, shift=0.1 * UP), FadeIn(m1), FadeIn(Rn), FadeIn(dot), FadeIn(eqs),
                  FadeIn(res.get_brackets()), ReplacementTransform(qcol, qn), FadeOut(qlab), run_time=1.0)
        self.say("m = 1: plug in 30°")
        self.beat()

        # row by row
        Re, qe, re = Rn.get_entries(), qn.get_entries(), res.get_entries()
        r = toy.rope2(toy.Q, 1)
        lines = [
            (0, rf"0.87 \cdot 1.00 \ -\ 0.50 \cdot 0.50 = {r[0]:.2f}"),
            (1, rf"0.50 \cdot 1.00 \ +\ 0.87 \cdot 0.50 = {r[1]:.2f}"),
        ]
        work = None
        for i, tex in lines:
            hl_row = SurroundingRectangle(VGroup(Re[2 * i], Re[2 * i + 1]), buff=0.1, stroke_color=GOLD)
            hl_col = SurroundingRectangle(qn.get_entries(), buff=0.1, stroke_color=GOLD)
            w = M(tex, 34).next_to(row, DOWN, buff=0.6 + 0.6 * i)
            self.play(ShowCreation(hl_row), ShowCreation(hl_col), FadeIn(w, shift=0.1 * DOWN), run_time=0.8)
            self.play(re[i].animate.set_opacity(1), FadeOut(hl_row), FadeOut(hl_col), run_time=0.6)
            self.say(f"row {i + 1} times q → {r[i]:.2f}", GOLD)
            self.beat()
            work = w

        ghost = P.ghost("q")
        self.add(ghost)
        self.play(*P.turn(q=TH), FlashAround(res, color=C_Q), run_time=1.4)
        self.say("the arrow lands on the result", C_Q)
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ positions
    def positions(self):
        P = Plane2()
        f = M(r"f(\mathbf{q}, m) = R(m\theta)\,\mathbf{q}", 44).move_to(RIGHT * 3.4 + UP * 2.75)
        chips = chip_m(0).next_to(P.box, UP, buff=0.25)
        col = live_column(P.q, C_Q, 32)
        clab = M(r"R(m\theta)\,\mathbf{q} =", 38)
        VGroup(clab, col).arrange(RIGHT, buff=0.2).move_to(RIGHT * 3.2 + UP * 0.9)
        nlab = M(r"\Vert R(m\theta)\,\mathbf{q} \Vert =", 36)
        nval = DecimalNumber(float(np.linalg.norm(toy.Q)), num_decimal_places=2, font_size=36, color=C_Q)
        VGroup(nlab, nval).arrange(RIGHT, buff=0.2).next_to(VGroup(clab, col), DOWN, buff=0.6)
        self.play(FadeIn(P.grid), FadeIn(f), FadeIn(chips), FadeIn(clab), run_time=0.6)
        self.fade_in_live(P.q_arrow, P.q_label, col)
        self.play(FadeIn(nlab), FadeIn(nval), run_time=0.5)
        self.say("m = 0: no rotation yet")
        self.beat()

        for m in range(1, 5):
            self.add(P.ghost("q", 0.22))
            self.play(Transform(chips, chip_m(m).move_to(chips, aligned_edge=LEFT)), *P.turn(q=m * TH),
                      run_time=1.0)
            self.say(f"m = {m}: turned {m * 30}°, same length", C_Q)
            self.beat()

        # k gets the same rule at its own position n
        n = 1
        fk = M(r"f(\mathbf{k}, n) = R(n\theta)\,\mathbf{k}", 44).next_to(f, DOWN, buff=0.3)
        self.play(FadeOut(VGroup(clab, col, nlab, nval)), FadeIn(fk, shift=0.1 * DOWN), run_time=0.6)
        self.fade_in_live(P.k_arrow, P.k_label)
        self.add(P.ghost("k", 0.22))
        self.play(Transform(chips, chip_m(4, n).move_to(chips, aligned_edge=LEFT)), *P.turn(k=n * TH),
                  run_time=1.0)
        self.say("k: same rule, its own n", C_K)
        self.beat()

        self.fade_in_live(P.arc, P.deg, P.score_label, P.score_num)
        q_ = M(r"\text{score} = \big(R(m\theta)\mathbf{q}\big)^{\top}\big(R(n\theta)\mathbf{k}\big)", 38)
        q_.next_to(fk, DOWN, buff=0.7)
        self.play(FadeIn(q_, shift=0.1 * UP), run_time=0.8)
        self.say("what does the score see?", C_OFF)
        self.beat()
        self.clear_all()


split_sections(L2_Rotate, globals())
