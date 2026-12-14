"""Lesson 1 · Attention can't see order: shuffle the words, the scores just move with them."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401
from style import *  # noqa: F401,F403
from stage import Plane2
import toy

C_X, C_P, C_SUM = INK, GREEN, PURPLE
CELL = 1.05
GRID_O = np.array([-3.4, -0.35, 0])    # centre of the 3×3 grid


def cell_pos(i, j):
    return GRID_O + np.array([(j - 1) * CELL, (1 - i) * CELL, 0])


class L1_Order(Lesson):
    NUM, TITLE, SUB = 1, "Attention can't see order", "shuffle the words, the scores just move"
    SECTIONS = ["title", "scores", "absolute"]
    TOPICS = {"scores": "scores ignore position", "absolute": "the old fix: add a vector"}

    # ------------------------------------------------------------ scores
    def scores(self):
        order = toy.TOKENS
        chips = {t: chip(t, BLUE, 30, h=0.65, min_w=1.2) for t in order}
        slots = [np.array([-4.5 + 1.55 * i, 2.85, 0]) for i in range(3)]
        for t, p in zip(order, slots):
            chips[t].move_to(p)
        pos = VGroup(*[T(f"pos {i + 1}", 22, DIM).next_to(p, DOWN, buff=0.45) for i, p in enumerate(slots)])
        pos.shift(DOWN * 0.0)
        e1 = M(r"\text{score}(i, j) = \mathbf{q}_i^{\top}\,\mathbf{k}_j", 44).move_to(RIGHT * 3.4 + UP * 1.9)
        e2 = M(r"\mathbf{q}_i = W_q\,x_i \qquad \mathbf{k}_j = W_k\,x_j", 36).next_to(e1, DOWN, buff=0.4)
        self.play(LaggedStart(*[FadeIn(chips[t], shift=0.2 * DOWN) for t in order], lag_ratio=0.2),
                  FadeIn(pos), run_time=1.0)
        self.play(Write(e1), FadeIn(e2, shift=0.1 * UP), run_time=1.2)
        self.say("three words, three positions")
        self.beat()

        # the 3×3 grid: rows = query word, columns = key word
        G = toy.score_grid(order)
        rows = {t: M(rf"\mathbf{{q}}_{{\text{{{t}}}}}", 30) for t in order}
        cols = {t: M(rf"\mathbf{{k}}_{{\text{{{t}}}}}", 30) for t in order}
        cells = {}
        for i, a in enumerate(order):
            rows[a].move_to(cell_pos(i, 0) + LEFT * (CELL * 0.95))
            cols[a].move_to(cell_pos(0, i) + UP * (CELL * 0.8))
            for j, b in enumerate(order):
                box = Square(CELL * 0.94, stroke_color=RULE, stroke_width=1.5,
                             fill_color=GOLD, fill_opacity=0.08 + 0.35 * max(0, G[i, j]))
                num = T(f"{toy.r2(G[i, j]):.2f}", 26, INK)
                cells[(a, b)] = VGroup(box, num.move_to(box)).move_to(cell_pos(i, j))
        self.play(FadeIn(VGroup(*rows.values())), FadeIn(VGroup(*cols.values())), run_time=0.6)
        self.play(LaggedStart(*[FadeIn(cells[(a, b)], scale=0.8) for a in order for b in order],
                              lag_ratio=0.08), run_time=1.6)
        self.say("every word scores every word")
        self.beat()

        # shuffle: the ↔ sat. Positions stay put; words (and their rows/cols) move
        new = toy.SHUFFLED
        idx = {t: new.index(t) for t in new}
        anims = [chips[t].animate(path_arc=PI / 3).move_to(slots[idx[t]]) for t in order]
        anims += [rows[t].animate(path_arc=PI / 3).move_to(cell_pos(idx[t], 0) + LEFT * (CELL * 0.95)) for t in order]
        anims += [cols[t].animate(path_arc=PI / 3).move_to(cell_pos(0, idx[t]) + UP * (CELL * 0.8)) for t in order]
        anims += [cells[(a, b)].animate(path_arc=PI / 3).move_to(cell_pos(idx[a], idx[b])) for a in order for b in order]
        self.play(*anims, run_time=2.0)
        self.say("shuffle: same numbers, just moved", GOLD)
        self.beat()

        hl = SurroundingRectangle(e1, buff=0.15, stroke_color=BAD)
        note = T("no i or j inside", 30, BAD).next_to(hl, DOWN, buff=0.9)
        self.play(ShowCreation(hl), FadeIn(note, shift=0.1 * UP), run_time=0.8)
        self.say("position never enters the score", BAD)
        self.beat()
        self.clear_all()

    # ------------------------------------------------------------ absolute
    def absolute(self):
        P = Plane2(center=LEFT * 4.0 + UP * 0.7, unit=1.6, extent=1.4)
        x, p = toy.ABS_X, toy.ABS_P
        ax = arrow(P.o, P.p(x), C_X, thick=5, buff=0, tip=0.15)
        lx = M(r"x_m", 36).next_to(ax.get_end(), RIGHT, buff=0.1)
        e1 = M(r"x_m", 48).move_to(RIGHT * 2.6 + UP * 2.6)
        self.play(FadeIn(P.grid), GrowArrow(ax), FadeIn(lx), FadeIn(e1), run_time=1.0)
        self.say("a word's vector")
        self.beat()

        ap = arrow(P.p(x), P.p(x + p), C_P, thick=5, buff=0, tip=0.25)
        lp = M(r"p_m", 36, C_P).next_to(ap.get_center(), RIGHT, buff=0.12)
        asum = arrow(P.o, P.p(x + p), C_SUM, thick=5, buff=0, tip=0.15)
        ls = M(r"x_m + p_m", 34, C_SUM).next_to(asum.get_end(), UP, buff=0.1)
        e1b = M(r"x_m \quad\longrightarrow\quad x_m + p_m", 48, t2c={"p_m": C_P}).move_to(e1)
        self.play(GrowArrow(ap), FadeIn(lp), TransformMatchingTex(e1, e1b), run_time=1.0)
        self.play(GrowArrow(asum), FadeIn(ls), run_time=0.8)
        self.say("add a position vector", C_P)
        self.beat()

        t2c = {"p_m": C_P, "p_n": C_P}
        e2 = M(r"\text{score} = (x_m + p_m)^{\top} A\, (x_n + p_n)", 40, t2c=t2c).next_to(e1b, DOWN, buff=0.55)
        e3 = M(r"= x_m^{\top}A\,x_n \ +\ x_m^{\top}A\,p_n \ +\ p_m^{\top}A\,x_n \ +\ p_m^{\top}A\,p_n",
               36, t2c=t2c).next_to(e2, DOWN, buff=0.45)
        e3.align_to(e2, LEFT)
        if e3.get_right()[0] > SAFE_X:
            e3.shift(LEFT * (e3.get_right()[0] - SAFE_X + 0.1))
        self.play(FadeIn(e2, shift=0.1 * DOWN), run_time=0.8)
        self.play(TransformMatchingShapes(e2.copy(), e3), run_time=1.4)
        self.say("expand the score")
        self.beat()

        parts = [e3[r"x_m^{\top}A\,x_n"], e3[r"x_m^{\top}A\,p_n"], e3[r"p_m^{\top}A\,x_n"], e3[r"p_m^{\top}A\,p_n"]]
        labs = ["content", "mixed", "mixed", "position"]
        cols = [INK, BAD, BAD, C_P]
        braces = VGroup()
        for part, lab, col in zip(parts, labs, cols):
            b = Brace(part, DOWN, buff=0.1).set_color(col)
            braces.add(VGroup(b, T(lab, 24, col).next_to(b, DOWN, buff=0.08)))
        self.play(LaggedStartMap(FadeIn, braces, lag_ratio=0.2), run_time=1.2)
        self.say("position tangled with content", BAD)
        self.beat()

        goal = M(r"\langle f(\mathbf{q}, m),\ f(\mathbf{k}, n) \rangle = g(\mathbf{q}, \mathbf{k}, m-n)", 40)
        goal.move_to(RIGHT * 3.0 + DOWN * 1.75)
        if goal.get_right()[0] > SAFE_X:
            goal.shift(LEFT * (goal.get_right()[0] - SAFE_X + 0.1))
        box = SurroundingRectangle(goal, buff=0.18, stroke_color=C_OFF)
        self.play(FadeIn(goal, shift=0.1 * UP), ShowCreation(box), run_time=1.0)
        self.say("want: positions only as m − n", C_OFF)
        self.beat()

        # hint: something that moves a vector but keeps its length → rotation
        self.play(FadeOut(VGroup(ap, lp, asum, ls, lx)), run_time=0.5)
        trail = VGroup()
        for i in range(1, 4):
            g = ax.copy().set_fill(opacity=0.25)
            trail.add(g)
            self.add(g)
            self.play(Rotate(ax, PI / 6, about_point=P.o), run_time=0.6)
        self.say("rotation: moves it, keeps its length", C_R)
        self.beat()
        self.clear_all()


split_sections(L1_Order, globals())
