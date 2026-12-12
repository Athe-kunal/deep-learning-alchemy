"""The persistent 2-D picture: a plane with q and k as arrows, the angle between them, a live score.

Rotations are driven by two ValueTrackers (radians applied to q and to k), so any equation step
can move the arrows with `plane.turn(q=..., k=...)` while the score readout follows live.
"""
from style import *  # noqa: F401,F403
import toy


def wrap(a):
    """Angle into (−π, π]."""
    return float((a + np.pi) % (2 * np.pi) - np.pi)


class Plane2:
    def __init__(self, center=LEFT * 3.55 + UP * 0.35, unit=1.35, extent=1.65, q=toy.Q, k=toy.K,
                 label_size=40, arc_r=0.55, thick=5.0, deg_size=28):
        self.o = np.array(center, float)
        self.arc_r = arc_r
        self.unit = unit
        self.q0, self.k0 = np.array(q, float), np.array(k, float)
        self.qa, self.ka = ValueTracker(0.0), ValueTracker(0.0)   # rotation applied to q / to k

        e = extent * unit
        grid = VGroup()
        for t in np.arange(-extent, extent + 1e-6, 0.5):
            c = RULE if abs(t) > 1e-6 else DIM
            w = 1 if abs(t) > 1e-6 else 2
            grid.add(Line(self.p((t, -extent)), self.p((t, extent)), stroke_color=c, stroke_width=w))
            grid.add(Line(self.p((-extent, t)), self.p((extent, t)), stroke_color=c, stroke_width=w))
        circle_q = Circle(radius=np.linalg.norm(self.q0) * unit, stroke_color=C_Q, stroke_width=1.5) \
            .move_to(self.o).set_stroke(opacity=0.3)
        self.grid = VGroup(grid, circle_q)
        self.box = Rectangle(width=2 * e, height=2 * e).move_to(self.o)

        self.q_arrow = always_redraw(lambda: arrow(self.o, self.p(self.q()), C_Q, thick=thick, buff=0, tip=0.18))
        self.k_arrow = always_redraw(lambda: arrow(self.o, self.p(self.k()), C_K, thick=thick, buff=0, tip=0.18))
        self.q_label = M(r"\mathbf{q}", label_size)
        self.k_label = M(r"\mathbf{k}", label_size)
        self.q_label.add_updater(lambda l: l.move_to(self._label_pos(self.q())))
        self.k_label.add_updater(lambda l: l.move_to(self._label_pos(self.k())))

        self.arc = always_redraw(self._arc)
        # "101°": DecimalNumber's unit= draws ° huge, so the ° is a separate glyph that follows it
        dnum = DecimalNumber(0, num_decimal_places=0, font_size=deg_size, color=C_OFF)
        sym = T("°", deg_size, C_OFF)
        self.deg = VGroup(dnum, sym)

        def upd(g):
            dnum.set_value(round(abs(np.degrees(self.gap()))))
            sym.next_to(dnum, RIGHT, buff=0.02).align_to(dnum, UP)
            g.move_to(self._deg_pos())
        self.deg.add_updater(upd)
        upd(self.deg)

        lab = T("score =", 32, SOFT)
        num = DecimalNumber(0, num_decimal_places=2, font_size=38)
        lab.move_to(self.o + DOWN * (e + 0.5) + LEFT * 0.5)
        place = lambda d: d.next_to(lab, RIGHT, buff=0.2).align_to(lab, DOWN)
        num.add_updater(lambda d: place(d.set_value(toy.r2(self.score()))))
        place(num)
        self.score_label, self.score_num = lab, num

    # ------------------------------------------------------------ geometry
    def p(self, v):
        return self.o + self.unit * np.array([v[0], v[1], 0.0])

    def q(self):
        return toy.rot(self.qa.get_value()) @ self.q0

    def k(self):
        return toy.rot(self.ka.get_value()) @ self.k0

    def score(self):
        return float(self.q() @ self.k())

    def gap(self):
        """Signed angle from k to q."""
        return wrap(toy.angle(self.q()) - toy.angle(self.k()))

    def _label_pos(self, v):
        u = v / np.linalg.norm(v)
        return self.p(v) + 0.32 * np.array([u[0], u[1], 0])

    def _arc(self):
        g = self.gap()
        if abs(g) < 1e-3:
            g = 1e-3
        return Arc(start_angle=toy.angle(self.k()), angle=g, radius=self.arc_r, arc_center=self.o,
                   stroke_color=C_OFF, stroke_width=5)

    def _deg_pos(self):
        mid = toy.angle(self.k()) + self.gap() / 2
        return self.o + (self.arc_r + 0.43) * np.array([np.cos(mid), np.sin(mid), 0])

    # ------------------------------------------------------------ pieces
    def arrows(self):
        return [self.q_arrow, self.k_arrow, self.q_label, self.k_label]

    def angle_marks(self):
        return [self.arc, self.deg]

    def live(self):
        return self.arrows() + self.angle_marks() + [self.score_label, self.score_num]

    def ghost(self, which="q", opacity=0.3):
        v = self.q() if which == "q" else self.k()
        col = C_Q if which == "q" else C_K
        return arrow(self.o, self.p(v), col, thick=4, buff=0, tip=0.18).set_fill(opacity=opacity)

    def turn(self, q=None, k=None):
        """Animations that rotate q / k to the given total applied angle (radians)."""
        out = []
        if q is not None:
            out.append(self.qa.animate.set_value(q))
        if k is not None:
            out.append(self.ka.animate.set_value(k))
        return out

    def set(self, q=0.0, k=0.0):
        self.qa.set_value(q)
        self.ka.set_value(k)
        return self


def chip_m(m, n=None):
    """'m = 3   n = 1' position chips (q's and k's colours)."""
    parts = [M(rf"m = {m}", 36, C_Q)]
    if n is not None:
        parts.append(M(rf"n = {n}", 36, C_K))
    return VGroup(*parts).arrange(RIGHT, buff=0.6)


def column(values, color=INK, size=34, nd=2):
    """A column vector of numbers in brackets."""
    return DecimalMatrix(np.array(values, float).reshape(-1, 1), num_decimal_places=nd, decimal_config=dict(font_size=size), v_buff=0.6).set_color(color)


def live_column(getter, color=INK, size=30):
    """[a; b] whose entries follow getter() every frame."""
    col = DecimalMatrix(np.array(getter(), float).reshape(-1, 1), num_decimal_places=2, decimal_config=dict(font_size=size), v_buff=0.55)
    col.set_color(color)
    ents = col.get_entries()

    def upd(c):
        for e, v in zip(ents, getter()):
            e.set_value(toy.r2(v))
    col.add_updater(upd)
    return col
