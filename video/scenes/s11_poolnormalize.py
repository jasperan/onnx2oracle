"""S11_PoolNormalize - Stage 6: clear outputs, pool (mean / CLS), L2 normalize, squeeze, serialize."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403


def hold(b, t):
    """Wait until t seconds after the beat start (no-op if already past)."""
    d = t - b.elapsed()
    if d > 0.05:
        b.wait(d)


def tint(m, a):
    """Copy of m with every stroke/fill opacity scaled by a (for Transform-based dimming/lighting)."""
    c = m.copy()
    for sm in c.family_members_with_points():
        sm.set_stroke(opacity=sm.get_stroke_opacity() * a)
        sm.set_fill(opacity=sm.get_fill_opacity() * a)
    return c


def arrow(a, b_, color=MUTED, w=3):
    return Arrow(a, b_, buff=0.05, stroke_width=w, max_tip_length_to_length_ratio=0.35, color=color)


def mono(s, color=PROJ, size=20):
    return Mono(s, size, color)


def strip_part_filter(strip):
    """Predicate: is mobject m (possibly a regrouped container) made only of StageStrip parts?"""
    ids = {id(x) for x in strip.get_family()}

    def f(m):
        leaves = m.family_members_with_points()
        return id(m) in ids or (len(leaves) > 0 and all(id(x) in ids for x in leaves))
    return f


class S11_PoolNormalize(NarratedScene):
    def construct(self):
        FS = 24
        R1, R2 = 0.05, -2.2          # row y-coordinates
        P = lambda x, y: np.array([x, y, 0.0])  # noqa: E731

        # ------------------------------------------------------------ nodes (full-strength versions)
        core = NodeBox("core", DOC, FS, height=1.5, min_width=1.5).move_to(P(-5.4, R1))
        rm = NodeBox("ReduceMean", PROJ, FS).move_to(P(-3.1, R1))
        pow_f = NodeBox("Pow", PROJ, FS).move_to(P(-0.9, R1))
        rs_f = NodeBox("ReduceSum", PROJ, FS).move_to(P(1.5, R1))
        sqrt_f = NodeBox("Sqrt", PROJ, FS).move_to(P(3.9, R1))
        max_f = NodeBox("Max", PROJ, FS).move_to(P(3.9, R2))
        div_f = NodeBox("Div", PROJ, FS).move_to(P(1.6, R2))
        sq = NodeBox("Squeeze", PROJ, FS).move_to(P(-0.7, R2))
        # dimmed live versions of the five L2 nodes (Transform(dim, full) lights them)
        pow_n, rs_n, sqrt_n, max_n, div_n = [tint(n, 0.3) for n in (pow_f, rs_f, sqrt_f, max_f, div_f)]

        a_core_rm = arrow(core.port_out, rm.port_in)
        a_rm_pow = arrow(rm.port_out, pow_f.port_in)
        a_pow_rs = arrow(pow_f.port_out, rs_f.port_in)
        a_rs_sqrt = arrow(rs_f.port_out, sqrt_f.port_in)
        a_sqrt_max = arrow(sqrt_f.box.get_bottom(), max_f.box.get_top())
        a_max_div = arrow(max_f.box.get_left(), div_f.box.get_right())
        a_div_sq = arrow(div_f.box.get_left(), sq.box.get_right())

        # tags
        axes_t = mono("axes=[1]", ROW).next_to(rm, UP, buff=0.12)
        pooled_t = VGroup(mono("pooled", PROJ), mono("[1, 384]", ROW)).arrange(RIGHT, buff=0.2)
        pooled_t.move_to(P(-3.1, R1 - 0.62))
        squared_t = mono("squared").move_to(P(-0.9, R1 - 0.62))
        sumsq_t = mono("sum_sq").move_to(P(1.5, R1 - 0.62))
        l2norm_t = mono("l2_norm").next_to(a_sqrt_max, RIGHT, buff=0.15).set_y(R1 - 0.82)
        l2norm_t.align_to(P(4.05, 0), LEFT)
        l2safe_t = mono("l2_safe").move_to(P(3.9 + 0.75 + 0.15 + 0.58, R2))
        eps_t = Tx(r"\epsilon = 10^{-12}", size=28, color=ROW).move_to(P(3.9, R2 - 0.68))
        emb2d_t = mono("emb_2d").move_to(P(1.6, R2 - 0.68))
        # the arc: Div's second input comes back from "pooled"
        arc_path = VMobject(stroke_color=GRAPH, stroke_width=4).set_points_as_corners(
            [P(-3.1, R1 - 0.85), P(-3.1, -1.3), P(1.6, -1.3), P(1.6, R2 + 0.55)])
        arc_tip = Arrow(P(1.6, R2 + 0.8), P(1.6, R2 + 0.33), buff=0, stroke_width=4, color=GRAPH,
                        max_tip_length_to_length_ratio=0.5)

        strip = StageStrip(active=5)
        isstrip = strip_part_filter(strip)

        # ============================================================ b01
        out_arrow = arrow(core.port_out, P(-3.95, R1), DOC)
        ring = Circle(radius=0.14, stroke_color=HILITE, stroke_width=4).move_to(P(-3.85, R1))
        out_lbl = mono("graph.output", HILITE).next_to(ring, UP, buff=0.3).align_to(P(-4.5, 0), LEFT)
        core_tag = mono("core_last_hidden_state", DOC).move_to(P(-6.1 + 1.82, R1 - 1.1))
        cross = cross_mark(0.4)
        cross.move_to(ring)
        mean_cap = T("mean pooling", 30, PROJ).move_to(rm)

        with self.beat("b01") as b:
            b.play(FadeIn(strip), run_time=0.3)
            self.play(strip.activate(6, run_time=0.6))
            b.play(FadeIn(core, shift=RIGHT * 0.3), run_time=0.5)
            b.play(Create(out_arrow), FadeIn(ring, scale=1.5), FadeIn(out_lbl, shift=DOWN * 0.1),
                   FadeIn(core_tag, shift=UP * 0.1), run_time=0.7)
            b.wait_until("clear")
            b.play(Create(cross), run_time=0.4)
            b.play(FadeOut(ring), FadeOut(cross), FadeOut(out_lbl), FadeOut(core_tag), FadeOut(out_arrow),
                   run_time=0.5)
            hold(b, b.at_word("outputs"))
            b.play(Indicate(core.label, color=HILITE), run_time=0.7)
            hold(b, b.at_word("For") - 0.05)
            b.play(FadeIn(mean_cap, shift=UP * 0.15), run_time=0.5)
            b.wait_until("mean")
            b.play(FadeOut(mean_cap), FadeIn(rm, scale=0.9), Create(a_core_rm), run_time=0.5)
            hold(b, b.at_word("averages"))
            b.play(FadeIn(axes_t, shift=DOWN * 0.1), run_time=0.5)
            hold(b, b.at_word("hidden"))
            b.play(FadeIn(pooled_t, shift=UP * 0.15), run_time=0.6)
            hold(b, b.at_word("axis") - 0.05)
            b.play(Indicate(axes_t, color=HILITE), run_time=0.7)

        # ============================================================ b02
        BY = 1.65
        cls_cap = T("CLS pooling", 30, PROJ).move_to(P(-0.9, BY))
        bge_cap = mono("bge-small-en-v1.5", ROW).move_to(P(-0.9, BY - 0.5))
        grid = TensorGrid(6, 7, cell=0.2, gap=0.03, color=ROW, seed=3).move_to(P(-5.3, BY))
        gather = NodeBox("Gather", PROJ, FS).move_to(P(-3.0, BY))
        squeeze_b = NodeBox("Squeeze", PROJ, FS).move_to(P(-0.9, BY))
        vec_pos = P(1.3, BY)
        g_tag = mono("axis=1, [0]", ROW).next_to(gather, UP, buff=0.1)
        a_g_in = arrow(P(-4.45, BY), gather.port_in)
        a_g_sq = arrow(gather.port_out, squeeze_b.port_in)
        a_sq_vec = arrow(squeeze_b.port_out, P(0.45, BY))
        cls_lbl = mono("cls  (bge-small-en-v1.5)", PROJ).move_to(P(2.3 + 1.97, BY))
        row0 = grid.row(0)
        row0_rect = SurroundingRectangle(row0, color=HILITE, buff=0.05, stroke_width=3)
        vec = row0.copy().arrange(RIGHT, buff=0.03).move_to(vec_pos)
        vec.set_color(PROJ)

        with self.beat("b02") as b:
            b.play(FadeIn(cls_cap, shift=UP * 0.15), run_time=0.6)
            hold(b, b.at_word("BGE") - 0.1)
            b.play(FadeIn(bge_cap, shift=UP * 0.15), run_time=0.5)
            b.wait_until("gather")
            b.play(FadeOut(cls_cap), FadeOut(bge_cap), FadeIn(grid, shift=DOWN * 0.15),
                   FadeIn(gather, shift=RIGHT * 0.2), Create(a_g_in), run_time=0.6)
            hold(b, b.at_word("index") - 0.05)
            b.play(FadeIn(g_tag, shift=DOWN * 0.1), run_time=0.5)
            hold(b, b.at_word("zero") - 0.05)
            b.play(Create(row0_rect), run_time=0.4)
            b.play(row0.animate.shift(UP * 0.12), row0_rect.animate.shift(UP * 0.12), run_time=0.4)
            hold(b, b.at_word("then") - 0.05)
            b.play(FadeIn(squeeze_b, shift=RIGHT * 0.2), Create(a_g_sq), run_time=0.5)
            hold(b, b.at_word("Just") - 0.05)
            b.play(Create(a_sq_vec), TransformFromCopy(row0, vec), run_time=0.8)
            hold(b, b.at_word("first") - 0.05)
            b.play(FadeIn(cls_lbl, shift=LEFT * 0.15), run_time=0.5)
            b.wait(max(0.0, b.remaining() - 0.55))
            branch = [grid, row0_rect, gather, squeeze_b, g_tag, a_g_in, a_g_sq, a_sq_vec, vec, cls_lbl]
            b.play(*[Transform(m, tint(m, 0.3)) for m in branch], run_time=0.5)

        # ============================================================ b03
        norm_cap = T("L2 normalization", 30, PROJ).move_to(P(2.4, 0.85))
        l2_arrows = [a_rm_pow, a_pow_rs, a_rs_sqrt, a_sqrt_max, a_max_div]
        with self.beat("b03") as b:
            b.play(FadeIn(norm_cap, shift=UP * 0.15), run_time=0.6)
            b.wait_until("five")
            b.play(LaggedStart(*[FadeIn(n) for n in (pow_n, rs_n, sqrt_n, max_n, div_n)],
                               *[Create(a) for a in l2_arrows], lag_ratio=0.12), run_time=1.0)
            hold(b, b.at_word("Pow"))
            b.play(Transform(pow_n, pow_f), FadeIn(squared_t, shift=DOWN * 0.1), run_time=0.5)
            hold(b, b.at_word("reduce"))
            b.play(Transform(rs_n, rs_f), FadeIn(sumsq_t, shift=DOWN * 0.1), run_time=0.5)
            hold(b, b.at_word("square"))
            b.play(Transform(sqrt_n, sqrt_f), FadeIn(l2norm_t, shift=LEFT * 0.1), run_time=0.5)
            b.wait_until("max")
            b.play(Transform(max_n, max_f), FadeIn(l2safe_t, shift=LEFT * 0.1), run_time=0.5)
            hold(b, b.at_word("ten") - 0.1)
            b.play(FadeIn(eps_t, shift=UP * 0.1), run_time=0.6)
            hold(b, b.at_word("all-zero"))
            b.play(Indicate(eps_t, color=HILITE), run_time=0.8)
            hold(b, b.at_word("divide") - 0.1)
            b.play(Indicate(eps_t, color=HILITE), run_time=0.8)
            b.wait_until("div")
            b.play(Transform(div_n, div_f), FadeIn(emb2d_t, shift=DOWN * 0.1), run_time=0.4)
            b.play(Create(arc_path), Indicate(pooled_t, color=HILITE), run_time=0.7)
            b.play(FadeIn(arc_tip), run_time=0.2)

        # ============================================================ b04
        port = Circle(radius=0.13, stroke_color=PROJ, stroke_width=4, fill_color=PROJ, fill_opacity=0.3)
        port.move_to(P(-2.55, R2))
        port_ring = Circle(radius=0.26, stroke_color=HILITE, stroke_width=3).move_to(port)
        a_sq_port = arrow(sq.port_in, port.get_right() + RIGHT * 0.02)
        emb_t = VGroup(mono("embedding", PROJ, 22), mono("float32[384]", ROW, 22)).arrange(DOWN, buff=0.1)
        emb_t.next_to(port, LEFT, buff=0.3)
        shape_note = VGroup(mono("[1, 384]", ROW), Tx(r"\to", size=30), mono("[384]", ROW)).arrange(RIGHT, buff=0.2)
        shape_note.move_to(P(-0.7, R2 - 0.72))
        bs_old = mono("batch_size", HOT).move_to(P(-4.6, -1.5))
        bs_chip_t = VGroup(mono("batch_size", ROW), Tx(r"\to", size=30), mono("1", PROJ)).arrange(RIGHT, buff=0.2)
        bs_chip_t.move_to(P(-4.6, -1.5))
        bs_box = SurroundingRectangle(bs_chip_t, color=PROJ, buff=0.15, corner_radius=0.2, stroke_width=2.5)
        bs_chip = VGroup(bs_chip_t, bs_box)

        chain = GraphChain().move_to(P(0, 0.1))
        parts = list(chain.submobjects)
        icon = file_icon("ALL_MINILM_L6_V2.onnx", ROW, width=1.6, font_size=26).move_to(P(0, 0.7))
        tracker = ValueTracker(0)
        bytes_lbl = T("bytes", 44, INK)
        num = DecimalNumber(0, num_decimal_places=0, font_size=64, color=ROW)

        def pos_num(m):
            m.set_value(tracker.get_value())
            grp = VGroup(m, bytes_lbl).arrange(RIGHT, buff=0.3, aligned_edge=DOWN)
            grp.move_to(P(0, -1.9))
        num.add_updater(pos_num)

        with self.beat("b04", tail=1.0) as b:
            b.play(FadeIn(sq, shift=LEFT * 0.2), Create(a_div_sq), run_time=0.6)
            hold(b, b.at_word("batch") - 0.05)
            b.play(FadeIn(shape_note, shift=UP * 0.1), run_time=0.6)
            b.wait_until("emb")
            b.play(Create(a_sq_port), FadeIn(port, scale=1.5), FadeIn(emb_t, shift=RIGHT * 0.15), run_time=0.6)
            b.play(Create(port_ring), run_time=0.4)
            hold(b, b.at_word("leftover"))
            b.play(FadeIn(bs_old, shift=UP * 0.1), run_time=0.5)
            hold(b, b.at_word("pinned") - 0.05)
            b.play(FadeOut(bs_old), run_time=0.2)
            b.play(FadeIn(bs_chip, shift=UP * 0.1), run_time=0.5)
            b.wait_until("ser")
            old = [m for m in self.mobjects if not isstrip(m)]
            b.play(FadeOut(*old), run_time=0.3)
            b.play(LaggedStart(*[FadeIn(p) for p in parts], lag_ratio=0.2), run_time=0.7)
            hold(b, b.at_word("serialized") + 0.3)
            b.play(FadeOut(*parts, target_position=icon.get_center(), scale=0.2), FadeIn(icon, scale=0.6),
                   run_time=0.8)
            hold(b, 11.9)
            self.add(num, bytes_lbl)
            b.play(tracker.animate.set_value(90714721), run_time=1.6, rate_func=smooth)
            b.wait(b.remaining() + 0.6)
            b.play(FadeOut(*[m for m in self.mobjects]), run_time=0.4)
