"""S07 - One sentence, every shape: follow one sentence through the augmented graph, tensor by tensor."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

IDS = FACTS["fox_ids"]
TOKS = FACTS["fox_tokens"]
NORM = FACTS["pooled_norm"]
CELL_W, CELL_H = 1.4, 0.7
ROW_Y = -0.3          # ids row
GRID_X, GRID_Y = 0.9, -0.75
STRIP_Y = GRID_Y


def shape_label(text, color=ROW, **kw):
    return Mono(text, 24, color, **kw)


def make_bracket(m, pad=0.16, color=GRAPH):
    l, r, t, bt = m.get_left()[0] - pad, m.get_right()[0] + pad, m.get_top()[1] + 0.08, m.get_bottom()[1] - 0.08
    ear = 0.14
    left = VMobject(stroke_color=color, stroke_width=5).set_points_as_corners(
        [[l + ear, t, 0], [l, t, 0], [l, bt, 0], [l + ear, bt, 0]])
    right = VMobject(stroke_color=color, stroke_width=5).set_points_as_corners(
        [[r - ear, t, 0], [r, t, 0], [r, bt, 0], [r - ear, bt, 0]])
    return VGroup(left, right)


class S07_Shapes(NarratedScene):
    def construct(self):
        chain = GraphChain().move_to([0, 2.7, 0])
        chain.set_z_index(1)

        def cursor_for(key):
            return SurroundingRectangle(chain.node(key).box, buff=0.1, color=HILITE, stroke_width=5,
                                        corner_radius=0.16).set_z_index(5)

        # ---- ids row pieces (built up-front, shown later)
        gap = 0.1
        cells = VGroup(*[Rectangle(width=CELL_W, height=CELL_H, stroke_color=ROW, stroke_width=3,
                                   fill_color=ROW, fill_opacity=0.1) for _ in range(6)])
        cells.arrange(RIGHT, buff=gap).move_to([0, ROW_Y, 0])
        qs = VGroup(*[Mono("?", 30, MUTED).move_to(c) for c in cells]).set_z_index(3)
        nums = VGroup(*[Mono(str(i), 24, INK).move_to(c) for i, c in zip(IDS, cells)]).set_z_index(3)
        toks = VGroup(*[Mono(t, 22, DOC if t.startswith("[") else INK).next_to(c, UP, buff=0.12)
                        for t, c in zip(TOKS, cells)])

        lbl_sym = shape_label("int64[batch_size, sequence_length]",
                              t2c={"batch_size": GRAPH, "sequence_length": GRAPH})
        lbl_sym.move_to([0, ROW_Y - 0.9, 0])

        # ============ b01
        with self.beat("b01") as b:
            b.play(FadeIn(chain, shift=DOWN * 0.2), run_time=1.2)
            b.wait(b.until_word("shape"))
            b.play(LaggedStart(*[AnimationGroup(FadeIn(c, scale=0.9), FadeIn(q)) for c, q in zip(cells, qs)],
                               lag_ratio=0.15), run_time=1.3)
            b.wait(b.until_word("symbolic"))
            self.play(LaggedStart(*[Indicate(q, color=HILITE) for q in qs], lag_ratio=0.1), run_time=1.0)
            b.wait(b.until_word("inputs"))
            cursor = cursor_for("core")
            self.play(Create(cursor), run_time=0.7)
            b.wait_until("sym")
            b.play(FadeIn(lbl_sym, shift=UP * 0.2), run_time=0.8)
            b.wait(b.until_word("names"))
            self.play(Indicate(lbl_sym, color=GRAPH, scale_factor=1.1), run_time=0.9)

        # ============ b02
        string = Mono("'The quick brown fox'", 24, INK).move_to([-3.6, 0.85, 0]).set_z_index(3)
        lbl6 = shape_label("int64[6]").move_to([0, ROW_Y - 0.9, 0])
        with self.beat("b02") as b:
            self.play(Transform(cursor, cursor_for("tok")), run_time=0.8)
            b.wait(b.until_word("The"))
            self.play(FadeIn(string, shift=RIGHT * 0.8), run_time=0.7)
            b.wait_until("ids")
            self.play(FadeOut(string, shift=UP * 0.3), FadeOut(qs), FadeOut(lbl_sym), run_time=0.3)
            self.play(
                LaggedStart(*[Write(n) for n in nums], lag_ratio=0.1),
                LaggedStart(*[FadeIn(t, shift=DOWN * 0.15) for t in toks], lag_ratio=0.1),
                FadeIn(lbl6, shift=UP * 0.2),
                run_time=0.9,
            )
            b.wait(b.until_word("one", 3) if False else max(0, b.at_word("one", 2) - b.elapsed()))
            self.play(Indicate(nums[0], color=HILITE), cells[0].animate.set_stroke(HILITE), run_time=0.9)
            b.wait(max(0, b.at_word("two") - b.elapsed() - 0.1))
            self.play(Indicate(nums[5], color=HILITE), cells[5].animate.set_stroke(HILITE), run_time=0.9)

        # ============ b03
        grid = TensorGrid(6, 24, cell=0.3, gap=0.05, color=ROW, seed=7).move_to([GRID_X, GRID_Y, 0])
        grid.set_z_index(1)
        row_labels = VGroup(*[
            Mono(t, 20, DOC if t.startswith("[") else INK).move_to(
                [grid.get_left()[0] - 0.3 - 0.0, grid.row(r)[0].get_center()[1], 0], aligned_edge=RIGHT)
            for r, t in enumerate(TOKS)])
        for t in row_labels:
            t.move_to([grid.get_left()[0] - 0.3 - t.width / 2, t.get_center()[1], 0])
        lbl1x6 = shape_label("int64[1, 6]").move_to(lbl6)
        lbl3d = shape_label("float32[1, 6, 384]").move_to([GRID_X, GRID_Y - 1.45, 0])
        with self.beat("b03") as b:
            b.wait(b.until_word("flat"))
            self.play(Indicate(lbl6, color=HILITE), run_time=0.9)
            b.wait_until("unsq")
            br = make_bracket(cells, pad=0.2)
            self.play(Transform(cursor, cursor_for("unsq")), Create(br), run_time=0.9)
            self.play(FadeOut(lbl6, shift=DOWN * 0.15), run_time=0.3)
            self.play(FadeIn(lbl1x6, shift=UP * 0.15), run_time=0.4)
            b.wait(b.until_word("one"))
            self.play(Indicate(lbl1x6, color=HILITE), run_time=0.8)
            b.wait_until("hidden")
            self.play(
                Transform(cursor, cursor_for("core")),
                FadeOut(cells), FadeOut(nums), FadeOut(lbl1x6),
                *[toks[r].animate.move_to(row_labels[r], aligned_edge=RIGHT) for r in range(6)],
                LaggedStart(*[FadeIn(grid.row(r), shift=UP * 0.4) for r in range(6)], lag_ratio=0.08),
                Transform(br, make_bracket(grid, pad=0.18)),
                run_time=0.8,
            )
            # swap token objects for the row labels' exact style
            self.play(FadeIn(lbl3d, shift=UP * 0.2), run_time=0.5)
            b.wait(b.until_word("row"))
            self.play(LaggedStart(*[Indicate(t, color=HILITE) for t in toks], lag_ratio=0.1), run_time=1.0)

        # ============ b04
        strip = TensorGrid(1, 24, cell=0.3, gap=0.05, color=ROW, seed=11).move_to([GRID_X, STRIP_Y, 0])
        strip.set_z_index(1)
        lbl_pool = shape_label("float32[1, 384]").move_to([GRID_X, STRIP_Y - 0.85, 0])
        axis_x = grid.get_right()[0] + 0.35
        axis = DoubleArrow([axis_x, grid.get_top()[1], 0], [axis_x, grid.get_bottom()[1], 0], buff=0,
                           color=GRAPH, stroke_width=4, tip_length=0.2)
        axis_t = T("token axis", 22, GRAPH).rotate(-90 * DEGREES).next_to(axis, RIGHT, buff=0.12)
        axis_g = VGroup(axis, axis_t)
        cap = T("no padding: mask is all ones", 24, MUTED).move_to([GRID_X, STRIP_Y - 1.45, 0])
        meter_lab = Tx(r"\lVert v \rVert =", size=36, color=INK)
        vt = ValueTracker(0.0)
        meter_num = DecimalNumber(0.0, num_decimal_places=4, color=ROW, font_size=36)
        phase = [False]

        def upd_meter(m):
            v = vt.get_value()
            f = min(1.0, max(0.0, (v - 1.0) / (NORM - 1.0))) if phase[0] else 1.0
            m.set_value(v).set_color(interpolate_color(ManimColor(PROJ), ManimColor(ROW), min(1.0, f * 4))
                                     ).next_to(meter_lab, RIGHT, buff=0.2)
        meter_num.add_updater(upd_meter)
        meter = VGroup(meter_lab, meter_num).arrange(RIGHT, buff=0.2).move_to([GRID_X, STRIP_Y - 1.5, 0])
        meter_num.next_to(meter_lab, RIGHT, buff=0.2)
        base = [c.get_fill_opacity() for c in strip.cells]
        with self.beat("b04") as b:
            self.play(Create(axis), FadeIn(axis_t, shift=LEFT * 0.2), run_time=1.0)
            self.play(Indicate(axis_t, color=HILITE), run_time=0.8)
            b.play(Transform(cursor, cursor_for("pool")), until="pool")
            centre = grid.get_center()
            self.play(
                FadeOut(axis_g),
                FadeOut(toks, shift=LEFT * 0.3),
                LaggedStart(*[grid.row(r).animate.move_to(centre) for r in range(6)], lag_ratio=0.0),
                FadeOut(lbl3d),
                run_time=1.0,
            )
            self.play(FadeOut(grid), FadeIn(strip), Transform(br, make_bracket(strip, pad=0.18)), run_time=0.5)
            b.wait(max(0, b.at_word("eighty-four") - b.elapsed()))
            self.play(FadeIn(lbl_pool, shift=UP * 0.2), run_time=0.5)
            b.wait(b.until_word("padding"))
            self.play(FadeIn(cap, shift=UP * 0.15), run_time=0.6)
            b.wait(b.until_word("average", 2) - 0.2 if b.until_word("average", 2) > 0.2 else 0)
            self.play(FadeOut(cap), run_time=0.4)
            b.wait(b.until_word("vector's"))
            self.add(meter)
            self.play(FadeIn(meter_lab, shift=UP * 0.15), FadeIn(meter_num, shift=UP * 0.15), run_time=0.5)
            b.wait_until("len")
            b.play(vt.animate.set_value(NORM), run_time=max(0.5, b.remaining() - 0.1))

        # ============ b05
        def dim(m):
            f = (vt.get_value() - 1.0) / (NORM - 1.0)
            for c, o in zip(strip.cells, base):
                c.set_fill(opacity=o * (0.3 + 0.7 * f))
        lbl_final = Mono("embedding  float32[384]", 24, PROJ).move_to(lbl_pool)
        vals = "  ".join(f"{v:.4f}" for v in FACTS["fox_first5"][:3]) + " ..."
        vals_t = Mono(vals, 24, PROJ).move_to([GRID_X, STRIP_Y - 1.5, 0])
        with self.beat("b05", tail=0.2) as b:
            b.play(Transform(cursor, cursor_for("l2")), until="unit")
            strip.add_updater(dim)
            phase[0] = True
            b.play(vt.animate.set_value(1.0), run_time=1.3)
            strip.remove_updater(dim)
            b.wait(b.until_word("squeeze") - 0.2 if b.until_word("squeeze") > 0.2 else 0)
            self.play(Transform(cursor, cursor_for("sq")), run_time=0.7)
            b.wait(b.until_word("axis,"))
            self.play(FadeOut(br), FadeOut(meter), run_time=0.7)
            b.wait_until("final")
            self.play(FadeOut(lbl_pool, shift=DOWN * 0.15), run_time=0.25)
            self.play(FadeIn(lbl_final, shift=UP * 0.15), Transform(strip, TensorGrid(1, 24, cell=0.3, gap=0.05, color=PROJ, seed=11).move_to(strip)), run_time=0.6)
            self.play(FadeIn(vals_t, shift=UP * 0.15), run_time=0.6)
        meter_num.clear_updaters()
        self.play(FadeOut(*self.mobjects), run_time=0.8)
