"""S04_Weights: initializers are 99.85% of the file; the word-embedding table; four bytes -> float32; the 2 GiB limit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

BAR_Y = 0.4
SLIVER_W = 0.14  # illustrative: 139,320 bytes would be 0.018 units wide at true scale


def at(b, t):
    """Hold until t seconds after the beat start (no-op if already past)."""
    b.wait(max(0.0, t - b.elapsed()))


def make_bar():
    bar = FileBar(labels=False)
    bar.move_to([0, BAR_Y, 0])
    bar.caption.next_to(bar, UP, buff=0.3)
    return bar


class S04_Weights(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------ b01
        with self.beat("b01") as b:
            bar = make_bar()
            bar.graph_label.move_to(bar.graph)
            bar_all = VGroup(bar, bar.caption, bar.graph_label)
            b.play(FadeIn(bar_all, shift=UP * 0.2), until="init")
            gl, gr = bar.graph.get_left()[0], bar.graph.get_right()[0]
            h = bar.graph.height
            slab = Rectangle(width=(gr - gl) - SLIVER_W, height=h, stroke_width=0,
                             fill_color=ROW, fill_opacity=0.7).move_to([(gl + gr - SLIVER_W) / 2, BAR_Y, 0])
            slab_lab = T("101 initializers  99.85%", BODY, ROW).move_to([0, BAR_Y - 1.1, 0])
            slab_arrow = Arrow(slab_lab.get_top() + UP * 0.05, [0, BAR_Y - h / 2 - 0.05, 0], buff=0,
                               color=ROW, stroke_width=4, max_tip_length_to_length_ratio=0.3)
            b.play(FadeOut(bar.graph_label), GrowFromEdge(slab, LEFT), run_time=2.0)
            b.play(FadeIn(slab_lab, shift=UP * 0.2), Create(slab_arrow), run_time=0.8)
            b.wait(b.until_word("percent"))
            self.play(Indicate(slab_lab, color=HILITE), run_time=0.9)
            b.wait_until("rest")
            sliver = Rectangle(width=SLIVER_W, height=h, stroke_width=0, fill_color=GRAPH,
                               fill_opacity=1.0).move_to([gr - SLIVER_W / 2, BAR_Y, 0])
            call = VGroup(T("780 nodes + names", BODY, GRAPH), Mono("139,320 bytes", 24, MUTED))
            call.arrange(DOWN, buff=0.12).move_to([4.0, BAR_Y - 1.9, 0])
            call_arrow = Arrow(call.get_top() + UP * 0.05, sliver.get_bottom() + DOWN * 0.04, buff=0,
                               color=GRAPH, stroke_width=4, max_tip_length_to_length_ratio=0.25)
            self.play(FadeIn(sliver), Flash(sliver, color=GRAPH, flash_radius=0.4), run_time=0.7)
            b.play(Create(call_arrow), FadeIn(call, shift=UP * 0.2), run_time=0.8)
            b.wait(b.until_word("kilobytes") + 0.3)
            self.play(Indicate(call[0], color=HILITE), run_time=0.9)

        # ------------------------------------------------------------ b02
        with self.beat("b02") as b:
            b.play(FadeOut(VGroup(bar, bar.caption, slab, slab_lab, slab_arrow, sliver, call, call_arrow)),
                   run_time=0.6)
            title = Mono("embeddings.word_embeddings.weight", 26, DOC).move_to([0, 3.15, 0])
            grid = TensorGrid(16, 12, cell=0.2, gap=0.03, seed=4).move_to([0, -0.15, 0])
            b.play(Write(title), run_time=1.2)
            b.play(LaggedStart(*[FadeIn(r) for r in [grid.row(i) for i in range(16)]], lag_ratio=0.12),
                   until="dims")
            b.wait_until("dims")
            lbrace = Brace(grid, LEFT, buff=0.15, color=ROW)
            llab = T("30,522 rows", BODY, ROW).next_to(lbrace, LEFT, buff=0.15)
            self.play(GrowFromCenter(lbrace), FadeIn(llab, shift=RIGHT * 0.2), run_time=0.8)
            at(b, b.at_word("by"))
            tbrace = Brace(grid, UP, buff=0.12, color=ROW)
            tlab = T("384 cols", BODY, ROW).next_to(tbrace, UP, buff=0.1)
            self.play(GrowFromCenter(tbrace), FadeIn(tlab, shift=DOWN * 0.2), run_time=0.8)
            at(b, b.at_word("type"))
            chip = Chip("data_type = 1  FLOAT", GRAPH, font_size=26).move_to([4.0, -0.15, 0])
            self.play(FadeIn(chip, shift=LEFT * 0.3), run_time=0.7)

        # ------------------------------------------------------------ b03
        with self.beat("b03") as b:
            formula = Tx(r"30{,}522 \times 384 \times 4 = 46{,}881{,}792", size=BODY).move_to([0, -2.65, 0])
            raw = Mono("raw_data", 26, ROW).move_to([4.0, 1.0, 0])
            b.play(Indicate(chip.label, color=HILITE), run_time=0.8)
            b.wait_until("bytes")
            self.play(Write(formula), FadeIn(raw, shift=DOWN * 0.2), run_time=1.5)
            b.wait_until("offset")
            bar2 = make_bar()
            tgt_l, tgt_r = bar2.x_at(FACTS["emb_offset"]), bar2.x_at(FACTS["emb_offset"] + FACTS["emb_bytes"])
            slab2 = Rectangle(width=tgt_r - tgt_l, height=bar2.graph.height, stroke_color=ROW, stroke_width=2,
                              fill_color=ROW, fill_opacity=0.7).move_to([(tgt_l + tgt_r) / 2, BAR_Y, 0])
            self.play(FadeOut(VGroup(title, lbrace, llab, tbrace, tlab, chip, raw, formula)),
                      FadeIn(bar2), ReplacementTransform(grid, slab2), run_time=1.4)
            tick = Line([tgt_l, BAR_Y - 0.55, 0], [tgt_l, BAR_Y - 1.3, 0], color=HILITE, stroke_width=4)
            off_lab = Mono("offset 138,777", 24, HILITE).next_to(tick, DOWN, buff=0.1).shift(RIGHT * 1.0)
            end_tick = Line([tgt_r, BAR_Y - 0.55, 0], [tgt_r, BAR_Y - 1.3, 0], color=MUTED, stroke_width=3)
            end_lab = Mono("ends 47,020,569", 24, MUTED).next_to(end_tick, DOWN, buff=0.1)
            slab_txt = Mono("46,881,792 bytes", 22, INK).move_to(slab2).set_z_index(3)
            self.play(Create(tick), FadeIn(off_lab, shift=UP * 0.15), run_time=0.7)
            b.play(Create(end_tick), FadeIn(end_lab, shift=UP * 0.15), FadeIn(slab_txt), run_time=0.8)
            self.play(Indicate(off_lab, color=HILITE), run_time=0.8)

        # ------------------------------------------------------------ b04
        with self.beat("b04") as b:
            b.play(FadeOut(VGroup(bar2, slab2, tick, off_lab, end_tick, end_lab, slab_txt)), run_time=0.5)
            hexes = HexRow(FACTS["emb_first_hex"], cell=1.0, gap=0.15, font_size=40)
            hexes.move_to([0, 1.2, 0])
            idx = VGroup(*[Mono(f"[{i}]", 22, MUTED).next_to(hexes.cell(i), DOWN, buff=0.15)
                           for i in range(4)])
            units = [VGroup(hexes.cell(i), idx[i]) for i in range(4)]
            b.play(LaggedStart(*[FadeIn(u, shift=UP * 0.2) for u in units], lag_ratio=0.25), run_time=1.2)
            for i, t in enumerate([1.6, 2.45, 3.06, 3.69]):
                at(b, t)
                self.play(Indicate(hexes.cell(i), color=HILITE), run_time=0.5)
            b.wait_until("little")
            xs = [u.get_center()[0] for u in units]
            self.play(*[u.animate.set_x(xs[3 - i]) for i, u in enumerate(units)], run_time=0.9)
            lit = Mono("little endian: last byte first", 24, MUTED).move_to([0, -0.6, 0])
            self.play(FadeIn(lit, shift=UP * 0.15), run_time=0.5)
            b.wait_until("sign")
            self.play(FadeOut(lit), VGroup(*units).animate.scale(0.75).move_to([0, 2.8, 0]), run_time=0.6)
            hexval = Mono("= 0xBCA3C000", 26, MUTED).move_to([4.1, 2.8, 0])
            fbits = format(int.from_bytes(bytes.fromhex("".join(FACTS["emb_first_hex"])), "little"), "032b")
            assert fbits == "1" + "01111001" + "01000111100000000000000"
            sg = Mono(fbits[0], 34, HOT)
            ex = Mono(fbits[1:9], 34, GRAPH)
            ma = Mono(fbits[9:], 34, ROW)
            bits = VGroup(sg, ex, ma).arrange(RIGHT, buff=0.35).move_to([0, 0.7, 0])
            assert bits.width < 12.0, bits.width
            sg_l = T("sign", LABEL, HOT).next_to(sg, DOWN, buff=0.25)
            ex_l = T("exponent", LABEL, GRAPH).next_to(ex, DOWN, buff=0.25)
            ma_l = T("mantissa", LABEL, ROW).next_to(ma, DOWN, buff=0.25)
            self.play(FadeIn(hexval, shift=LEFT * 0.2), LaggedStart(FadeIn(sg), FadeIn(ex), FadeIn(ma),
                                                                   lag_ratio=0.3), run_time=1.0)
            self.play(FadeIn(sg_l, shift=UP * 0.15), run_time=0.4)
            at(b, b.at_word("exponent"))
            self.play(FadeIn(ex_l, shift=UP * 0.15), Indicate(ex, color=HILITE), run_time=0.6)
            at(b, b.at_word("mantissa"))
            self.play(FadeIn(ma_l, shift=UP * 0.15), Indicate(ma, color=HILITE), run_time=0.6)
            b.wait_until("value")
            val = Tx(r"= -0.019989", size=TITLE, color=ROW).move_to([0, -1.6, 0])
            self.play(Write(val), run_time=1.2)
            b.wait(b.until_word("weight"))
            cap = T("one weight, of one word", BODY, MUTED).move_to([0, -2.7, 0])
            self.play(FadeIn(cap, shift=UP * 0.15), run_time=0.6)

        # ------------------------------------------------------------ b05
        with self.beat("b05") as b:
            b.play(FadeOut(VGroup(*units, hexval, bits, sg_l, ex_l, ma_l, val, cap)), run_time=0.5)
            x0, x1 = -5.3, 5.3
            ay = 0.3
            axis = Line([x0, ay, 0], [x1, ay, 0], color=MUTED, stroke_width=4)
            ticks = VGroup(*[Line([x, ay - 0.12, 0], [x, ay + 0.12, 0], color=MUTED, stroke_width=3)
                             for x in (x0, 0, x1)])
            tlabs = VGroup(Mono("0", 24, MUTED).next_to(ticks[0], DOWN, buff=0.2),
                           Mono("1 GiB", 24, MUTED).next_to(ticks[1], DOWN, buff=0.2),
                           Mono("2 GiB", 24, MUTED).next_to(ticks[2], DOWN, buff=0.2))
            wall = Rectangle(width=0.22, height=1.4, stroke_width=0, fill_color=HOT,
                             fill_opacity=0.9).move_to([x1 + 0.11, ay + 0.5, 0])
            b.play(Create(axis), LaggedStart(*[Create(t) for t in ticks], lag_ratio=0.2),
                   FadeIn(tlabs, lag_ratio=0.2), GrowFromEdge(wall, DOWN), run_time=2.0)
            b.wait_until("limit")
            lim = T("2 GiB protobuf limit", BODY, HOT)
            lim.next_to([x1 + 0.22, ay + 1.3, 0], LEFT, buff=0).shift(UP * 0.25)
            self.play(FadeIn(lim, shift=DOWN * 0.2), run_time=0.5)
            self.play(Indicate(lim, color=HILITE), run_time=0.6)
            mx = x0 + 0.042 * (x1 - x0)
            mark = Rectangle(width=0.1, height=0.5, stroke_width=0, fill_color=ROW,
                             fill_opacity=1).move_to([mx, ay + 0.25, 0])
            mlab = VGroup(T("MiniLM  4.2%", LABEL, ROW), Mono("90.7 MB", 22, ROW))
            mlab.arrange(DOWN, buff=0.1).move_to([mx + 1.2, ay + 1.2, 0])
            mline = Line(mlab.get_bottom() + LEFT * 0.7, mark.get_top(), color=ROW, stroke_width=2)
            self.play(GrowFromEdge(mark, DOWN), FadeIn(mlab, shift=DOWN * 0.15), Create(mline), run_time=0.9)
            b.wait_until("sidecar")
            self.play(FadeOut(VGroup(axis, ticks, tlabs, wall, lim, mark, mlab, mline)), run_time=0.5)
            ic_m = file_icon("model.onnx", DOC).move_to([-4.2, 0.0, 0])
            ic_d = file_icon("model.onnx_data", ROW).move_to([1.0, 1.0, 0])
            ar_d = DashedLine(ic_m.get_right() + RIGHT * 0.15 + UP * 0.2, ic_d.get_left() + LEFT * 0.15,
                              color=ROW, stroke_width=4, dash_length=0.18)
            ar_d.add_tip(tip_length=0.25)
            self.play(FadeIn(ic_m, shift=RIGHT * 0.2), run_time=0.5)
            self.play(Create(ar_d), FadeIn(ic_d, shift=LEFT * 0.3), run_time=0.9)
            ic_e = file_icon("../../etc", HOT).move_to([1.0, -1.6, 0])
            ar_e = DashedLine(ic_m.get_right() + RIGHT * 0.15 + DOWN * 0.2, ic_e.get_left() + LEFT * 0.15,
                              color=HOT, stroke_width=4, dash_length=0.18)
            ar_e.add_tip(tip_length=0.25)
            at(b, b.at_word("refuses", 2))
            self.play(Create(ar_e), FadeIn(ic_e, shift=LEFT * 0.3), run_time=0.7)
            cx = cross_mark(0.9).move_to(ic_e[0])
            cx.set_z_index(5)
            self.play(Create(cx), run_time=0.5)
            self.play(Indicate(ic_e[2], color=HILITE), run_time=0.8)
            rem = b.remaining()
            if rem > 0.9:
                b.wait(rem - 0.9)
            b.play(FadeOut(*self.mobjects), run_time=0.8)
