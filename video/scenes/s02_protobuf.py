"""S02 Protobuf: the first 23 bytes of model.onnx decoded as protobuf tags."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

# Same build as scenes/s03_varints.py (cells 19-22 must land at identical positions).
ROW1_Y, ROW2_Y = 2.5, 0.0
HEX_CELL, HEX_GAP, HEX_FONT = 0.85, 0.1, 32
VAL_BUFF = 0.12          # value letters under a cell
BITS_Y = -2.35


def head_row():
    hr = HexRow(FACTS["head_hex"], cols=12, cell=HEX_CELL, gap=HEX_GAP, font_size=HEX_FONT)
    hr.shift(UP * (ROW1_Y - hr.cell(0).get_center()[1]))
    for i in range(12, 23):
        hr.cell(i).shift(UP * (ROW2_Y - hr.cell(i).get_center()[1]))
    return hr


def hold(b, t):
    """Wait until t seconds into the beat."""
    b.wait(t - b.elapsed())


def bits_panel(byte, size=52):
    """'0x08 =' + field bits (GRAPH) + wire bits (HILITE). Returns (group, field, wire)."""
    f = Mono(format(byte >> 3, "05b"), size, GRAPH)
    w = Mono(format(byte & 7, "03b"), size, HILITE)
    pre = Mono(f"0x{byte:02x} =", 30, MUTED)
    mid = VGroup(f, w).arrange(RIGHT, buff=0.35)
    g = VGroup(pre, mid).arrange(RIGHT, buff=0.45).move_to([0, BITS_Y, 0])
    return g, f, w


def wire_label(pw, text):
    lab = Mono(text, 26, HILITE).next_to(pw, DOWN, buff=0.3)
    if lab.width > pw.width + 0.4:
        lab.align_to(pw, LEFT)
    return lab


def len_label(cell, n):
    return Mono(f"len {n}", 22, HILITE).next_to(cell, DOWN, buff=VAL_BUFF)


class S02_Protobuf(NarratedScene):
    def construct(self):
        # exact fact checks for the bits drawn below
        assert format(0x08, "08b") == "00001000" and format(0x12, "08b") == "00010010"
        assert format(0x1A, "08b") == "00011010" and format(0x3A, "08b") == "00111010"

        play_chapter_card(self, "Part 1", "The bytes")

        hr = head_row()
        cells = [hr.cell(i) for i in range(23)]
        boxes = [hr.boxes[i] for i in range(23)]

        def brace_under(a, b_, label, color=GRAPH):
            l = hr.cell(a).get_left()[0]
            r = hr.cell(b_).get_right()[0]
            by = hr.cell(a).get_bottom()[1] - 0.6
            line = Line([l, by, 0], [r, by, 0])
            br = Brace(line, DOWN, buff=0.0, color=color)
            lab = Mono(label, 24, INK).next_to(br, DOWN, buff=0.12)
            lab.set_x(max(lab.get_center()[0], -6.4 + lab.width / 2))
            return br, lab

        # ------------------------------------------------------------ b01
        with self.beat("b01") as b:
            icon = file_icon("model.onnx", ROW, width=1.5, font_size=26).move_to([0, 0.5, 0])
            icon.scale(1.15)
            nomagic = VGroup(Mono("magic number", 24, HOT), cross_mark(0.4)).arrange(UP, buff=0.2)
            nocont = VGroup(Mono("custom container", 24, HOT), cross_mark(0.4)).arrange(UP, buff=0.2)
            nomagic.move_to([-4.0, 0.5, 0])
            nocont.move_to([4.0, 0.5, 0])
            self.play(FadeIn(icon, shift=UP * 0.3), run_time=0.8)
            hold(b, b.at_word("magic") - 0.05)
            self.play(FadeIn(nomagic, shift=UP * 0.2), run_time=0.6)
            hold(b, b.at_word("custom") - 0.05)
            self.play(FadeIn(nocont, shift=UP * 0.2), run_time=0.6)
            hold(b, 3.5)
            self.play(FadeOut(nomagic), FadeOut(nocont), run_time=0.5)
            hold(b, b.mark("proto"))
            lab = Mono("ModelProto", 36, GRAPH).next_to(icon, DOWN, buff=0.45)
            cap = T("protocol buffer", LABEL, MUTED).next_to(lab, DOWN, buff=0.25)
            self.play(Write(lab), FadeIn(cap, shift=UP * 0.15), run_time=1.0)
            hold(b, b.mark("hex"))
            self.play(
                FadeOut(icon), FadeOut(lab), FadeOut(cap),
                LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in cells], lag_ratio=0.08),
                run_time=min(1.5, b.remaining() + 0.15),
            )

        # ------------------------------------------------------------ b02
        with self.beat("b02") as b:
            formula = Tx(r"\text{tag}", "=", "(", r"\text{field}", r"\ll 3", ")", r"\,|\,", r"\text{wire}",
                         size=64).move_to([0, -1.5, 0])
            self.play(Write(formula), run_time=1.6)
            hold(b, b.at_word("tag") + 0.05)
            tags = [0, 2, 11, 18]
            vals = [i for i in range(23) if i not in tags]
            self.play(*[boxes[i].animate.set_stroke(GRAPH, 4) for i in tags],
                      run_time=0.7)
            hold(b, b.at_word("value") + 0.05)
            self.play(*[boxes[i].animate.set_fill(ROW, 0.22) for i in vals], run_time=0.7)
            hold(b, b.at_word("packs"))
            self.play(Indicate(formula, color=HILITE), run_time=1.0)
            hold(b, b.mark("field"))
            self.play(formula[3].animate.set_color(GRAPH), Indicate(formula[3], color=GRAPH), run_time=0.8)
            hold(b, b.mark("wire"))
            self.play(formula[7].animate.set_color(HILITE), Indicate(formula[7], color=HILITE), run_time=0.8)
            legend = VGroup(Mono("wire 0 = varint", 24, MUTED), Mono("wire 2 = length + bytes", 24, MUTED))
            legend.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([0, -2.75, 0])
            self.play(FadeIn(legend, shift=UP * 0.2), run_time=0.8)

        # ------------------------------------------------------------ b03
        with self.beat("b03") as b:
            cursor = SurroundingRectangle(hr.cell(0), color=HILITE, buff=0.05, stroke_width=4)
            panel, pf, pw = bits_panel(0x08)
            self.play(Create(cursor), FadeOut(formula), FadeOut(legend), run_time=0.7)
            hold(b, 0.7)
            self.play(FadeIn(panel, shift=UP * 0.2), run_time=0.9)
            hold(b, b.mark("one"))
            lf = Mono("field 1", 26, INK).next_to(pf, DOWN, buff=0.3)
            lw = wire_label(pw, "varint")
            self.play(FadeIn(lf, shift=UP * 0.15), FadeIn(lw, shift=UP * 0.15), run_time=0.6)
            hold(b, b.at_word("zero", 1) + 0.0)
            self.play(Indicate(pw, color=HILITE), Indicate(lw, color=HILITE), run_time=0.9)
            hold(b, b.at_word("ir") - 0.1)
            self.play(Indicate(pf, color=GRAPH), Indicate(lf, color=GRAPH), run_time=0.9)
            hold(b, b.mark("seven") - 0.3)
            br1, ir_lab = brace_under(0, 1, "ir_version = 7")
            self.play(cursor.animate.move_to(hr.cell(1)), run_time=0.3)
            self.play(boxes[1].animate.set_fill(ROW, 0.45),
                      hr.texts[1].animate.set_color(ROW),
                      GrowFromCenter(br1), FadeIn(ir_lab, shift=UP * 0.15), run_time=0.7)
            ir7 = Mono("7", 24, ROW).next_to(hr.cell(1), DOWN, buff=VAL_BUFF)
            self.play(FadeIn(ir7, shift=UP * 0.1), run_time=0.3)

        # ------------------------------------------------------------ b04
        with self.beat("b04") as b:
            # phase 1: tag 0x12, field 2, length-delimited
            panel2, pf2, pw2 = bits_panel(0x12)
            self.play(FadeOut(panel), FadeOut(lf), FadeOut(lw),
                      cursor.animate.move_to(hr.cell(2)), run_time=0.5)
            self.play(FadeIn(panel2, shift=UP * 0.2), run_time=0.6)
            hold(b, b.mark("two"))
            lf2 = Mono("field 2", 26, INK).next_to(pf2, DOWN, buff=0.3)
            lw2 = wire_label(pw2, "length-delimited")
            self.play(FadeIn(lf2, shift=UP * 0.15), FadeIn(lw2, shift=UP * 0.15), run_time=0.6)
            hold(b, b.at_word("length") - 0.05)
            len7 = len_label(hr.cell(3), 7)
            self.play(cursor.animate.move_to(hr.cell(3)),
                      boxes[3].animate.set_fill(HILITE, 0.3), FadeIn(len7, shift=UP * 0.1), run_time=0.6)
            # "Seven bytes later": count the 7 payload cells
            hold(b, b.at_word("seven") - 0.05)
            self.play(LaggedStart(*[Indicate(hr.texts[i], color=ROW) for i in range(4, 11)],
                                  lag_ratio=0.5), run_time=1.0)
            hold(b, b.mark("pytorch"))
            letters = [Mono(ch, 24, ROW).next_to(hr.cell(4 + k), DOWN, buff=VAL_BUFF)
                       for k, ch in enumerate("pytorch")]
            br2, pn_lab = brace_under(4, 10, "producer_name")
            self.play(*[boxes[i].animate.set_fill(ROW, 0.45) for i in range(4, 11)],
                      *[hr.texts[i].animate.set_color(ROW) for i in range(4, 11)],
                      FadeOut(cursor),
                      LaggedStart(*[FadeIn(m, shift=UP * 0.1) for m in letters], lag_ratio=0.12),
                      GrowFromCenter(br2), FadeIn(pn_lab, shift=UP * 0.15), run_time=1.2)
            # phase 2: 0x1a, field 3
            hold(b, b.at_word("one", 2) - 0.1)
            panel3, pf3, pw3 = bits_panel(0x1A)
            cursor = SurroundingRectangle(hr.cell(11), color=HILITE, buff=0.05, stroke_width=4)
            self.play(FadeOut(panel2), FadeOut(lf2), FadeOut(lw2), Create(cursor), run_time=0.5)
            self.play(FadeIn(panel3, shift=UP * 0.2), run_time=0.5)
            hold(b, b.at_word("field", 2) + 0.05)
            lf3 = Mono("field 3", 26, INK).next_to(pf3, DOWN, buff=0.3)
            lw3 = wire_label(pw3, "length-delimited")
            self.play(FadeIn(lf3, shift=UP * 0.15), FadeIn(lw3, shift=UP * 0.15), run_time=0.5)
            hold(b, b.mark("ver") - 0.3)
            len5 = len_label(hr.cell(12), 5)
            self.play(cursor.animate.move_to(hr.cell(12)),
                      boxes[12].animate.set_fill(HILITE, 0.3), FadeIn(len5, shift=UP * 0.1), run_time=0.3)
            ver_letters = [Mono(ch, 24, ROW).next_to(hr.cell(13 + k), DOWN, buff=VAL_BUFF)
                           for k, ch in enumerate("2.5.0")]
            br3, pv_lab = brace_under(13, 17, "producer_version")
            self.play(*[boxes[i].animate.set_fill(ROW, 0.45) for i in range(13, 18)],
                      *[hr.texts[i].animate.set_color(ROW) for i in range(13, 18)],
                      FadeOut(cursor),
                      LaggedStart(*[FadeIn(m, shift=UP * 0.1) for m in ver_letters], lag_ratio=0.12),
                      GrowFromCenter(br3), FadeIn(pv_lab, shift=UP * 0.15), run_time=1.2)

        # ------------------------------------------------------------ b05
        with self.beat("b05") as b:
            panel4, pf4, pw4 = bits_panel(0x3A)
            cursor = SurroundingRectangle(hr.cell(18), color=HILITE, buff=0.05, stroke_width=4)
            self.play(Indicate(hr.texts[18], color=HILITE), Create(cursor),
                      FadeOut(panel3), FadeOut(lf3), FadeOut(lw3), run_time=0.6)
            self.play(FadeIn(panel4, shift=UP * 0.2), run_time=0.5)
            hold(b, b.mark("graph"))
            lf4 = Mono("field 7", 26, INK).next_to(pf4, DOWN, buff=0.3)
            lw4 = wire_label(pw4, "length-delimited")
            self.play(FadeIn(lf4, shift=UP * 0.15), FadeIn(lw4, shift=UP * 0.15), run_time=0.5)
            br4, g_lab = brace_under(18, 22, "field 7  graph")
            self.play(GrowFromCenter(br4), FadeIn(g_lab, shift=UP * 0.15), run_time=0.6)
            hold(b, b.at_word("delimited") + 0.1)
            outline = SurroundingRectangle(hr.span(19, 23), color=HILITE, buff=0.07, stroke_width=4)
            q = Mono("length = ?", 24, HILITE).next_to(hr.span(19, 23), DOWN, buff=VAL_BUFF)
            self.play(FadeOut(cursor), Create(outline), FadeIn(q, shift=UP * 0.1), run_time=0.7)
            hold(b, 4.3)
            keep = set(range(19, 23))
            gone = [m for m in self.mobjects]
            fade = [FadeOut(m) for m in gone if m not in [cells[i] for i in keep]]
            self.play(*fade, run_time=0.8)
            hold(b, b.duration - 0.5)
            self.play(*[FadeOut(cells[i]) for i in keep], run_time=0.5)
