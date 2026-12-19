"""S03 Varints: the 4-byte graph length c3 f2 8d 2b, decoded to 90,405,187; then the file's tail."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

# Identical to scenes/s02_protobuf.py so cells 19-22 open at S02's final position.
ROW1_Y, ROW2_Y = 2.5, 0.0
HEX_CELL, HEX_GAP, HEX_FONT = 0.85, 0.1, 32

VAR = FACTS["graph_len_varint"]            # c3 f2 8d 2b
BYTES = [int(h, 16) for h in VAR]
GROUPS = [format(x & 0x7F, "07b") for x in reversed(BYTES)]   # least significant group first
STACK = " ".join(GROUPS)
_val = 0
for _x in reversed(BYTES):
    _val = (_val << 7) | (_x & 0x7F)
assert _val == FACTS["graph_len"] == 90_405_187
assert [format(x, "08b") for x in BYTES] == ["11000011", "11110010", "10001101", "00101011"]
assert STACK == "0101011 0001101 1110010 1000011"
assert FACTS["raw_bytes"] == FACTS["graph_len"] + 27

XS = [-4.5, -1.5, 1.5, 4.5]
CELL_Y = 1.55
BITS_Y = 0.35
BIG = 1.4


def head_row():
    hr = HexRow(FACTS["head_hex"], cols=12, cell=HEX_CELL, gap=HEX_GAP, font_size=HEX_FONT)
    hr.shift(UP * (ROW1_Y - hr.cell(0).get_center()[1]))
    for i in range(12, 23):
        hr.cell(i).shift(UP * (ROW2_Y - hr.cell(i).get_center()[1]))
    return hr


def hold(b, t):
    b.wait(t - b.elapsed())


def bits_text(byte, size=36):
    s = format(byte, "08b")
    return Mono(s[0] + " " + s[1:], size, INK)   # glyphs: [0] = continuation bit, [1:8] = payload


class S03_Varints(NarratedScene):
    def construct(self):
        hr = head_row()
        cells = [hr.cell(i) for i in range(19, 23)]

        # ------------------------------------------------------------ b01
        with self.beat("b01") as b:
            self.play(*[FadeIn(c) for c in cells], run_time=0.4)
            self.play(*[c.animate.scale(BIG).move_to([x, CELL_Y, 0]) for c, x in zip(cells, XS)],
                      run_time=1.5)
            line = Line([XS[0] - 0.65, CELL_Y + 0.62, 0], [XS[3] + 0.65, CELL_Y + 0.62, 0])
            brace = Brace(line, UP, buff=0.1, color=GRAPH)
            vlab = Mono("varint", 30, INK).next_to(brace, UP, buff=0.12)
            hold(b, b.mark("varint"))
            self.play(GrowFromCenter(brace), FadeIn(vlab, shift=UP * 0.15), run_time=0.7)
            bits = [bits_text(x).move_to([xx, BITS_Y, 0]) for x, xx in zip(BYTES, XS)]
            for t_hint, bt in zip([3.65, 4.18, 4.75, 5.25], bits):
                hold(b, t_hint)
                self.play(FadeIn(bt, shift=UP * 0.12), run_time=0.4)

        # ------------------------------------------------------------ b02
        with self.beat("b02") as b:
            tops = [bt[0] for bt in bits]
            hold(b, b.at_word("top"))
            self.play(LaggedStart(*[Indicate(t, color=HILITE, scale_factor=1.6) for t in tops],
                                  lag_ratio=0.3), run_time=1.5)
            hold(b, b.mark("more"))
            flags = ["more", "more", "more", "stop"]
            flag_labs = [Mono(f, 24, HOT).next_to(bt[0], DOWN, buff=0.28).align_to(bt, LEFT)
                         for f, bt in zip(flags, bits)]
            q = T("more?", BODY, HOT).move_to([0, -0.75, 0])
            self.play(*[t.animate.set_color(HOT) for t in tops],
                      LaggedStart(*[FadeIn(l, shift=UP * 0.1) for l in flag_labs], lag_ratio=0.15),
                      FadeIn(q, shift=UP * 0.1), run_time=0.9)
            hold(b, b.mark("seven"))
            pays = [bt[1:8] for bt in bits]
            self.play(*[p.animate.set_color(ROW) for p in pays],
                      *[Indicate(p, color=ROW, scale_factor=1.1) for p in pays], run_time=0.9)
            # re-stack least-significant group first
            final = Mono(STACK, 40, ROW).move_to([0, -1.9, 0])
            copies = [p.copy() for p in pays]
            order = [3, 2, 1, 0]                       # 2b, 8d, f2, c3 left to right
            anims, tags = [], []
            for k, src in enumerate(order):
                seg = final[7 * k:7 * k + 7]
                anims.append(Transform(copies[src], seg.copy()))
                tags.append(Mono(VAR[src], 22, MUTED).next_to(seg, UP, buff=0.3))
            hold(b, b.at_word("groups"))
            self.add(*copies)
            self.play(FadeOut(q), *[FadeOut(l) for l in flag_labs],
                      *[t.animate.set_opacity(0.25) for t in tops],
                      LaggedStart(*anims, lag_ratio=0.2), run_time=min(1.8, b.until_word("first") + 0.3))
            self.play(LaggedStart(*[FadeIn(t, shift=DOWN * 0.1) for t in tags], lag_ratio=0.15),
                      run_time=max(0.2, b.remaining() - 0.05))

        # ------------------------------------------------------------ b03
        with self.beat("b03") as b:
            stack = VGroup(*copies)
            others = [m for m in self.mobjects if m not in copies]
            self.play(*[FadeOut(m) for m in others],
                      stack.animate.move_to([0, 2.3, 0]), run_time=1.4)
            hold(b, b.mark("total"))
            tracker = ValueTracker(0)
            num = always_redraw(lambda: DecimalNumber(tracker.get_value(), num_decimal_places=0,
                                                      group_with_commas=True, font_size=84, color=ROW)
                                .move_to([0, 2.3, 0]))
            self.add(num)
            self.play(FadeOut(stack, run_time=0.3), tracker.animate(run_time=1.3, rate_func=rush_from)
                      .set_value(FACTS["graph_len"]))
            bar = FileBar()
            hold(b, 3.4)
            self.play(FadeIn(bar, shift=UP * 0.15), run_time=1.0)
            self.play(Indicate(bar.graph_label, color=HILITE), run_time=0.9)
            hold(b, b.at_word("whole") - 0.1)
            note = Mono("23 + 4 = 27 bytes", 26, MUTED).move_to([0, -1.9, 0])
            self.play(Indicate(bar.head_label, color=HILITE), Indicate(bar.tail_label, color=HILITE),
                      FadeIn(note, shift=UP * 0.1), run_time=1.0)

        # ------------------------------------------------------------ b04
        with self.beat("b04") as b:
            num.clear_updaters()
            self.play(FadeOut(num), FadeOut(note), FadeOut(bar.graph_label),
                      bar.animate.shift(DOWN * 2.6), run_time=0.8)
            tail = bar.tail
            tx = FACTS["tail_hex"]
            hx = HexRow(tx, cell=1.0, gap=0.7, font_size=44).move_to([0, 0.8, 0])
            hx_cells = [hx.cell(i) for i in range(4)]
            l, r = hx.get_left()[0] - 0.15, hx.get_right()[0] + 0.15
            call_a = Line(tail.get_corner(UL), [r, hx.get_bottom()[1] - 0.15, 0], color=FAINT, stroke_width=2)
            call_b = Line(tail.get_corner(UR), [r, hx.get_top()[1], 0], color=FAINT, stroke_width=2)
            call_c = Line([l, hx.get_bottom()[1] - 0.15, 0], [r, hx.get_bottom()[1] - 0.15, 0],
                          color=FAINT, stroke_width=2)
            hold(b, 0.5)
            self.play(Indicate(tail, color=HILITE), run_time=0.8)
            self.play(FadeIn(hx, target_position=tail.get_center(), scale=0.2),
                      Create(call_a), Create(call_b), run_time=1.1)
            hold(b, b.mark("opset"))
            specs = [("field 8", "wire 2", GRAPH), ("length", "2 bytes", ROW),
                     ("field 2", "version", GRAPH), ("value", "14", ROW)]
            labs = []
            for c, (a, bb, col) in zip(hx_cells, specs):
                lab = VGroup(T(a, 26, INK if col == GRAPH else col), T(bb, 26, INK if col == GRAPH else col)).arrange(DOWN, buff=0.08).next_to(c, UP, buff=0.2)
                labs.append(lab)
            for k, t_hint in enumerate([2.25, 2.85, 3.48, 4.09]):
                hold(b, t_hint)
                self.play(FadeIn(labs[k], shift=UP * 0.15), Indicate(hx.texts[k], color=HILITE),
                          run_time=0.5)
            hold(b, b.at_word("field") - 0.1)
            self.play(Indicate(labs[0], color=HILITE), run_time=0.8)
            hold(b, b.at_word("opset") - 0.1)
            bline = Line([l + 0.1, hx.get_bottom()[1] - 0.15, 0], [r - 0.1, hx.get_bottom()[1] - 0.15, 0])
            brace = Brace(bline, DOWN, buff=0.0, color=GRAPH)
            self.play(GrowFromCenter(brace), run_time=0.6)
            hold(b, b.mark("fourteen"))
            chip = NodeBox("opset_import: version 14", GRAPH, font_size=28).next_to(brace, DOWN, buff=0.25)
            chip.label.set_color(INK)
            self.play(FadeIn(chip, shift=UP * 0.15), Indicate(labs[3], color=HILITE), run_time=0.7)
            hold(b, b.at_word("sits") - 0.1)
            cap = T("field 8 after field 7", LABEL + 2, MUTED).next_to(chip, DOWN, buff=0.3)
            self.play(FadeIn(cap, shift=UP * 0.1), Indicate(bar.graph, color=GRAPH),
                      Indicate(bar.tail, color=HILITE), run_time=1.0)
            hold(b, b.duration - 0.7)
            self.play(FadeOut(*self.mobjects), run_time=0.7)
