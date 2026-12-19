import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403


def reduce_box(tag=None):
    """ReduceMean NodeBox, optionally with an attribute tag inside the box."""
    nb = NodeBox("ReduceMean", GRAPH, font_size=24, min_width=2.5, height=1.5)
    if tag:
        nb.label.move_to(nb.box.get_center() + UP * 0.32)
        t = Mono(tag, 22, ROW).move_to(nb.box.get_center() + DOWN * 0.33)
        t.set_z_index(2)
        nb.tag = t
        nb.add(t)
    return nb


class S06_Opsets(NarratedScene):
    def construct(self):
        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            title = Mono("opset_import", 34, GRAPH)
            l0 = Mono("opset_import {", 32, GRAPH)
            l1 = Mono('  domain: ""', 32, INK)
            l2 = Mono("  version: 14", 32, INK)
            l3 = Mono("}", 32, GRAPH)
            lines = VGroup(l0, l1, l2, l3).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
            panel = RoundedRectangle(corner_radius=0.15, width=lines.width + 1.0, height=lines.height + 0.8,
                                     stroke_color=GRAPH, stroke_width=2.5, fill_color=PANEL, fill_opacity=1.0)
            VGroup(panel, lines).move_to([-1.2, 0.2, 0])
            lines.move_to(panel)
            lines.set_z_index(2)
            b.wait(0.1)
            b.play(Create(panel), Write(l0), run_time=1.2)
            b.wait(b.until_word("every"))
            l3.set_z_index(2)
            b.play(Write(l3), run_time=0.5)
            b.wait_until("import")
            b.play(Write(l1), run_time=0.8)
            b.wait(b.until_word("version"))
            b.play(Write(l2), run_time=0.7)
            b.wait(b.until_word("empty"))
            # indicate the empty quotes
            quotes = l1[-2:]
            std = T("standard ONNX", 34, GRAPH)
            std.next_to(panel, RIGHT, buff=0.9).align_to(l1, UP).shift(DOWN * 0.3)
            arr = Arrow(std.get_left() + LEFT * 0.05, quotes.get_right() + RIGHT * 0.15, buff=0.05, color=GRAPH,
                        stroke_width=4)
            b.play(Indicate(quotes, color=HILITE), FadeIn(std, shift=LEFT * 0.2), Create(arr), run_time=0.9)

        # ---------------------------------------------------------------- b02
        with self.beat("b02") as b:
            xs = {1: -5.0, 11: -1.9, 13: 1.4, 18: 4.85}
            ty = -1.2
            axis = Line([-5.6, ty, 0], [5.6, ty, 0], color=FAINT, stroke_width=3)
            dots = {v: Dot([x, ty, 0], radius=0.11, color=MUTED) for v, x in xs.items()}
            tlabs = {v: Mono(str(v), 24, MUTED).move_to([x, ty - 0.45, 0]) for v, x in xs.items()}
            rm = Mono("ReduceMean by opset", 24, GRAPH).move_to([-3.2, ty + 0.5, 0])
            b.play(FadeOut(VGroup(panel, lines, std, arr)), run_time=0.6)
            b.play(Create(axis), FadeIn(rm),
                   LaggedStart(*[AnimationGroup(FadeIn(dots[v], scale=0.5), FadeIn(tlabs[v], shift=UP * 0.1))
                                 for v in xs], lag_ratio=0.25), run_time=1.2)
            b.wait(b.until_word("eighteen") - 0.0)
            b.play(Indicate(tlabs[18], color=HILITE), run_time=0.7)
            b.wait_until("reduce")
            left = reduce_box("axes=[1]").move_to([1.4, 0.8, 0])
            stub_l = Arrow([left.box.get_left()[0] - 0.7, 0.8, 0], left.box.get_left(), buff=0, color=ROW,
                           stroke_width=4)
            cap13 = Mono("opset 13", 22, MUTED).move_to([1.4, -0.4, 0])
            ln13 = DashedLine(cap13.get_bottom() + DOWN * 0.08, dots[13].get_top() + UP * 0.1, color=FAINT)
            b.play(FadeIn(left, shift=DOWN * 0.2), Create(stub_l), FadeIn(cap13), Create(ln13), run_time=0.9)
            b.wait(b.until_word("attribute"))
            b.play(Indicate(left.tag, color=HILITE), run_time=0.7)
            b.wait_until("input")
            right = reduce_box().move_to([4.85, 0.8, 0])
            right.label.move_to(right.box)
            stub_r = Arrow([right.box.get_left()[0] - 0.6, 0.8, 0], right.box.get_left(), buff=0, color=ROW,
                           stroke_width=4)
            chip = Chip("axes = [1]", ROW, font_size=26).move_to([4.85, 2.7, 0])
            axes_arr = Arrow(chip.get_bottom(), right.box.get_top(), buff=0.05, color=ROW, stroke_width=4)
            cap18 = Mono("opset 18", 22, HILITE).move_to([4.85, -0.4, 0])
            ln18 = DashedLine(cap18.get_bottom() + DOWN * 0.08, dots[18].get_top() + UP * 0.1, color=FAINT)
            b.play(FadeIn(right, shift=DOWN * 0.2), Create(stub_r), FadeIn(chip, shift=DOWN * 0.2),
                   Create(axes_arr), FadeIn(cap18), Create(ln18),
                   dots[18].animate.set_color(HILITE), tlabs[18].animate.set_color(HILITE), run_time=1.0)
            b.wait(b.until_word("Same"))
            same = VGroup(T("same name,", 38, INK), T("different contract", 38, HOT)).arrange(RIGHT, buff=0.3)
            same.move_to([0, -2.6, 0])
            b.play(FadeIn(same, shift=UP * 0.2), Indicate(left.label, color=HILITE), Indicate(right.label, color=HILITE), run_time=0.8)

        # ---------------------------------------------------------------- b03
        with self.beat("b03") as b:
            gone = VGroup(same, axis, *dots.values(), *tlabs.values(), rm, left, stub_l, cap13, ln13, right,
                          stub_r, chip, axes_arr, cap18, ln18)
            lane1 = RoundedRectangle(corner_radius=0.15, width=11.4, height=1.3, stroke_color=GRAPH,
                                     stroke_width=2.5, fill_color=GRAPH, fill_opacity=0.08).move_to([0, 1.1, 0])
            lane2 = RoundedRectangle(corner_radius=0.15, width=11.4, height=1.3, stroke_color=PROJ,
                                     stroke_width=2.5, fill_color=PROJ, fill_opacity=0.08).move_to([0, -1.4, 0])
            lab1 = VGroup(Mono('""', 28, GRAPH), T("standard ONNX", 26, MUTED)).arrange(RIGHT, buff=0.3)
            lab1.next_to(lane1, UP, buff=0.12).align_to(lane1, LEFT)
            lab2 = VGroup(Mono("ai.onnx.contrib", 28, PROJ), T("custom domain", 26, MUTED)).arrange(RIGHT, buff=0.3)
            lab2.next_to(lane2, UP, buff=0.12).align_to(lane2, LEFT)
            std_nodes = VGroup(*[NodeBox(o, GRAPH, font_size=26, min_width=2.2) for o in ("MatMul", "Add", "Softmax")])
            std_nodes.arrange(RIGHT, buff=0.8).move_to(lane1)
            tok = NodeBox("BertTokenizer", PROJ, font_size=26, min_width=3.0).move_to([-3.0, -1.4, 0])
            ghost = lane2.copy().set_stroke(FAINT, 2).set_fill(opacity=0)
            b.play(FadeOut(gone), FadeIn(lane1), FadeIn(lab1, shift=RIGHT * 0.2), run_time=0.5)
            b.wait(b.until_word("operators"))
            b.play(FadeIn(std_nodes[0], shift=UP * 0.2), run_time=0.5)
            b.wait(b.until_word("own"))
            b.play(FadeIn(std_nodes[1], shift=UP * 0.2), run_time=0.5)
            b.wait(b.until_word("domains"))
            b.play(FadeIn(std_nodes[2], shift=UP * 0.2), run_time=0.5)
            b.wait(b.until_word("tokenizer"))
            b.play(Create(ghost), run_time=0.8)
            b.wait_until("contrib")
            b.play(FadeOut(ghost), FadeIn(lane2), FadeIn(lab2, shift=RIGHT * 0.2), FadeIn(tok, shift=UP * 0.2), run_time=1.0)
            b.wait(b.until_word("Oracle's"))
            rt = Chip("Oracle runtime", ROW, font_size=26).move_to([3.2, -1.4, 0])
            ck = check_mark(0.5, PROJ).next_to(rt, LEFT, buff=0.3)
            b.play(FadeIn(rt, shift=LEFT * 0.3), run_time=0.7)
            b.wait(b.until_word("support"))
            b.play(Create(ck), Indicate(tok.label, color=HILITE), run_time=0.7)

        # ---------------------------------------------------------------- b04
        with self.beat("b04") as b:
            b.play(FadeOut(VGroup(lane1, lane2, lab1, lab2, std_nodes, tok, rt, ck)), run_time=0.5)
            hl = RoundedRectangle(corner_radius=0.15, width=5.3, height=2.8, stroke_color=DOC, stroke_width=3,
                                  fill_color=DOC, fill_opacity=0.1)
            hr = RoundedRectangle(corner_radius=0.15, width=5.3, height=2.8, stroke_color=PROJ, stroke_width=3,
                                  fill_color=PROJ, fill_opacity=0.1)
            tl = T("transformer", 44, DOC).move_to(hl.get_center() + UP * 0.7)
            tr = T("tokenizer", 44, PROJ).move_to(hr.get_center() + UP * 0.7)
            left_half = VGroup(hl, tl).move_to([-3.0, 0.4, 0])
            right_half = VGroup(hr, tr).move_to([3.0, 0.4, 0])
            bl = Chip("IR 7  ·  opset 14", DOC, font_size=34).move_to(hl.get_center() + DOWN * 0.5)
            br = Chip("IR 8", PROJ, font_size=34).move_to(hr.get_center() + DOWN * 0.5)
            b.wait_until("ir")
            b.play(FadeIn(left_half, shift=RIGHT * 0.3), FadeIn(right_half, shift=LEFT * 0.3),
                   FadeIn(bl, shift=UP * 0.2), run_time=0.6)
            ir_note = T("IR version = the file format itself", 32, MUTED).move_to([0, -2.2, 0])
            b.play(FadeIn(ir_note, shift=UP * 0.2), run_time=0.6)
            b.wait(b.until_word("eight"))
            b.play(FadeIn(br, shift=UP * 0.2), run_time=0.6)
            b.wait(b.until_word("agree"))
            neq = Tx(r"\neq", size=72, color=HOT).move_to([0, 0.4, 0])
            b.play(FadeOut(ir_note), FadeIn(neq, scale=1.5), run_time=0.7)
            b.play(Indicate(neq, color=HOT), run_time=0.6)
            b.wait_until("convert")
            bl2 = Chip("IR 8  ·  opset 18", DOC, font_size=34, filled=False).move_to(hl.get_center() + DOWN * 0.5)
            b.play(FadeOut(bl, shift=UP * 0.1), FadeOut(neq), run_time=0.5)
            b.play(FadeIn(bl2, shift=UP * 0.1), run_time=0.5)
            b.wait(b.until_word("merging"))
            lh = VGroup(left_half, bl2)
            rh = VGroup(right_half, br)
            b.play(lh.animate.shift(RIGHT * 0.35), rh.animate.shift(LEFT * 0.35), run_time=0.9)
            b.wait(max(0.0, b.remaining() - 0.7))
            b.play(FadeOut(*self.mobjects), run_time=0.6)
