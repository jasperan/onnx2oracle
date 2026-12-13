"""S09 - Stages 3-4: align versions, then the rename trick (Slice + Unsqueeze)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403


def tick(b, t):
    """Hold until t seconds after the beat start."""
    b.wait(max(0.0, t - b.elapsed()))


def name_chip(text, color, size=20, fill=0.1):
    lab = Mono(text, size, color)
    box = RoundedRectangle(corner_radius=0.14, width=lab.width + 0.4, height=0.52, stroke_color=color,
                           stroke_width=2.5, fill_color=color, fill_opacity=fill)
    lab.move_to(box)
    lab.set_z_index(2)
    return VGroup(box, lab)


def badge(left, right, color, width=3.3):
    """Version badge: rounded box with 'left · right' in Mono (same conceptual style as S06's badges)."""
    box = RoundedRectangle(corner_radius=0.14, width=width, height=0.62, stroke_color=color, stroke_width=2.5,
                           fill_color=color, fill_opacity=0.1)
    a = Mono(left, 22, color)
    dot = Mono("·", 22, MUTED)
    c = Mono(right, 22, color)
    row = VGroup(a, dot, c).arrange(RIGHT, buff=0.2).move_to(box)
    g = VGroup(box, a, dot, c)
    g.box, g.a, g.c = box, a, c
    return g


def edge(p, q, color=MUTED):
    return Arrow(p, q, buff=0.05, color=color, stroke_width=3.5, max_tip_length_to_length_ratio=0.3)


class S09_AlignUnsqueeze(NarratedScene):
    def construct(self):
        strip = StageStrip(active=2)

        tok = NodeBox("Bert\nTokenizer", PROJ, font_size=22, min_width=2.0, height=1.3)
        core = NodeBox("Transformer", DOC, font_size=22, min_width=2.0, height=1.3)
        tok.scale(1.3).move_to([-3.5, 0.4, 0])
        core.scale(1.3).move_to([3.5, 0.4, 0])
        tok_b = badge("IR 8", "contrib 1", PROJ).move_to([-3.5, -1.0, 0])
        core_b = badge("IR 7", "opset 14", DOC).move_to([3.5, -1.0, 0])

        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            b.play(FadeIn(strip), run_time=0.3)
            self.play(strip.activate(3), run_time=0.6)
            self.play(LaggedStart(FadeIn(tok, shift=RIGHT * 0.3), FadeIn(core, shift=LEFT * 0.3),
                                  FadeIn(tok_b, shift=UP * 0.15), FadeIn(core_b, shift=UP * 0.15),
                                  lag_ratio=0.25), run_time=1.3)

            conv = Mono("version_converter", 20, MUTED).move_to([3.5, 1.65, 0])
            tick(b, b.mark("conv"))
            self.play(FadeIn(conv, shift=DOWN * 0.15), Indicate(core_b.c, color=HILITE), run_time=0.8)

            tick(b, b.at_word("eighteen") - 0.2)
            new_c = Mono("opset 18", 22, DOC).move_to(core_b.c).align_to(core_b.c, LEFT)
            old_c = core_b.c
            core_b.remove(old_c)
            core_b.add(new_c)
            core_b.c = new_c
            self.play(FadeOut(old_c, shift=UP * 0.15), FadeIn(new_c, shift=UP * 0.15), run_time=0.6)
            self.play(Indicate(new_c, color=HILITE), run_time=0.7)

            tick(b, b.at_word("IR"))
            self.play(Indicate(core_b.a, color=HILITE), run_time=0.6)
            tick(b, b.mark("ir"))
            new_a = Mono("IR 8", 22, DOC).move_to(core_b.a).align_to(core_b.a, LEFT)
            old_a = core_b.a
            core_b.remove(old_a)
            core_b.add(new_a)
            core_b.a = new_a
            self.play(FadeOut(old_a, shift=UP * 0.15), FadeIn(new_a, shift=UP * 0.15), run_time=0.6)
            tick(b, b.at_word("tokenizer's"))
            self.play(Indicate(tok_b.a, color=HILITE), run_time=0.7)

            tick(b, b.mark("dom"))
            chip = name_chip("ai.onnx.contrib", PROJ, 20)
            dst = [3.5, -1.75, 0]
            chip.scale(0.6).move_to(tok_b.c.get_center())
            self.play(FadeIn(chip, scale=0.8), run_time=0.25)
            self.play(chip.animate.scale(1 / 0.6).move_to(dst),
                      core_b.box.animate.stretch_to_fit_height(1.55).move_to([3.5, -1.3, 0]),
                      run_time=1.3)
            self.play(Indicate(chip[1], color=HILITE), run_time=0.7)
        chip_core = chip

        # ---------------------------------------------------------------- b02
        # final chain geometry (used from here on)
        ROW_Y = 0.2
        with self.beat("b02") as b:
            self.play(FadeOut(tok_b), FadeOut(core_b), FadeOut(chip_core), FadeOut(conv),
                      strip.activate(4),
                      tok.animate.scale(1 / 1.3).move_to([-6.2 + 2.05 / 2, ROW_Y, 0]),
                      core.animate.scale(1 / 1.3).move_to([6.2 - 2.45 / 2, ROW_Y, 0]),
                      run_time=1.2)
            p_out = tok.port_out
            p_in = core.port_in
            lab_a = Mono("int64[seq]", 22, PROJ).next_to(p_out + RIGHT * 0.3, UP, buff=0.3).align_to(p_out + RIGHT * 0.3, LEFT)
            lab_b = Mono("int64[1, seq]", 22, DOC).next_to(p_in + LEFT * 0.3, UP, buff=0.3).align_to(p_in + LEFT * 0.3, RIGHT)
            gap = DashedLine(p_out + RIGHT * 0.1, p_in + LEFT * 0.1, color=HOT, stroke_width=4, dash_length=0.18)
            tick(b, b.mark("mismatch"))
            self.play(FadeIn(lab_a, shift=UP * 0.15), run_time=0.6)
            tick(b, b.at_word("transformer") - 0.1)
            self.play(FadeIn(lab_b, shift=UP * 0.15), Create(gap), run_time=0.8)
            self.play(Indicate(gap, color=HILITE, scale_factor=1.0), run_time=0.7)

        # ---------------------------------------------------------------- b03
        slice_n = NodeBox("Slice", PROJ, font_size=22, min_width=1.2, height=1.3)
        unsq_n = NodeBox("Unsqueeze", PROJ, font_size=22, min_width=1.2, height=1.3)
        slice_n.move_to([-1.95, ROW_Y, 0])
        unsq_n.move_to([1.25, ROW_Y, 0])
        chip_y = ROW_Y + 1.05

        def chip_above(e, text, color, fill=0.1):
            c = name_chip(text, color, 20, fill)
            c.move_to([e.get_center()[0], chip_y, 0])
            return c

        with self.beat("b03") as b:
            long_e = edge(tok.port_out, core.port_in, GRAPH)
            c_in = chip_above(long_e, "input_ids", GRAPH)
            self.play(FadeOut(lab_a), FadeOut(lab_b), FadeOut(gap), run_time=0.4)
            self.play(Create(long_e), FadeIn(c_in, shift=DOWN * 0.15), run_time=0.7)
            tick(b, b.mark("raw"))
            c_raw = chip_above(long_e, "input_ids_raw", GRAPH)
            self.play(FadeOut(c_in, shift=UP * 0.15), FadeIn(c_raw, shift=UP * 0.15), run_time=0.7)
            self.play(Indicate(c_raw[1], color=HILITE), run_time=0.7)

            tick(b, b.mark("slice"))
            e1 = edge(tok.port_out, slice_n.port_in, GRAPH)
            e2_long = edge(slice_n.port_out, core.port_in, GRAPH)
            c_flat = chip_above(e2_long, "input_ids_flat", GRAPH)
            c_flat.move_to([-0.55, chip_y, 0])
            self.play(FadeOut(long_e), FadeIn(slice_n, shift=DOWN * 0.2),
                      c_raw.animate.move_to([e1.get_center()[0], chip_y, 0]), run_time=0.6)
            self.play(Create(e1), Create(e2_long), FadeIn(c_flat, shift=DOWN * 0.15), run_time=0.7)
            tag_s = Mono("[0 : 512]", 20, MUTED).next_to(slice_n, DOWN, buff=0.25)
            tick(b, b.at_word("five"))
            self.play(FadeIn(tag_s, shift=UP * 0.15), run_time=0.5)
            self.play(Indicate(tag_s, color=HILITE), run_time=0.7)

            tick(b, b.mark("unsq"))
            e2 = edge(slice_n.port_out, unsq_n.port_in, GRAPH)
            e3 = edge(unsq_n.port_out, core.port_in, GRAPH)
            c_out = chip_above(e3, "input_ids", HILITE)
            self.play(FadeOut(e2_long), FadeIn(unsq_n, shift=DOWN * 0.2), run_time=0.5)
            self.play(Create(e2), Create(e3), FadeIn(c_out, shift=DOWN * 0.15), run_time=0.7)
            tag_u = Mono("axes=[0]", 20, MUTED).next_to(unsq_n, DOWN, buff=0.25)
            shape = Mono("[1, seq]", 20, HILITE).move_to([e3.get_center()[0], ROW_Y - 0.95, 0])
            self.play(FadeIn(tag_u, shift=UP * 0.15), run_time=0.5)
            tick(b, b.at_word("one"))
            self.play(FadeIn(shape, shift=UP * 0.15), Indicate(c_out[1], color=HILITE), run_time=0.7)

        chain = VGroup(tok, core, slice_n, unsq_n, e1, e2, e3, c_raw, c_flat, c_out, tag_s, tag_u, shape)

        # ---------------------------------------------------------------- b04
        with self.beat("b04", tail=1.0) as b:
            self.play(chain.animate.shift(UP * 1.2), run_time=0.7)
            tick(b, b.at_word("input"))
            self.play(Indicate(c_out[1], color=HILITE), run_time=0.7)
            tick(b, b.mark("same"))
            flash = e3.copy().set_color(HILITE).set_stroke(width=8)
            self.play(ShowPassingFlash(flash, time_width=0.8), Indicate(core.label, color=HILITE), run_time=0.9)
            tick(b, b.at_word("No"))
            note = T("no other node changed", SMALL, MUTED).move_to([0.0, -0.5, 0])
            self.play(FadeIn(note, shift=UP * 0.15), run_time=0.6)

            tick(b, b.at_word("mask") - 0.5)
            rows_y = [1.4, -0.5, -2.4]
            H = (rows_y[0] + 0.65) - (rows_y[2] - 0.4)
            cy = ((rows_y[0] + 0.65) + (rows_y[2] - 0.4)) / 2
            lc = tok.label.get_center()
            lc2 = core.label.get_center()
            self.play(FadeOut(note), FadeOut(tag_s), FadeOut(tag_u), FadeOut(shape),
                      tok.box.animate.stretch_to_fit_height(H).move_to([tok.box.get_center()[0], cy, 0]),
                      core.box.animate.stretch_to_fit_height(H).move_to([core.box.get_center()[0], cy, 0]),
                      tok.label.animate.move_to([lc[0], cy, 0]),
                      core.label.animate.move_to([lc2[0], cy, 0]),
                      run_time=0.5)
            extra = []
            for y, nm in zip(rows_y[1:], ["attention_mask", "token_type_ids"]):
                s = NodeBox("Slice", PROJ, font_size=22, min_width=1.2, height=0.8).move_to([slice_n.get_center()[0], y, 0])
                u = NodeBox("Unsqueeze", PROJ, font_size=22, min_width=1.2, height=0.8).move_to([unsq_n.get_center()[0], y, 0])
                a1 = edge([tok.port_out[0], y, 0], s.port_in, GRAPH)
                a2 = edge(s.port_out, u.port_in, GRAPH)
                a3 = edge(u.port_out, [core.port_in[0], y, 0], GRAPH)
                c = name_chip(nm, GRAPH, 20)
                c.move_to([a2.get_center()[0], y + 0.8, 0])
                extra.append(VGroup(s, u, a1, a2, a3, c))
            tick(b, b.at_word("mask") - 0.05)
            self.play(FadeIn(extra[0], shift=RIGHT * 0.2), run_time=0.45)
            tick(b, b.at_word("token") - 0.05)
            self.play(FadeIn(extra[1], shift=RIGHT * 0.2), run_time=0.45)
            tick(b, b.duration + 0.7)
            self.play(FadeOut(*self.mobjects), run_time=0.3)
