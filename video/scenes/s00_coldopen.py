import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403


class S00_ColdOpen(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------ b01
        with self.beat("b01") as b:
            code = CodeBlock(["SELECT VECTOR_EMBEDDING(", "  ALL_MINILM_L6_V2", "  USING 'hello world' AS DATA",
                              ") AS v FROM dual;"], "sql", font_size=26).move_to([0, 0.7, 0])
            self.play(FadeIn(code.panel), run_time=0.25)
            for i in range(4):
                self.play(Write(code.line(i)), run_time=0.35)
            b.wait_until("sql")
            hw = code.chars(2, 9, 20)
            box = SurroundingRectangle(hw, color=HILITE, buff=0.08, stroke_width=3)
            self.play(Create(box), hw.animate.set_color(HILITE), run_time=0.5)
            self.play(Indicate(hw, color=HILITE), run_time=0.6)

            # strip of 384 bars
            rng = np.random.default_rng(7)
            vals = rng.normal(0, 1, 384)
            vals = vals / np.abs(vals).max()
            pitch, bw = 11.0 / 384, 0.021
            base_y = 0.0
            bars = VGroup(*[
                Rectangle(width=bw, height=max(0.03, abs(v) * 0.85), stroke_width=0, fill_color=ROW,
                          fill_opacity=0.9).move_to([-5.5 + i * pitch, base_y + v * 0.425, 0])
                for i, v in enumerate(vals)])
            axis = Line([-5.55, base_y, 0], [5.55, base_y, 0], color=FAINT, stroke_width=1.5)
            cap = Mono("float32[384]", 24, ROW).move_to([0, -1.15, 0])
            norm_tr = ValueTracker(0.0)
            nlabel = T("norm =", BODY, INK)
            num = DecimalNumber(0, num_decimal_places=4, font_size=BODY + 8, color=INK)
            meter = VGroup(nlabel, num).arrange(RIGHT, buff=0.25).move_to([0, -2.1, 0])
            num.add_updater(lambda m: m.set_value(norm_tr.get_value()).set_color(
                interpolate_color(ManimColor(INK), ManimColor(PROJ), min(1, norm_tr.get_value()))
            ).next_to(nlabel, RIGHT, buff=0.25))

            self.play(FadeOut(box), hw.animate.set_color(INK), run_time=0.3)
            b.wait(max(0, b.until("vec") - 0.85))
            self.play(code.animate.scale(0.85).move_to([0, 2.45, 0]), FadeIn(axis), run_time=0.85)
            self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.1 * np.sign(v)) for r, v in zip(bars, vals)],
                                  lag_ratio=0.0025, run_time=1.2))
            self.play(FadeIn(cap, shift=UP * 0.15), run_time=0.5)
            # "Square them, add them up, take the root"
            sq = b.at_word("Square")
            b.wait(max(0, sq - b.elapsed() - 0.0))
            flash = Line([-5.5, 0, 0], [5.5, 0, 0], color=HILITE, stroke_width=6)
            self.play(ShowPassingFlash(flash, time_width=0.4), FadeIn(meter, shift=UP * 0.2), run_time=1.0)
            self.play(Indicate(nlabel, color=HILITE), run_time=0.6)
            b.wait_until("norm")
            self.add(num)
            self.play(norm_tr.animate.set_value(1.0), run_time=0.9, rate_func=smooth)
            num.clear_updaters()
            num.set_value(1.0).set_color(PROJ).next_to(nlabel, RIGHT, buff=0.25)

        # ------------------------------------------------------------ b02
        with self.beat("b02") as b:
            pybox = RoundedRectangle(corner_radius=0.15, width=2.9, height=1.2, stroke_color=MUTED,
                                     stroke_width=2.5).move_to([-5.0, 0.6, 0])
            pylab = T("Python service", LABEL, MUTED).move_to(pybox)
            pyarr = Arrow([-3.5, 0.6, 0], [-2.2, 0.6, 0], color=MUTED, buff=0, stroke_width=4)
            pyx = cross_mark(0.7).move_to(pybox)
            self.play(FadeOut(code), FadeOut(bars), FadeOut(axis), FadeOut(cap), FadeOut(meter), FadeOut(num),
                      run_time=0.5)
            self.play(FadeIn(pybox, shift=RIGHT * 0.3), FadeIn(pylab), Create(pyarr), run_time=0.7)
            b.wait(max(0, b.at_word("vector") - b.elapsed()))
            self.play(Create(pyx), run_time=0.45)
            apiarr = Arrow([2.3, 0.6, 0], [5.4, 0.6, 0], color=MUTED, buff=0, stroke_width=4)
            apilab = T("API call", LABEL, MUTED).next_to(apiarr, UP, buff=0.15)
            b.wait(max(0, b.until("api") - 0.5))
            self.play(Create(apiarr), FadeIn(apilab, shift=RIGHT * 0.2), run_time=0.5)
            apix = cross_mark(0.7).move_to(apiarr)
            self.play(Create(apix), run_time=0.45)

            db = oracle_db(2.0).move_to([0, -0.1, 0])
            db.set_z_index(-1)
            db.label_mob.scale(0.55).move_to([0, -1.85, 0])
            dimmed = VGroup(pybox, pylab, pyarr, pyx, apiarr, apilab, apix)
            fade_out_old = FadeOut(dimmed)
            b.wait(max(0, b.at_word("tokenizer") - b.elapsed() - 0.7))
            self.play(FadeIn(db, scale=0.7), fade_out_old, run_time=0.7)
            names = ["tokenizer", "transformer", "pooling", "normalize"]
            pos = [[-1.2, -0.38], [1.2, -0.38], [-1.2, -1.0], [1.2, -1.0]]
            chips = [Chip(n, PROJ, filled=False, font_size=SMALL) for n in names]
            words = ["tokenizer", "transformer", "pooling", "normalization"]
            for ch, p, w in zip(chips, pos, words):
                ch.move_to([p[0], p[1], 0])
                ch.set_z_index(3)
                b.wait(max(0, b.at_word(w) - b.elapsed()))
                self.play(FadeIn(ch, shift=DOWN * 0.9), run_time=0.5)
            b.wait_until("inside")
            self.play(Indicate(db.label_mob, color=HILITE, scale_factor=1.2),
                      *[Indicate(ch.label, color=HILITE) for ch in chips], run_time=0.9)

        # ------------------------------------------------------------ b03
        with self.beat("b03") as b:
            icon = file_icon("ALL_MINILM_L6_V2.onnx", ROW, width=1.7, font_size=24).move_to([0, 0.15, 0])
            body, fold, lab = icon
            self.play(FadeOut(db), *[FadeOut(c) for c in chips], run_time=0.6)
            self.play(Create(body), Create(fold), run_time=1.2)
            b.wait_until("file")
            counter_tr = ValueTracker(0)
            num = DecimalNumber(0, num_decimal_places=0, group_with_commas=True, font_size=BODY + 6, color=ROW)
            unit = T("bytes", BODY, MUTED)
            cnt = VGroup(num, unit).arrange(RIGHT, buff=0.2, aligned_edge=DOWN)
            cnt.move_to([0, -2.1, 0])
            num.add_updater(lambda m: m.set_value(counter_tr.get_value()).next_to(unit, LEFT, buff=0.2,
                                                                                 aligned_edge=DOWN))
            self.add(num)
            self.play(FadeIn(lab, shift=UP * 0.15), FadeIn(unit),
                      counter_tr.animate.set_value(90_714_721), run_time=2.0, rate_func=smooth)
            num.clear_updaters()
            b.wait_until("tool")
            title = Mono("onnx2oracle", HEADING, PROJ).move_to([0, 2.55, 0])
            self.play(Write(title), run_time=1.0)

        # ------------------------------------------------------------ b04
        with self.beat("b04", tail=1.0) as b:
            fgroup = VGroup(title, body, fold, lab, num, unit)
            self.play(fgroup.animate.scale(0.85).move_to([-3.6, 0, 0]), run_time=1.1)
            labels = [("1  The bytes", ROW), ("2  Tensors and graphs", GRAPH), ("3  The surgery", PROJ),
                      ("4  Into Oracle", ROW)]
            mobs = [T(t, HEADING - 4, c) for t, c in labels]
            for i, m in enumerate(mobs):
                m.move_to([1.0, 1.5 - i * 1.0, 0]).align_to([0.4, 0, 0], LEFT)
            for m, key in zip(mobs[:3], ["bytes", "graph", "surgery"]):
                b.wait(max(0, b.until(key)))
                self.play(FadeIn(m, shift=LEFT * 0.4), run_time=0.6)
            b.wait(max(0, b.at_word("database") - b.elapsed()))
            self.play(FadeIn(mobs[3], shift=LEFT * 0.4), run_time=0.6)
        self.play(FadeOut(*self.mobjects), run_time=1.0)
