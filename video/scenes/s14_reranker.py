"""S14 - Rerankers: two strings, one score."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

QUERY = "How many people live in Berlin?"
SCORES = [("population", 8.7906, PROJ, "up"), ("Brandenburg Gate", -6.8454, MUTED, "down"),
          ("bananas", -11.1482, HOT, "up")]


class TokCell(VGroup):
    """One token cell: rounded outline + Mono text."""

    def __init__(self, text, color, w=None):
        super().__init__()
        self.label = Mono(text, 26, color)
        width = w if w is not None else max(0.8, self.label.width + 0.3)
        self.box = RoundedRectangle(corner_radius=0.08, width=width, height=0.7, stroke_color=color,
                                    stroke_width=2.2, fill_color=color, fill_opacity=0.12)
        self.label.move_to(self.box)
        self.label.set_z_index(2)
        self.add(self.box, self.label)

    def recolor(self, color):
        return AnimationGroup(self.box.animate.set_stroke(color).set_fill(color, 0.12),
                              self.label.animate.set_color(color))


def token_row(texts, color):
    cells = [TokCell(t, color) for t in texts]
    return VGroup(*cells).arrange(RIGHT, buff=0.08)


class S14_Reranker(NarratedScene):
    def construct(self):
        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            ce = NodeBox("cross-encoder", DOC, font_size=26, min_width=3.0, height=1.4).scale(1.25).move_to([2.0, 0.0, 0])
            name = Mono("ms-marco-MiniLM-L-6-v2", 22, DOC).next_to(ce, DOWN, buff=0.3)
            b.play(FadeIn(ce, scale=0.9), run_time=0.9)
            b.wait(max(0, b.at_word("rerankers") - b.elapsed()))
            self.play(Indicate(ce.label, color=HILITE), FadeIn(name, shift=UP * 0.2), run_time=0.8)

            q = Mono("How many people\nlive in Berlin?", 26, PROJ).move_to([-3.5, 1.2, 0])
            d = Mono("Berlin has a population of\n3.7 million inhabitants.", 26, ROW).move_to([-3.5, -1.2, 0])
            qa = Arrow(q.get_right() + RIGHT * 0.1, ce.box.get_left() + UP * 0.35, buff=0.05, color=PROJ,
                       stroke_width=3, max_tip_length_to_length_ratio=0.25)
            da = Arrow(d.get_right() + RIGHT * 0.1, ce.box.get_left() + DOWN * 0.35, buff=0.05, color=ROW,
                       stroke_width=3, max_tip_length_to_length_ratio=0.25)
            b.wait_until("pair")
            self.play(FadeIn(q, shift=RIGHT * 0.8), Create(qa), run_time=0.8)
            b.wait(max(0, b.at_word("document") - b.elapsed() - 0.05))
            self.play(FadeIn(d, shift=RIGHT * 0.8), Create(da), run_time=0.8)
            b.wait(max(0, b.at_word("returns") - b.elapsed()))
            oa = Arrow(ce.box.get_right(), ce.box.get_right() + RIGHT * 0.95, buff=0.05, color=PROJ,
                       stroke_width=4, max_tip_length_to_length_ratio=0.3)
            self.play(Create(oa), run_time=0.6)
            score = Mono("score", 30, PROJ).next_to(oa, RIGHT, buff=0.15)
            b.wait(max(0, b.at_word("relevance") - b.elapsed()))
            self.play(FadeIn(score, shift=RIGHT * 0.3), run_time=0.6)
        b01_all = [ce, name, q, d, qa, da, oa, score]

        # ---------------------------------------------------------------- b02
        with self.beat("b02") as b:
            b.play(FadeOut(*b01_all), run_time=0.8)
            tq = NodeBox("BertTokenizer\nq_", PROJ, font_size=24, min_width=3.0, height=1.25).move_to([-3.4, 1.7, 0])
            td = NodeBox("BertTokenizer\nd_", ROW, font_size=24, min_width=3.0, height=1.25).move_to([3.4, 1.7, 0])
            b.wait_until("two")
            self.play(FadeIn(tq, shift=DOWN * 0.3), FadeIn(td, shift=DOWN * 0.3), run_time=0.8)
            b.wait(max(0, b.at_word("q", 1) - b.elapsed() - 0.05))
            self.play(Indicate(tq.label[1], color=HILITE), run_time=0.6)
            b.wait(max(0, b.at_word("d") - b.elapsed() - 0.05))
            self.play(Indicate(td.label[1], color=HILITE), run_time=0.6)

            qrow = token_row(["[CLS]", "q1", "q2", "q3", "[SEP]"], PROJ).move_to([-3.4, 0.0, 0])
            drow = token_row(["[CLS]", "d1", "d2", "[SEP]"], ROW).move_to([3.4, 0.0, 0])
            qa = Arrow(tq.box.get_bottom(), qrow.get_top(), buff=0.1, color=PROJ, stroke_width=3,
                       max_tip_length_to_length_ratio=0.3)
            da = Arrow(td.box.get_bottom(), drow.get_top(), buff=0.1, color=ROW, stroke_width=3,
                       max_tip_length_to_length_ratio=0.3)
            b.wait(max(0, b.at_word("wraps") - b.elapsed()))
            self.play(Create(qa), Create(da), run_time=0.6)
            b.wait(max(0, b.at_word("CLS") - b.elapsed()))
            self.play(FadeIn(qrow[0], shift=UP * 0.2), FadeIn(drow[0], shift=UP * 0.2), run_time=0.5)
            b.wait(max(0, b.at_word("text", 2) - b.elapsed()))
            self.play(FadeIn(VGroup(*qrow[1:4]), shift=UP * 0.2), FadeIn(VGroup(*drow[1:3]), shift=UP * 0.2),
                      run_time=0.5)
            b.wait(max(0, b.at_word("SEP") - b.elapsed()))
            self.play(FadeIn(qrow[4], shift=UP * 0.2), FadeIn(drow[3], shift=UP * 0.2), run_time=0.5)

            b.wait_until("drop")
            dcls = drow[0]
            self.play(dcls.recolor(HOT), run_time=0.4)
            self.play(FadeOut(dcls, shift=UP * 0.4), run_time=0.5)
            b.wait_until("concat")
            final = VGroup(*[c.copy() for c in list(qrow) + list(drow)[1:]]).arrange(RIGHT, buff=0.08)
            final.move_to([0, -0.3, 0])
            anims = [c.animate.move_to(t.get_center()) for c, t in zip(list(qrow) + list(drow)[1:], final)]
            self.play(*anims, FadeOut(qa), FadeOut(da), run_time=1.1)
            pair = T("the pair format the model was trained on", 30, MUTED).move_to([0, -1.6, 0])
            b.wait(max(0, b.at_word("format") - b.elapsed() - 0.2))
            self.play(FadeIn(pair, shift=UP * 0.2), run_time=0.6)
        cells = list(qrow) + list(drow)[1:]
        row = VGroup(*cells)

        # ---------------------------------------------------------------- b03
        with self.beat("b03") as b:
            self.play(FadeOut(tq), FadeOut(td), FadeOut(pair), row.animate.move_to([0, 1.2, 0]), run_time=0.9)
            lab = Mono("token_type_ids", 24, MUTED).move_to([0, -0.25, 0])
            self.play(FadeIn(lab, shift=UP * 0.2), run_time=0.5)
            b.wait_until("zeros")
            zeros = VGroup(*[Mono("0", 34, PROJ).move_to(c.get_center() + DOWN * 0.9) for c in cells[:5]])
            ones = VGroup(*[Mono("1", 34, ROW).move_to(c.get_center() + DOWN * 0.9) for c in cells[5:]])
            self.play(LaggedStart(*[FadeIn(z, shift=UP * 0.2) for z in zeros], lag_ratio=0.15), run_time=0.9)
            b.wait(max(0, b.at_word("ones") - b.elapsed()))
            self.play(LaggedStart(*[FadeIn(o, shift=UP * 0.2) for o in ones], lag_ratio=0.15), run_time=0.8)
            code = CodeBlock(['{"function": "regression", "regressionOutput": "logits"}'], "json",
                             font_size=24).move_to([0, -1.0, 0])
            b.wait_until("regression")
            self.play(FadeIn(code, shift=UP * 0.2), run_time=0.7)
            pred = VGroup(Mono("PREDICTION", 26, PROJ), Mono("(model USING :q AS DATA1, :d AS DATA2)", 26, INK))
            pred.arrange(RIGHT, buff=0.0).move_to([0, -2.0, 0])
            b.wait(max(0, b.at_word("PREDICTION") - b.elapsed()))
            self.play(FadeIn(pred, shift=UP * 0.2), run_time=0.7)

        # ---------------------------------------------------------------- b04
        with self.beat("b04", tail=0.0) as b:
            b.play(FadeOut(*self.mobjects), run_time=0.6)
            cap = VGroup(T("Query:", 34, MUTED), T(QUERY, 34, PROJ)).arrange(RIGHT, buff=0.25).move_to([0, 2.6, 0])
            self.play(Write(cap), run_time=1.2)
            sx = 0.5

            def X(v):
                return (v + 1.0) * sx

            ay = 0.0
            axis = Line([X(-12), ay, 0], [X(10), ay, 0], color=MUTED, stroke_width=4)
            ticks = VGroup()
            nums = VGroup()
            for v in range(-12, 10, 4):
                ticks.add(Line([X(v), ay + 0.12, 0], [X(v), ay - 0.12, 0], color=MUTED, stroke_width=3))
                nums.add(Mono(str(v), 22, MUTED).move_to([X(v), ay - 0.42, 0]))
            ticks.add(Line([X(10), ay + 0.12, 0], [X(10), ay - 0.12, 0], color=MUTED, stroke_width=3))
            nums.add(Mono("10", 22, MUTED).move_to([X(10), ay - 0.42, 0]))
            self.play(Create(axis), run_time=0.9)
            self.play(LaggedStart(*[FadeIn(m) for m in list(ticks) + list(nums)], lag_ratio=0.05), run_time=0.9)
            ax_lab = T("relevance score", 28, MUTED).move_to([0, -2.7, 0])
            self.play(FadeIn(ax_lab, shift=UP * 0.2), run_time=0.5)

            def drop(name, val, color, side, mark):
                b.wait_until(mark)
                dot = Dot([X(val), ay, 0], radius=0.19, color=color)
                sgn = 1 if side == "up" else -1
                stem_len = 0.6 if side == "up" else 1.1
                stem = Line([X(val), ay + sgn * 0.17, 0], [X(val), ay + sgn * stem_len, 0], color=color,
                            stroke_width=2.5)
                tag = VGroup(Mono(name, 26, color), Mono(f"{val:.2f}", 26, color))
                tag.arrange(DOWN, buff=0.1)
                if side == "up":
                    tag.next_to(stem, UP, buff=0.08)
                else:
                    tag.next_to(stem, DOWN, buff=0.08)
                self.play(GrowFromCenter(dot), Create(stem), FadeIn(tag, shift=UP * 0.2 * sgn), run_time=0.8)
                self.play(Indicate(tag[1], color=HILITE), run_time=0.6)

            drop("population", 8.7906, PROJ, "up", "high")
            drop("Brandenburg Gate", -6.8454, MUTED, "down", "mid")
            drop("bananas", -11.1482, HOT, "up", "low")
        self.play(FadeOut(*self.mobjects), run_time=0.6)
