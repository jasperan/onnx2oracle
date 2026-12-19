"""S13_QueryVerify: the query, the model-name whitelist, the three verify questions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

QUERY = [
    "SELECT VECTOR_EMBEDDING(",
    "  ALL_MINILM_L6_V2",
    "  USING :text AS DATA",
    ") FROM dual;",
]
REGEX = "^[A-Z_][A-Z0-9_]{0,127}$"
MODEL = "ALL_MINILM_L6_V2"
EVIL = "X; DROP TABLE t--"


def wt(b, t):
    """Hold until t seconds after the beat start (no-op if already past)."""
    d = t - b.elapsed()
    if d > 0.04:
        b.wait(d)


def span_box(chars, color, buff=0.06):
    r = SurroundingRectangle(chars, color=color, buff=buff, stroke_width=2.5, corner_radius=0.06)
    r.set_fill(color, opacity=0.16)
    return r


def tag_arrow(chip, target, color):
    """Straight pointer from a chip's left edge to a point."""
    return Arrow(chip.get_left(), target, buff=0.08, color=color, stroke_width=4,
                 max_tip_length_to_length_ratio=0.2)


class S13_QueryVerify(NarratedScene):
    def construct(self):
        st = {}
        self.beat_query(st)
        self.beat_guard(st)
        self.beat_verify(st)
        self.beat_similarity(st)

    # ------------------------------------------------------------------ b01
    def beat_query(self, st):
        with self.beat("b01") as b:
            db = oracle_db(1.2).move_to([0, 0.0, 0])
            b.play(FadeIn(db, shift=RIGHT * 0.3), run_time=0.8)
            fn = Chip("SQL function", PROJ, font_size=26).next_to(db, UP, buff=0.35)
            wt(b, b.at_word("function") - 0.15)
            b.play(FadeIn(fn, shift=DOWN * 0.2), run_time=0.5)

            code = CodeBlock(QUERY, "sql", font_size=28).scale(1.3).move_to([-1.4, 0.3, 0])
            wt(b, b.mark("query") - 0.3)
            b.play(FadeOut(db), FadeOut(fn), FadeIn(code.panel), run_time=0.4)
            b.play(LaggedStart(*[FadeIn(code.line(i), shift=RIGHT * 0.2) for i in range(code.n_lines)],
                               lag_ratio=0.2), run_time=0.9)
            wt(b, b.at_word("model") - 0.1)
            b.play(Indicate(code.line(1), color=HILITE), run_time=0.8)
            wt(b, b.at_word("using") - 0.1)
            b.play(Indicate(code.line(2), color=HILITE), run_time=0.9)

            # bind
            i_t = QUERY[2].index(":text")
            text_chars = code.chars(2, i_t, i_t + 5)
            bind_box = span_box(text_chars, ROW)
            bind_box.set_z_index(0)
            bind = Chip("bind", ROW, font_size=26)
            bind.move_to([4.6, code.line(2).get_center()[1], 0])
            bind_ptr = Line(bind.get_left(), [code.panel.get_right()[0], bind.get_center()[1], 0], color=ROW,
                            stroke_width=3)
            wt(b, b.at_word("your", 2) - 0.1)
            b.play(FadeIn(bind_box, scale=1.1), text_chars.animate.set_color(ROW), run_time=0.5)
            wt(b, b.at_word("bind") - 0.1)
            b.play(FadeIn(bind, shift=LEFT * 0.2), Create(bind_ptr), run_time=0.5)

            # token
            i_m = QUERY[1].index(MODEL)
            tok_chars = code.chars(1, i_m, i_m + len(MODEL))
            tok_box = span_box(tok_chars, HOT)
            tok_box.set_z_index(0)
            tok = Chip("SQL token", HOT, font_size=26)
            tok.move_to([4.6, code.line(1).get_center()[1] + 0.4, 0])
            tok_ptr = Arrow(tok.get_left(), tok_chars.get_right() + RIGHT * 0.08, buff=0.06, color=HOT,
                            stroke_width=4, max_tip_length_to_length_ratio=0.25)
            wt(b, b.mark("token"))
            b.play(FadeIn(tok_box, scale=1.1), tok_chars.animate.set_color(HOT), run_time=0.5)
            b.play(FadeIn(tok, shift=LEFT * 0.2), Create(tok_ptr), run_time=0.5)
            wt(b, b.at_word("bare") - 0.1)
            b.play(Indicate(tok.label, color=HILITE), run_time=0.8)
            wt(b, b.duration - 0.05)
            st.update(db=db, fn=fn, code=code, bind_box=bind_box, bind=bind, bind_ptr=bind_ptr,
                      tok_box=tok_box, tok=tok, tok_ptr=tok_ptr, tok_chars=tok_chars)

    # ------------------------------------------------------------------ b02
    def beat_guard(self, st):
        with self.beat("b02") as b:
            # the token leaves the query and rises to the top
            tok_chars = st["tok_chars"]
            token = Mono(MODEL, 36, HOT).move_to(tok_chars)
            self.add(token)
            others = [m for m in self.mobjects if m is not token]
            b.play(FadeOut(*others), token.animate.scale(30 / 36).move_to([-0.8, 2.75, 0]), run_time=0.9)

            risk = Chip("injection risk", HOT, font_size=26).next_to(token, RIGHT, buff=0.45)
            wt(b, b.at_word("injection") - 0.1)
            b.play(FadeIn(risk, shift=LEFT * 0.2), Indicate(token, color=HILITE), run_time=0.8)

            # the whitelist gate, fed by every path
            gate = RoundedRectangle(corner_radius=0.15, width=9.0, height=1.75, stroke_color=GRAPH, stroke_width=3,
                                    fill_color=GRAPH, fill_opacity=0.08).move_to([0, 0.75, 0])
            feeds = VGroup(*[Arrow([-6.3, 0.75 + dy, 0], [-4.65, 0.75 + dy * 0.35, 0], buff=0, color=MUTED,
                                   stroke_width=3, max_tip_length_to_length_ratio=0.2)
                             for dy in (0.9, 0.0, -0.9)])
            wt(b, b.at_word("every") - 0.1)
            b.play(Create(gate), LaggedStart(*[Create(a) for a in feeds], lag_ratio=0.2), run_time=1.2)
            vn = Mono("validate_oracle_name()", 24, GRAPH).next_to(gate, DOWN, buff=0.25)
            wt(b, b.at_word("goes") - 0.1)
            b.play(FadeIn(vn, shift=UP * 0.15), run_time=0.5)

            # regex
            regex, cells = mono_block([REGEX], 40, INK)
            regex.move_to(gate).shift(UP * 0.3)
            wt(b, b.mark("regex"))
            b.play(FadeOut(feeds), FadeOut(vn), Write(regex), run_time=1.3)

            c = cells[0]
            seg1 = VGroup(*[g for g in c[1:7] if g is not None])      # [A-Z_]
            seg2 = VGroup(*[g for g in c[7:17] if g is not None])     # [A-Z0-9_]
            rep = VGroup(*[g for g in c[17:24] if g is not None])     # {0,127}
            u1 = Underline(seg1, color=PROJ, buff=0.08, stroke_width=4)
            u2 = Underline(VGroup(seg2, rep), color=ROW, buff=0.08, stroke_width=4)
            l1 = T("first: letter or _", 24, PROJ).next_to(u1, DOWN, buff=0.15).align_to(u1, LEFT)
            l2 = T("then: up to 127 letters, digits, _", 24, ROW).next_to(u2, DOWN, buff=0.15)
            l2.align_to(u2, RIGHT)
            wt(b, b.at_word("uppercase") - 0.1)
            b.play(Create(u1), FadeIn(l1, shift=UP * 0.15), seg1.animate.set_color(PROJ), run_time=0.7)
            wt(b, b.at_word("then") - 0.1)
            b.play(Create(u2), FadeIn(l2, shift=UP * 0.15), seg2.animate.set_color(ROW),
                   rep.animate.set_color(ROW), run_time=0.7)
            wt(b, b.at_word("hundred") - 0.1)
            b.play(Indicate(rep, color=HILITE, scale_factor=1.25), run_time=0.9)

            # the model name passes
            tick = check_mark(0.5, PROJ).next_to(token, LEFT, buff=0.4)
            wt(b, b.at_word("underscores") + 0.1)
            b.play(FadeOut(u1), FadeOut(u2), FadeOut(l1), FadeOut(l2), FadeOut(risk),
                   token.animate.set_color(PROJ), Create(tick), run_time=0.6)

            # the attack bounces off
            evil = Mono(EVIL, 30, HOT).move_to([-1.3, -2.0, 0])
            stamp = Stamp("ValueError", HOT, size=36).move_to([3.4, -1.2, 0])
            wt(b, b.mark("reject") - 0.05)
            self.add(evil)
            b.play(evil.animate.move_to([-1.3, -0.5, 0]), run_time=0.6, rate_func=rate_functions.ease_in_quad)
            flash = gate.copy().set_fill(opacity=0).set_stroke(HOT, 8)
            b.play(evil.animate.move_to([-1.3, -1.9, 0]), ShowPassingFlash(flash, time_width=1.0),
                   FadeIn(stamp, scale=1.5), run_time=0.7, rate_func=rate_functions.ease_out_cubic)
            wt(b, b.duration - 0.05)

    # ------------------------------------------------------------------ b03
    def beat_verify(self, st):
        with self.beat("b03") as b:
            self.play(FadeOut(*self.mobjects), run_time=0.5)
            x_name, x_val = -4.2, -2.0

            def row(name, y):
                return Mono(name, 32, MUTED).move_to([x_name, y, 0], aligned_edge=LEFT)

            n1, n2, n3 = row("dims", 2.3), row("norm", 0.9), row("cosine", -2.2)
            f3 = Tx(r"\mathrm{king}\cdot\mathrm{queen} > \mathrm{king}\cdot\mathrm{banana}", size=48)
            f3.move_to([x_val, -2.2, 0], aligned_edge=LEFT)
            wt(b, b.at_word("three") - 0.3)
            b.play(LaggedStart(FadeIn(n1, shift=RIGHT * 0.2), FadeIn(n2, shift=RIGHT * 0.2),
                               FadeIn(n3, shift=RIGHT * 0.2), FadeIn(f3, shift=RIGHT * 0.2), lag_ratio=0.35),
                   run_time=1.4)

            # dims
            v1 = T("384", 64, ROW).move_to([x_val, 2.3, 0], aligned_edge=LEFT)
            t1 = check_mark(0.5, PROJ).next_to(v1, RIGHT, buff=0.5)
            wt(b, b.mark("dims"))
            b.play(Write(v1), run_time=0.7)
            wt(b, b.at_word("dimensions") + 0.05)
            b.play(Create(t1), run_time=0.4)

            # norm
            tr = ValueTracker(0.0)
            v2 = DecimalNumber(0, num_decimal_places=9, font_size=84, color=ROW)
            v2.move_to([x_val, 0.9, 0], aligned_edge=LEFT)
            v2.add_updater(lambda m: m.set_value(tr.get_value()))
            t2 = check_mark(0.5, PROJ).next_to(v2, RIGHT, buff=0.5)
            cap = T("Oracle integration run", LABEL, MUTED).next_to(v2, DOWN, buff=0.3).align_to(v2, LEFT)
            wt(b, b.mark("norm"))
            self.add(v2)
            b.play(tr.animate.set_value(1.000000058), run_time=1.0, rate_func=rate_functions.ease_out_cubic)
            v2.clear_updaters()
            v2.set_value(1.000000058)
            b.play(Create(t2), run_time=0.4)
            wt(b, b.at_word("recorded") - 0.1)
            b.play(FadeIn(cap, shift=UP * 0.15), run_time=0.5)

            # off by less than one part in ten million
            wt(b, b.at_word("off") - 0.1)
            tail = VGroup(*[g for g in v2[-9:]])
            rect = SurroundingRectangle(tail, color=HILITE, buff=0.08, stroke_width=3)
            b.play(Create(rect), run_time=0.6)
            gap = Tx(r"\left|\,\mathrm{norm}-1\,\right| < 10^{-7}", size=60, color=PROJ)
            gap.next_to(cap, DOWN, buff=0.3).align_to(v2, LEFT)
            wt(b, b.at_word("less") - 0.1)
            b.play(FadeIn(gap, shift=UP * 0.15), run_time=0.7)
            wt(b, b.duration - 0.05)
            st.update(n1=n1, v1=v1, t1=t1, n2=n2, v2=v2, t2=t2, cap=cap, rect=rect, gap=gap, n3=n3, f3=f3)

    # ------------------------------------------------------------------ b04
    def beat_similarity(self, st):
        with self.beat("b04", tail=0.2) as b:
            row1 = VGroup(st["n1"], st["v1"], st["t1"])
            row2 = VGroup(st["n2"], st["v2"], st["t2"], st["rect"])
            row3 = VGroup(st["n3"], st["f3"])
            # rows one and two retire to a compact line, row three takes the stage
            top = VGroup(row1.copy().scale(0.85), row2.copy().scale(0.85))
            top.arrange(RIGHT, buff=0.9).move_to([0, 3.05, 0])
            b.play(FadeOut(st["cap"]), FadeOut(st["gap"]),
                   row1.animate.scale(0.85).move_to(top[0].get_center()),
                   row2.animate.scale(0.85).move_to(top[1].get_center()),
                   row3.animate.move_to([-0.4, 1.95, 0]),
                   run_time=0.8)

            # unit-circle sketch (illustrative 2-D projection of the 384-D vectors)
            C = np.array([-1.9, -0.8, 0.0])
            R = 1.85
            base = 0.0
            a_q = base + np.arccos(FACTS["cos_king_queen"])
            a_b = base - np.arccos(FACTS["cos_king_banana"])

            def dirv(a):
                return np.array([np.cos(a), np.sin(a), 0.0])

            circle = Circle(radius=R, stroke_color=FAINT, stroke_width=3).move_to(C)
            axes = VGroup(Line(C + LEFT * (R + 0.2), C + RIGHT * (R + 0.2), color=FAINT, stroke_width=1.5),
                          Line(C + DOWN * (R + 0.2), C + UP * (R + 0.2), color=FAINT, stroke_width=1.5))

            def arrow(a, color):
                return Arrow(C, C + R * dirv(a), buff=0, color=color, stroke_width=6,
                             max_tip_length_to_length_ratio=0.12, max_stroke_width_to_length_ratio=12)

            king = arrow(base, ROW)
            king_l = Mono("king", 26, ROW).move_to(C + (R + 0.7) * dirv(base))
            b.play(Create(circle), Create(axes), Indicate(st["f3"], color=HILITE, scale_factor=1.05),
                   run_time=0.8)
            b.play(Create(king), FadeIn(king_l, shift=dirv(base) * 0.2), run_time=0.6)

            cap = T("local onnxruntime run", LABEL, MUTED).move_to([3.5, -2.2, 0])
            wt(b, b.at_word("running") - 0.1)
            b.play(FadeIn(cap, shift=UP * 0.15), run_time=0.6)

            # queen
            queen = arrow(a_q, PROJ)
            queen_l = Mono("queen", 26, PROJ).move_to(C + (R + 0.6) * dirv(a_q))
            q_foot = C + FACTS["cos_king_queen"] * R * dirv(base)
            q_drop = DashedLine(C + R * dirv(a_q), q_foot, color=PROJ, stroke_width=3, dash_length=0.1)
            q_dot = Dot(q_foot, radius=0.06, color=PROJ)
            q_arc = Arc(radius=0.75, start_angle=base, angle=a_q - base, arc_center=C, color=PROJ, stroke_width=3)
            q_cos = Tx(r"\cos = 0.68", size=72, color=PROJ).move_to([3.6, 0.5, 0])
            wt(b, b.mark("kq") - 0.1)
            b.play(Create(queen), FadeIn(queen_l, shift=dirv(a_q) * 0.2), Create(q_arc), run_time=0.7)
            b.play(Create(q_drop), FadeIn(q_dot), FadeIn(q_cos, shift=LEFT * 0.3), run_time=0.7)

            # banana
            banana = arrow(a_b, MUTED)
            banana_l = Mono("banana", 26, MUTED).move_to(C + R * dirv(a_b) + RIGHT * 0.8 + DOWN * 0.1)
            b_foot = C + FACTS["cos_king_banana"] * R * dirv(base)
            b_drop = DashedLine(C + R * dirv(a_b), b_foot, color=MUTED, stroke_width=3, dash_length=0.1)
            b_dot = Dot(b_foot, radius=0.06, color=MUTED)
            b_arc = Arc(radius=0.55, start_angle=base, angle=a_b - base, arc_center=C, color=MUTED, stroke_width=3)
            b_cos = Tx(r"\cos = 0.40", size=72, color=MUTED).move_to([3.6, -0.9, 0])
            wt(b, b.mark("kb") - 0.1)
            b.play(Create(banana), FadeIn(banana_l, shift=dirv(a_b) * 0.2), Create(b_arc), run_time=0.6)
            b.play(Create(b_drop), FadeIn(b_dot), FadeIn(b_cos, shift=LEFT * 0.3), run_time=0.7)

            tick = check_mark(0.5, PROJ).next_to(st["f3"], RIGHT, buff=0.45)
            wt(b, b.at_word("banana", 2) - 0.5)
            b.play(Create(tick), run_time=0.4)
            wt(b, b.duration - 0.05)
        self.silence(0.4)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
