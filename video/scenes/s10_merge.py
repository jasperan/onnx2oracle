"""S10_Merge - Stage 5: merge with prefixes (two silhouettes, prefixes, io_map, 1 / 780 / 39 bar)."""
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
    """Copy of m with every stroke/fill opacity scaled by a (for Transform-based dimming)."""
    c = m.copy()
    for sm in c.family_members_with_points():
        sm.set_stroke(opacity=sm.get_stroke_opacity() * a)
        sm.set_fill(opacity=sm.get_fill_opacity() * a)
    return c


def strip_part_filter(strip):
    """Predicate: is mobject m (possibly a regrouped container) made only of StageStrip parts?"""
    ids = {id(x) for x in strip.get_family()}

    def f(m):
        leaves = m.family_members_with_points()
        return id(m) in ids or (len(leaves) > 0 and all(id(x) in ids for x in leaves))
    return f


class S10_Merge(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------ geometry
        FS = 24
        CY, SIL_H = 0.0, 3.5
        ROWS_Y = [CY + 1.125, CY + 0.375, CY - 0.375, CY - 1.125]
        PW = Mono("pre_", FS).width
        CW = Mono("core_", FS).width
        TOK_W = Mono("pre_token_type_ids", FS).width + 0.7
        COR_W = Mono("core_last_hidden_state", FS).width + 0.6
        GAP = 2.2
        left = -(TOK_W + GAP + COR_W) / 2
        TOK_C = left + TOK_W / 2
        COR_C = -left - COR_W / 2
        tr = TOK_C + TOK_W / 2 - 0.25          # right edge of tokenizer tags
        cl = COR_C - COR_W / 2 + 0.25          # left edge of transformer tags

        def sil(cx, w, color):
            return RoundedRectangle(corner_radius=0.2, width=w, height=SIL_H, stroke_color=color, stroke_width=2.5,
                                    fill_color=color, fill_opacity=0.05).move_to([cx, CY, 0])

        tok_sil, core_sil = sil(TOK_C, TOK_W, PROJ), sil(COR_C, COR_W, DOC)
        tok_title = T("tokenizer", 30, PROJ).move_to([TOK_C, CY + SIL_H / 2 + 0.4, 0])
        core_title = T("transformer", 30, DOC).move_to([COR_C, CY + SIL_H / 2 + 0.4, 0])

        tok_names = ["text", "input_ids", "attention_mask", "token_type_ids"]
        core_names = ["last_hidden_state", "input_ids", "attention_mask", "token_type_ids"]
        tok_n, tok_p, core_n, core_p = [], [], [], []
        for y, s in zip(ROWS_Y, tok_names):
            n = Mono(s, FS, ROW)
            n.move_to([tr - n.width / 2, y, 0])
            p = Mono("pre_", FS, PROJ)
            p.move_to([n.get_left()[0] - PW / 2, y, 0])
            tok_n.append(n)
            tok_p.append(p)
        for y, s in zip(ROWS_Y, core_names):
            n = Mono(s, FS, ROW)
            n.move_to([cl + n.width / 2, y, 0])
            p = Mono("core_", FS, DOC)
            p.move_to([cl + CW / 2, y, 0])
            core_n.append(n)
            core_p.append(p)

        strip = StageStrip(active=4)
        isstrip = strip_part_filter(strip)
        code = CodeBlock(["compose.merge_models(pre, core, ...)"], "js").move_to([0, -2.55, 0])

        # ============================================================ b01
        with self.beat("b01") as b:
            b.play(FadeIn(strip), run_time=0.3)
            self.play(strip.activate(5, run_time=0.6))
            tok_all = [tok_sil, tok_title, *tok_n]
            core_all = [core_sil, core_title, *core_n]
            b.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.25) for m in tok_all],
                               *[FadeIn(m, shift=LEFT * 0.25) for m in core_all], lag_ratio=0.06), run_time=1.1)
            b.wait_until("merge")
            b.play(FadeIn(code, shift=UP * 0.2), run_time=0.6)
            hold(b, 4.9)
            b.play(Indicate(tok_title, color=HILITE), Indicate(core_title, color=HILITE), run_time=0.8)
            hold(b, 6.2)
            shared = [tok_n[i] for i in (1, 2, 3)] + [core_n[i] for i in (1, 2, 3)]
            b.play(LaggedStart(*[Indicate(m, color=HILITE) for m in shared], lag_ratio=0.2), run_time=1.8)
            b.wait_until("prefix")
            chip_pre = Mono("pre_", 30, PROJ).move_to([-0.4, ROWS_Y[0], 0])
            chip_core = Mono("core_", 30, DOC).move_to([-0.4, ROWS_Y[1], 0])
            b.play(FadeIn(chip_pre, shift=DOWN * 0.2), FadeIn(chip_core, shift=DOWN * 0.2), run_time=0.6)
            hold(b, b.at_word("pre") - 0.05)
            b.play(*[TransformFromCopy(chip_pre, p) for p in tok_p], run_time=0.9)
            b.play(FadeOut(chip_pre), run_time=0.25)
            hold(b, b.at_word("core") - 0.05)
            b.play(*[n.animate.shift(RIGHT * CW) for n in core_n],
                   *[TransformFromCopy(chip_core, p) for p in core_p], run_time=0.9)
            b.play(FadeOut(chip_core), run_time=0.25)

        # ============================================================ b02
        json = CodeBlock(['{"input": {"pre_text": ["DATA"]}}'], "json", title="Oracle metadata")
        json.shift(np.array([-0.45 - json.panel.get_left()[0], ROWS_Y[0] - json.panel.get_center()[1], 0]))
        link = Line([tr + 0.1, ROWS_Y[0], 0], [json.panel.get_left()[0], ROWS_Y[0], 0], color=GRAPH, stroke_width=3)
        a0 = '{"input": {"pre_text": ["DATA"]}}'.index("pre_text")
        jhl = SurroundingRectangle(json.chars(0, a0, a0 + 8), color=HILITE, buff=0.05, stroke_width=2.5)
        with self.beat("b02") as b:
            b.play(FadeOut(code), FadeOut(*core_all, *core_p, shift=RIGHT * 0.8), run_time=0.8)
            hold(b, 1.0)
            b.play(LaggedStart(*[Indicate(p, color=HILITE) for p in tok_p], lag_ratio=0.15), run_time=1.2)
            b.wait_until("pretext")
            pre_text = VGroup(tok_p[0], tok_n[0])
            b.play(Indicate(pre_text, color=HILITE), FadeIn(json, shift=LEFT * 0.3), Create(link), run_time=0.9)
            hold(b, b.at_word("metadata"))
            b.play(Create(jhl), run_time=0.6)
            hold(b, b.at_word("exact") - 0.1)
            b.play(Indicate(jhl, color=HILITE, scale_factor=1.1), Indicate(pre_text, color=HILITE), run_time=0.9)

        # ============================================================ b03
        wires = [Arrow([tr + 0.12, y, 0], [cl - 0.12, y, 0], buff=0, stroke_width=4, color=GRAPH,
                       max_tip_length_to_length_ratio=0.12) for y in ROWS_Y[1:]]
        iolabel = Mono("io_map = names in both", 20, GRAPH).move_to([0, -2.1, 0])
        skipped = T("MPNet: skipped", 30, HOT).move_to([0, -2.7, 0])
        dashed = DashedLine(wires[2].get_start(), wires[2].get_end(), color=HOT, stroke_width=4, dash_length=0.14)
        with self.beat("b03") as b:
            b.play(FadeOut(json), FadeOut(link), FadeOut(jhl), run_time=0.3)
            b.play(FadeIn(core_sil, shift=LEFT * 0.4), FadeIn(core_title, shift=LEFT * 0.4),
                   *[FadeIn(m, shift=LEFT * 0.4) for m in (*core_n, *core_p)], run_time=0.6)
            b.wait_until("wire")
            b.play(LaggedStart(*[Create(w) for w in wires], lag_ratio=0.35), run_time=1.6)
            b.wait_until("both")
            odd = [tok_n[0], tok_p[0], core_n[0], core_p[0]]
            b.play(FadeIn(iolabel, shift=UP * 0.2), *[Transform(m, tint(m, 0.3)) for m in odd], run_time=0.7)
            hold(b, b.at_word("P") - 0.1)
            b.play(FadeOut(wires[2]), Create(dashed), run_time=0.7)
            hold(b, b.at_word("token"))
            b.play(FadeIn(skipped, shift=UP * 0.2), run_time=0.6)
            hold(b, b.at_word("wire") - 0.05)
            b.play(FadeOut(dashed), run_time=0.5)

        # ============================================================ b04
        X0, W, BY, BH = -6.0, 12.0, 0.45, 1.0
        W_PRE = 0.14
        W_39 = W * 39 / 820
        W_CORE = W - W_PRE - W_39

        def seg(x, w, color, op=0.3):
            return Rectangle(width=w, height=BH, stroke_color=color, stroke_width=2.5, fill_color=color,
                             fill_opacity=op).move_to([x + w / 2, BY, 0])

        outline = Rectangle(width=W, height=BH, stroke_color=FAINT, stroke_width=2).move_to([0, BY, 0])
        pre_seg = seg(X0, W_PRE, PROJ, 0.8)
        core_seg = seg(X0 + W_PRE, W_CORE, DOC)
        s39 = seg(X0 + W_PRE + W_CORE, W_39, GRAPH, 0.6)
        pre_lbl = Mono("pre_ 1", 24, PROJ).move_to([X0, BY + 0.85, 0]).align_to([X0, 0, 0], LEFT)
        pre_tick = Line([X0 + W_PRE / 2, BY + BH / 2, 0], [X0 + W_PRE / 2, BY + 0.7, 0], color=PROJ, stroke_width=2)
        core_lbl = Mono("core_ 780", 28, DOC).move_to(core_seg)
        lbl39 = Mono("39", 24, GRAPH).move_to([X0 + W, BY + 0.85, 0]).align_to([X0 + W, 0, 0], RIGHT)
        tick39 = Line([X0 + W - W_39 / 2, BY + BH / 2, 0], [X0 + W - W_39 / 2, BY + 0.7, 0], color=GRAPH, stroke_width=2)
        tick39.set_x(X0 + W - W_39 / 2)
        lbl39.set_x(X0 + W - W_39 / 2)

        ZY, ZW = -1.65, 9.0
        zoom = Rectangle(width=ZW, height=BH, stroke_color=GRAPH, stroke_width=2.5).move_to([0, ZY, 0])
        zl = DashedLine([X0 + W - W_39, BY - BH / 2, 0], [-ZW / 2, ZY + BH / 2, 0], color=GRAPH, stroke_width=2)
        zr = DashedLine([X0 + W, BY - BH / 2, 0], [ZW / 2, ZY + BH / 2, 0], color=GRAPH, stroke_width=2)
        wp = ZW * 13 / 39
        zpipe = Rectangle(width=wp, height=BH, stroke_color=PROJ, stroke_width=2.5, fill_color=PROJ,
                          fill_opacity=0.3).move_to([-ZW / 2 + wp / 2, ZY, 0])
        zconst = Rectangle(width=ZW - wp, height=BH, stroke_color=MUTED, stroke_width=2.5, fill_color=MUTED,
                           fill_opacity=0.25).move_to([ZW / 2 - (ZW - wp) / 2, ZY, 0])
        lpipe = Mono("pipeline 13", 24, PROJ).move_to(zpipe)
        lconst = Mono("Constant 26", 24, MUTED).move_to(zconst)

        tracker = ValueTracker(0)
        nodes_lbl = T("nodes", 48, INK).move_to([1.1, 2.05, 0])
        num = DecimalNumber(0, num_decimal_places=0, font_size=76, color=INK)
        num.next_to(nodes_lbl, LEFT, buff=0.3, aligned_edge=DOWN)

        def upd(m):
            m.set_value(tracker.get_value())
            m.next_to(nodes_lbl, LEFT, buff=0.3, aligned_edge=DOWN)
        num.add_updater(upd)

        with self.beat("b04") as b:
            others = [m for m in self.mobjects if not isstrip(m)]
            b.play(FadeOut(*others), FadeIn(outline), run_time=0.6)
            b.wait_until("nodes")
            self.add(num)
            b.play(FadeIn(nodes_lbl, shift=LEFT * 0.2), tracker.animate.set_value(820), run_time=1.1,
                   rate_func=smooth)
            hold(b, b.at_word("One") - 0.05)
            b.play(GrowFromEdge(pre_seg, LEFT), FadeIn(pre_lbl, shift=DOWN * 0.15), Create(pre_tick), run_time=0.6)
            hold(b, b.at_word("seven") - 0.05)
            b.play(GrowFromEdge(core_seg, LEFT), run_time=1.0)
            b.play(FadeIn(core_lbl), run_time=0.4)
            b.wait_until("added")
            b.play(FadeIn(s39, scale=1.4), FadeIn(lbl39, shift=DOWN * 0.15), Create(tick39), run_time=0.6)
            b.play(Flash(s39, color=HILITE, line_length=0.25, flash_radius=0.4), run_time=0.6)
            hold(b, b.at_word("prefix") - 0.1)
            b.play(Create(zoom), Create(zl), Create(zr), run_time=0.8)
            hold(b, b.at_word("thirteen") - 0.05)
            b.play(GrowFromEdge(zpipe, LEFT), run_time=0.5)
            b.play(FadeIn(lpipe, shift=UP * 0.1), run_time=0.3)
            hold(b, b.at_word("twenty-six") - 0.05)
            b.play(GrowFromEdge(zconst, LEFT), run_time=0.5)
            b.play(FadeIn(lconst, shift=UP * 0.1), run_time=0.3)
            b.wait(max(0.0, b.remaining() - 0.15))
            b.play(FadeOut(*[m for m in self.mobjects if not isstrip(m)]), run_time=0.4)
