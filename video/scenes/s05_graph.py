import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403


class NodeProtoCard:
    """A NodeProto as a card: panel, title, three key/value lines (value parts addressable)."""

    def __init__(self, op, inp, out, title="NodeProto", font=24):
        keys = [Mono(k, font, MUTED) for k in ("op_type:", "input:", "output:")]
        kg = VGroup(*keys).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        x0 = max(k.get_right()[0] for k in keys) + 0.22
        vals = []
        for k, (txt, col) in zip(keys, ((op, GRAPH), (inp, ROW), (out, ROW))):
            v = Mono(f'"{txt}"', font, col)
            v.move_to([x0 + v.width / 2, k.get_center()[1], 0])
            vals.append(v)
        self.keys, self.vals = keys, vals
        self.lines = [VGroup(k, v) for k, v in zip(keys, vals)]
        body = VGroup(*self.lines)
        self.title = T(title, 28, GRAPH, weight=BOLD)
        w = max(body.width, self.title.width) + 0.8
        h = body.height + self.title.height + 0.95
        self.panel = RoundedRectangle(corner_radius=0.15, width=w, height=h, stroke_color=GRAPH, stroke_width=2.5,
                                      fill_color=PANEL, fill_opacity=1.0)
        self.title.move_to(self.panel.get_top() + DOWN * 0.45).align_to(self.panel, LEFT).shift(RIGHT * 0.4)
        body.next_to(self.title, DOWN, buff=0.3).align_to(self.panel, LEFT).shift(RIGHT * 0.4)
        # keep value x alignment (body moved as a whole)
        self.panel.set_z_index(0)
        self.title.set_z_index(2)
        body.set_z_index(2)

    def group(self):
        return VGroup(self.panel, self.title, *self.lines)


class S05_Graph(NarratedScene):
    def construct(self):
        play_chapter_card(self, "Part 2", "Tensors and graphs")

        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            ops = ["Shape", "Gather", "Unsqueeze", "Concat", "Slice"]
            col = VGroup(*[NodeBox(o, GRAPH, font_size=22, min_width=2.0) for o in ops]).arrange(DOWN, buff=0.2)
            col.move_to([0, 0, 0])
            b.play(LaggedStart(*[FadeIn(n, shift=DOWN * 0.3) for n in col], lag_ratio=0.25), run_time=1.5)
            card = NodeProtoCard("Shape", "input_ids", "/Shape_output_0")
            card.panel.move_to([0, 0.1, 0])
            card.title.move_to(card.panel.get_top() + DOWN * 0.45).align_to(card.panel, LEFT).shift(RIGHT * 0.4)
            body = VGroup(*card.lines)
            body.next_to(card.title, DOWN, buff=0.3).align_to(card.panel, LEFT).shift(RIGHT * 0.4)
            first = col[0]
            b.play(FadeOut(VGroup(*col[1:])),
                   first.animate.move_to(card.panel.get_center()),
                   run_time=0.7)
            b.play(ReplacementTransform(first.box, card.panel), FadeOut(first.label), FadeIn(card.title),
                   run_time=0.8)
            b.wait_until("op")
            b.play(Write(card.lines[0]), run_time=0.8)
            b.wait_until("ins")
            y_in = card.lines[1].get_center()[1]
            y_out = card.lines[2].get_center()[1]
            arr_in = Arrow([-5.9, y_in, 0], [card.panel.get_left()[0] - 0.02, y_in, 0], buff=0, color=ROW,
                           stroke_width=5)
            b.play(Write(card.lines[1]), Create(arr_in), run_time=0.9)
            b.wait_until("outs")
            arr_out = Arrow([card.panel.get_right()[0] + 0.02, y_out, 0], [5.9, y_out, 0], buff=0, color=ROW,
                            stroke_width=5)
            b.play(Write(card.lines[2]), Create(arr_out), run_time=0.9)

        # ---------------------------------------------------------------- b02
        with self.beat("b02") as b:
            card1 = card.group()
            # move the whole card left and shrink; arrows fade (the out-arrow is replaced by the name match)
            b.play(FadeOut(VGroup(arr_in, arr_out)), card1.animate.scale(0.85).move_to([-3.25, 0.4, 0]),
                   run_time=1.0)
            card2 = NodeProtoCard("Gather", "/Shape_output_0", "/Gather_output_0")
            c2 = card2.group()
            # lay out card2 like card1 then scale/move
            card2.panel.move_to(ORIGIN)
            card2.title.move_to(card2.panel.get_top() + DOWN * 0.45).align_to(card2.panel, LEFT).shift(RIGHT * 0.4)
            VGroup(*card2.lines).next_to(card2.title, DOWN, buff=0.3).align_to(card2.panel, LEFT).shift(RIGHT * 0.4)
            c2.scale(0.85).move_to([3.25, 0.4, 0])
            b.wait_until("edge")
            b.play(FadeIn(c2, shift=LEFT * 0.4), run_time=0.7)
            out_v = card.vals[2]
            in_v = card2.vals[1]
            b.play(Indicate(out_v, color=HILITE), Indicate(in_v, color=HILITE), run_time=0.9)
            y1 = out_v.get_center()[1]
            y2 = in_v.get_center()[1]
            link = Arrow([card.panel.get_right()[0] + 0.05, y1, 0], [card2.panel.get_left()[0] - 0.05, y2, 0],
                         buff=0, color=GRAPH, stroke_width=6)
            b.play(Create(link), run_time=0.8)
            cap = T("same name  =  an edge", 32, INK).move_to([0, -2.2, 0])
            b.play(FadeIn(cap, shift=UP * 0.2), run_time=0.6)
            b.wait(b.until_word("Shape"))
            b.play(Indicate(card.vals[0], color=HILITE), run_time=0.7)
            b.wait_until("first")
            node0 = Mono("node[0] of 780", 24, MUTED).next_to(card.panel, DOWN, buff=0.25)
            b.play(FadeIn(node0, shift=UP * 0.2), Indicate(card.vals[1], color=HILITE), run_time=0.8)

        # ---------------------------------------------------------------- b03
        with self.beat("b03") as b:
            counter = ValueTracker(0)
            num = DecimalNumber(0, num_decimal_places=0, font_size=60, color=INK)
            num.add_updater(lambda m: m.set_value(int(round(counter.get_value()))))
            nodes_lbl = T("nodes", 40, GRAPH)
            top = VGroup(num, nodes_lbl).arrange(RIGHT, buff=0.3, aligned_edge=DOWN).move_to([0, 2.85, 0])
            num.add_updater(lambda m: m.next_to(nodes_lbl, LEFT, buff=0.3, aligned_edge=DOWN))
            mini = Mono("all-MiniLM-L6-v2  6 layers", 30, DOC).move_to([0, -0.3, 0])
            b.play(FadeOut(VGroup(card1, c2, link, cap, node0)), FadeIn(top, shift=DOWN * 0.2),
                   FadeIn(mini, shift=UP * 0.2), run_time=0.9)
            counts = FACTS["op_hist"][:6]
            n_top = sum(c for _, c in counts)
            squares = VGroup(*[Square(0.19, stroke_width=0, fill_color=GRAPH, fill_opacity=0.85) for _ in range(780)])
            squares.arrange_in_grid(20, 39, buff=0.04).move_to([0, -0.3, 0])
            groups, i = [], 0
            for _, c in counts:
                groups.append(VGroup(*squares[i:i + c]))
                i += c
            leftover = VGroup(*squares[i:])
            b.wait_until("count")
            self.play(FadeOut(mini), run_time=0.3)
            b.play(LaggedStartMap(FadeIn, squares, lag_ratio=0.004, run_time=2.4),
                   counter.animate.set_value(780).set_rate_func(linear), run_time=2.4)
            b.wait(b.until_word("Sort"))
            sort_anims = [g.animate.set_fill(GRAPH, opacity=0.95 if k % 2 == 0 else 0.5) for k, g in enumerate(groups)]
            sort_anims.append(leftover.animate.set_fill(GRAPH, opacity=0.2))
            b.play(*sort_anims, run_time=0.8)
            b.wait_until("hist")
            u, x0, bar_h = 0.035, -4.2, 0.4
            ys = [2.4 - k * 0.72 for k in range(6)]
            targets = []
            for (name, c), y in zip(counts, ys):
                for j in range(c):
                    targets.append(Rectangle(width=u, height=bar_h, stroke_width=0, fill_color=ROW,
                                             fill_opacity=0.85).move_to([x0 + (j + 0.5) * u, y, 0]))
            for sq in leftover:
                targets.append(sq.copy().set_fill(opacity=0).set_stroke(width=0, opacity=0))
            b.play(FadeOut(top), Transform(squares, VGroup(*targets)), run_time=2.2)
            bars = VGroup(*[Rectangle(width=c * u, height=bar_h, stroke_width=0, fill_color=ROW, fill_opacity=0.85)
                            .move_to([x0 + c * u / 2, y, 0]) for (_, c), y in zip(counts, ys)])
            self.remove(squares)
            self.add(bars)
            name_lbl = VGroup(*[Mono(n, 22, INK).move_to([x0 - 0.2, y, 0]) for (n, _), y in zip(counts, ys)])
            for m_, (n, _) in zip(name_lbl, counts):
                m_.move_to([x0 - 0.2 - m_.width / 2, m_.get_center()[1], 0])
            cnt_lbl = VGroup(*[Mono(str(c), 22, ROW).move_to([x0 + c * u + 0.2, y, 0]) for (_, c), y in zip(counts, ys)])
            for m_, (_, c) in zip(cnt_lbl, counts):
                m_.move_to([x0 + c * u + 0.2 + m_.width / 2, m_.get_center()[1], 0])
            b.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.15) for g in
                                 [VGroup(a, c_) for a, c_ in zip(name_lbl, cnt_lbl)]], lag_ratio=0.12), run_time=1.0)

        # ---------------------------------------------------------------- b04
        with self.beat("b04") as b:
            others = VGroup(*[VGroup(bars[k], name_lbl[k], cnt_lbl[k]) for k in range(6) if k != 5])
            b.play(others.animate.set_opacity(0.3), run_time=1.5)
            b.wait_until("matmul")
            tex = Tx("48", "=", "8", r"\times", "6", size=44, color=HILITE)
            tex.next_to(cnt_lbl[5], RIGHT, buff=0.7)
            b.play(Indicate(name_lbl[5], color=HILITE), FadeIn(tex, shift=RIGHT * 0.2), run_time=0.9)
            b.wait(b.until_word("eight"))
            b.play(Indicate(tex[2], color=INK), run_time=0.6)
            b.wait(b.until_word("six"))
            b.play(Indicate(tex[4], color=INK), run_time=0.6)
            b.wait_until("softmax")
            sm = Chip("Softmax  6", HILITE, font_size=30).move_to([-2.4, -2.4, 0])
            b.play(FadeIn(sm, scale=0.8), run_time=0.6)
            b.wait_until("erf")
            erf = Chip("Erf  6", HILITE, font_size=30).move_to([2.4, -2.4, 0])
            b.play(FadeIn(erf, scale=0.8), run_time=0.6)
            b.wait(b.until_word("GELU"))
            gelu = T("GELU", 36, PROJ).next_to(erf, DOWN, buff=0.3)
            b.play(FadeIn(gelu, shift=UP * 0.2), run_time=0.6)
            b.wait(max(0.0, b.remaining() - 0.8))
            b.play(FadeOut(*self.mobjects), run_time=0.7)
