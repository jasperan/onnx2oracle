"""S08 - Stages 1-2: download the transformer, generate the tokenizer graph."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "##s", "of", "and", "in", "##ing", "to",
         "a", "is", "for", "##ed", "was", "on", "##er", "that", "with", "as", "by", "##ly", "at", "from"]
WIN_PITCH = 0.5
WIN_ROWS = 5


def tick(b, t):
    """Hold until t seconds after the beat start."""
    b.wait(max(0.0, t - b.elapsed()))


def name_chip(text, color, size=22, filled=0.1):
    lab = Mono(text, size, color)
    box = RoundedRectangle(corner_radius=0.14, width=lab.width + 0.4, height=0.52, stroke_color=color,
                           stroke_width=2.5, fill_color=color, fill_opacity=filled)
    lab.move_to(box)
    lab.set_z_index(2)
    return VGroup(box, lab)


class S08_Tokenizer(NarratedScene):
    def construct(self):
        play_chapter_card(self, "Part 3", "The surgery")

        strip = StageStrip()

        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            b.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in strip.chips], lag_ratio=0.18),
                   run_time=1.6)
            b.wait_until("strip")
            self.play(strip.activate(1), run_time=0.6)

            card_lab = Mono("onnx/model.onnx", 24, DOC)
            card = VGroup(RoundedRectangle(corner_radius=0.12, width=card_lab.width + 0.6, height=0.9,
                                           stroke_color=DOC, stroke_width=2.5, fill_color=DOC,
                                           fill_opacity=0.12), card_lab)
            card_lab.move_to(card[0])
            card.move_to([-3.6, 0.8, 0])
            repo = T("Hugging Face repo", SMALL, MUTED).next_to(card, UP, buff=0.2)
            core = NodeBox("Transformer", DOC, font_size=30, min_width=3.2, height=1.4).move_to([3.7, 0.8, 0])
            arrow = Arrow(card.get_right() + RIGHT * 0.05, core.port_in + LEFT * 0.05, buff=0, color=MUTED,
                          stroke_width=4)
            tick(b, b.mark("prefer"))
            self.play(FadeIn(card, shift=UP * 0.2), FadeIn(repo), run_time=0.6)
            ck = check_mark(0.5, PROJ).move_to([0.05, 1.35, 0])
            self.play(Create(arrow), Create(ck), run_time=0.7)
            self.play(FadeIn(core, shift=LEFT * 0.3), run_time=0.6)
            self.play(Indicate(core.label, color=HILITE), run_time=0.8)

            tick(b, b.mark("export"))
            alt_lab = Mono("PyTorch export  opset 14", 22, MUTED)
            alt = VGroup(DashedVMobject(RoundedRectangle(corner_radius=0.12, width=alt_lab.width + 0.6,
                                                         height=0.8, stroke_color=MUTED, stroke_width=2.5),
                                        num_dashes=40), alt_lab)
            alt_lab.move_to(alt[0])
            alt.move_to([-1.9, -1.2, 0])
            dline = DashedLine(alt.get_right() + RIGHT * 0.05, core.get_bottom() + DOWN * 0.05 + LEFT * 0.6,
                               color=MUTED, stroke_width=3, dash_length=0.12)
            dline.add_tip(tip_length=0.2)
            self.play(FadeIn(alt, shift=UP * 0.2), run_time=0.6)
            self.play(Create(dline), run_time=0.6)
            self.play(Indicate(alt_lab, color=HILITE), run_time=0.7)
        hero1 = VGroup(card, repo, core, arrow, ck, alt, dline)

        # ---------------------------------------------------------------- b02
        with self.beat("b02") as b:
            self.play(FadeOut(hero1), strip.activate(2), run_time=0.7)
            code = CodeBlock(["gen_processing_models(tokenizer, opset=14)"], "js", font_size=20)
            code.move_to([1.3, 1.6, 0])
            tokjson = file_icon("tokenizer.json", DOC).move_to([-5.0, 1.5, 0])
            tick(b, b.mark("gen"))
            self.play(FadeIn(code, shift=DOWN * 0.2), FadeIn(tokjson, shift=RIGHT * 0.3), run_time=0.7)
            self.play(tokjson.animate.scale(0.5).move_to(code.get_left() + RIGHT * 0.2).set_opacity(0),
                      run_time=0.9)
            self.remove(tokjson)
            self.play(Indicate(code.text, color=HILITE), run_time=0.8)

            node = NodeBox("BertTokenizer", PROJ, font_size=36, min_width=5.0, height=1.6)
            node.move_to([0, -0.55, 0])
            tag = name_chip("ai.onnx.contrib", GRAPH, 22).next_to(node, UP, buff=0.2).align_to(node, RIGHT)
            cap = Mono("1 node  231,881 bytes", 26, ROW).next_to(node, DOWN, buff=0.35)
            down = Arrow(code.get_bottom() + LEFT * 2.2, node.get_top() + LEFT * 1.8, buff=0.1, color=MUTED,
                         stroke_width=4)
            tick(b, b.mark("one") - 1.3)
            self.play(Create(down), run_time=0.8)
            tick(b, b.mark("one"))
            self.play(FadeIn(node, scale=0.85), run_time=0.7)
            self.play(FadeIn(tag, shift=DOWN * 0.15), FadeIn(cap, shift=UP * 0.15), run_time=0.6)
            self.play(Indicate(node.label, color=HILITE), run_time=0.8)
        tok_group = VGroup(node, tag)

        # ---------------------------------------------------------------- b03
        with self.beat("b03") as b:
            target = [-3.9, 1.5, 0]
            tag_c = [target[0] + 1.75 - tag.width * 0.7 / 2, 1.5 + 0.56 + 0.12 + 0.18, 0]
            self.play(FadeOut(code), FadeOut(down), FadeOut(cap),
                      node.animate.scale(0.7).move_to(target), tag.animate.scale(0.7).move_to(tag_c),
                      run_time=0.9)

            attr_lab = Mono("vocab_file  231,507 bytes", 20, GRAPH)
            attr = VGroup(RoundedRectangle(corner_radius=0.12, width=attr_lab.width + 0.8, height=0.55,
                                           stroke_color=GRAPH, stroke_width=2.5, fill_color=GRAPH,
                                           fill_opacity=0.15), attr_lab)
            attr_lab.move_to(attr[0])
            attr.move_to([-3.9, 0.25, 0])
            link = Line(node.get_bottom(), attr.get_top(), color=GRAPH, stroke_width=3)

            frame = Rectangle(width=3.0, height=2.5, stroke_color=FAINT, stroke_width=2).move_to([-3.9, -1.9, 0])
            ytop = -0.9
            ybot = -2.9
            ent = VGroup(*[Mono(s, 22, INK) for s in VOCAB])
            tr = ValueTracker(0.0)

            def ent_update(g):
                t = tr.get_value()
                for i, m in enumerate(g):
                    p = t - i
                    y = ybot + p * WIN_PITCH
                    m.move_to([-3.9, y, 0])
                    a = 0.0
                    if 0.0 <= p <= WIN_ROWS - 1:
                        a = min(1.0, p / 0.4, (WIN_ROWS - 1 - p) / 0.4)
                    m.set_opacity(max(0.0, a))
            ent.add_updater(ent_update)
            ent_update(ent)

            cnt_tr = ValueTracker(0.0)
            counter = DecimalNumber(0, num_decimal_places=0, font_size=48, color=ROW)
            counter.add_updater(lambda m: m.set_value(cnt_tr.get_value()).move_to([-1.2, -1.9, 0]))
            cap2 = T("word pieces", SMALL, MUTED).move_to([-1.2, -2.55, 0])

            tick(b, b.mark("vocab"))
            self.play(FadeIn(attr, shift=UP * 0.15), Create(link), run_time=0.5)
            self.play(Indicate(attr_lab, color=HILITE), FadeIn(frame), run_time=0.5)
            self.add(ent, counter)
            run = b.until("outs") - 0.3
            self.play(tr.animate.set_value(25.5), cnt_tr.animate.set_value(30522),
                      FadeIn(cap2), run_time=run, rate_func=linear)
            ent.clear_updaters()
            counter.clear_updaters()
            counter.set_value(30522).move_to([-1.2, -1.9, 0])
            self.play(Indicate(counter, color=HILITE, scale_factor=1.1), run_time=0.6)

            port_names = ["input_ids", "token_type_ids", "attention_mask", "offset_mapping"]
            ports, parrows = VGroup(), VGroup()
            for i, nm in enumerate(port_names):
                col = MUTED if nm == "offset_mapping" else PROJ
                ch = name_chip(nm, col, 22)
                ch.move_to([0, 2.15 - 0.65 * i, 0]).align_to([1.6, 0, 0], LEFT)
                ar = Arrow(node.port_out, ch[0].get_left(), buff=0.05, color=col, stroke_width=3,
                           max_tip_length_to_length_ratio=0.2)
                ports.add(ch)
                parrows.add(ar)
            tick(b, b.mark("outs"))
            self.play(LaggedStart(*[AnimationGroup(Create(a), FadeIn(c, shift=RIGHT * 0.2))
                                    for a, c in zip(parrows, ports)], lag_ratio=0.25), run_time=1.6)

            def ids_row(label, col, y):
                lab = Mono(label, 22, col)
                row = Mono("101 1996 4248 2829 4419 102", 22, ROW)
                row.move_to([3.5, y, 0])
                lab.next_to(row, LEFT, buff=0.3)
                return VGroup(lab, row)

            r1 = ids_row("HF", DOC, -1.4)
            r2 = ids_row("ONNX", PROJ, -2.3)
            eq = Tx("=", size=52, color=PROJ).move_to([3.5, -1.85, 0])
            tick(b, b.at_word("Same"))
            self.play(FadeIn(r1, shift=UP * 0.15), run_time=0.5)
            self.play(FadeIn(r2, shift=UP * 0.15), run_time=0.5)
            self.play(Write(eq), run_time=0.5)
            self.play(Indicate(eq, color=HILITE), run_time=0.6)
        hero3 = VGroup(tok_group, attr, link, frame, ent, counter, cap2, ports, parrows, r1, r2, eq)

        # ---------------------------------------------------------------- b04
        with self.beat("b04", tail=0.5) as b:
            self.play(FadeOut(hero3), run_time=0.7)
            mp = name_chip("MPNetTokenizerFast", DOC, 24)
            mp.move_to([-3.8, 1.2, 0])
            self.play(FadeIn(mp, shift=RIGHT * 0.3), run_time=0.6)
            tick(b, b.mark("mpnet"))
            a1 = Arrow(mp.get_right() + RIGHT * 0.05, [1.0, 1.2, 0], buff=0, color=MUTED, stroke_width=4)
            self.play(Create(a1), Indicate(mp[1], color=HILITE), run_time=0.8)
            stamp = Stamp("ValueError", HOT, size=36, angle=-6 * DEGREES).move_to([2.8, 1.2, 0])
            tick(b, b.at_word("error"))
            self.play(FadeIn(stamp, scale=1.4), run_time=0.4)

            bf = name_chip("BertTokenizerFast", PROJ, 24).move_to([-0.6, -1.7, 0])
            nbox = NodeBox("BertTokenizer", PROJ, font_size=26, min_width=3.2, height=1.1).move_to([4.2, -1.7, 0])
            curved = CurvedArrow(stamp.get_bottom() + DOWN * 0.1, bf.get_top() + UP * 0.05, angle=TAU / 10,
                                 color=PROJ, stroke_width=4)
            tick(b, b.mark("fallback"))
            self.play(Create(curved), run_time=0.8)
            tick(b, b.at_word("BertTokenizerFast"))
            self.play(FadeIn(bf, shift=UP * 0.2), run_time=0.5)
            a2 = Arrow(bf.get_right() + RIGHT * 0.05, nbox.port_in + LEFT * 0.05, buff=0, color=PROJ, stroke_width=4)
            self.play(Create(a2), FadeIn(nbox, shift=LEFT * 0.2), run_time=0.8)
            vc = T("same word piece vocabulary", SMALL, MUTED).next_to(a2, DOWN, buff=0.4)
            tick(b, b.at_word("same"))
            self.play(FadeIn(vc, shift=UP * 0.15), run_time=0.5)
            self.play(Indicate(bf[1], color=HILITE), run_time=0.7)
            tick(b, b.duration - 0.2)
            self.play(FadeOut(*self.mobjects), run_time=0.6)
