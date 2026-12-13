import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403


def folder_card():
    """Hugging Face repo card. Returns (card VGroup, dict of file-line Mono mobs)."""
    t1 = Mono("sentence-transformers/", 22, DOC)
    t2 = Mono("all-MiniLM-L6-v2", 22, DOC)
    title = VGroup(t1, t2).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
    names = ["onnx/model.onnx", "tokenizer.json", "vocab.txt", "config.json", "model.safetensors"]
    files = {n: Mono(n, 24, INK) for n in names}
    col = VGroup(*files.values()).arrange(DOWN, buff=0.2, aligned_edge=LEFT)
    rule_w = max(title.width, col.width)
    rule = Line(LEFT * rule_w / 2, RIGHT * rule_w / 2, color=DOC, stroke_width=1.5)
    inner = VGroup(title, rule, col).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
    rule.align_to(inner, LEFT)
    panel = RoundedRectangle(corner_radius=0.18, width=inner.width + 0.7, height=inner.height + 0.6,
                             stroke_color=DOC, stroke_width=3, fill_color=PANEL, fill_opacity=1)
    inner.move_to(panel)
    card = VGroup(panel, title, rule, col)
    return card, files


class S01_TheGap(NarratedScene):
    def construct(self):
        # ------------------------------------------------------------ b01
        with self.beat("b01") as b:
            card, files = folder_card()
            panel, title, rule, col = card
            card.move_to([0, 0, 0])
            self.play(FadeIn(panel), Write(title), Create(rule), run_time=0.8)
            for m in files.values():
                self.play(Write(m), run_time=0.35)
            b.wait_until("onnx")
            hl1 = files["onnx/model.onnx"]
            r1 = SurroundingRectangle(hl1, color=HILITE, buff=0.08, stroke_width=3)
            self.play(Create(r1), hl1.animate.set_color(HILITE), run_time=0.5)
            self.play(Indicate(hl1, color=HILITE), run_time=0.6)
            b.wait_until("tok")
            h2 = VGroup(files["tokenizer.json"], files["vocab.txt"])
            r2 = VGroup(*[SurroundingRectangle(m, color=HILITE, buff=0.08, stroke_width=3) for m in h2])
            py = Chip("Python", DOC, filled=False, font_size=SMALL)
            py.next_to(panel, RIGHT, buff=0.5).set_y(h2.get_center()[1])
            self.play(Create(r2), h2.animate.set_color(HILITE), FadeIn(py, shift=LEFT * 0.3), run_time=0.6)
            self.play(Indicate(py.label, color=HILITE), run_time=0.6)
            b.wait(0.0)

        # ------------------------------------------------------------ b02
        with self.beat("b02") as b:
            tgt_scale = 0.85
            self.play(FadeOut(r1), FadeOut(r2), FadeOut(py), hl1.animate.set_color(INK),
                      h2.animate.set_color(INK), run_time=0.4)
            self.play(card.animate.scale(tgt_scale).move_to([-4.5, 1.85, 0]), run_time=0.9)
            DY = -1.25
            tf = NodeBox("Transformer", DOC, font_size=22, height=2.0).move_to([-1.2, DY, 0])
            self.play(FadeIn(tf, shift=LEFT * 0.3), run_time=0.7)
            b.wait(max(0, b.at_word("text") - b.elapsed()))
            ids = ["input_ids", "attention_mask", "token_type_ids"]
            ys = [DY + 0.85, DY, DY - 0.85]
            labs, arrs = [], []
            for n, y in zip(ids, ys):
                name = Mono(n, 20, INK)
                typ = Mono("int64[batch, seq]", 20, ROW)
                lab = VGroup(name, typ).arrange(DOWN, buff=0.04, aligned_edge=LEFT)
                lab.move_to([-6.35 + lab.width / 2, y, 0])
                labs.append(lab)
                arrs.append(Arrow([-3.45, y, 0], [tf.box.get_left()[0] - 0.02, y, 0], buff=0, color=MUTED,
                                  stroke_width=3, max_tip_length_to_length_ratio=0.3))
            b.wait(max(0, b.until("ids") - 0.0))
            self.play(LaggedStart(*[Create(a) for a in arrs], lag_ratio=0.15),
                      LaggedStart(*[FadeIn(l[1], shift=RIGHT * 0.2) for l in labs], lag_ratio=0.15), run_time=0.6)
            for lab, w in zip(labs, ["token", "attention", "token"]):
                occ = 2 if lab is labs[2] else 1
                b.wait(max(0, b.at_word(w, occ) - b.elapsed() - 0.15))
                self.play(FadeIn(lab[0], shift=RIGHT * 0.2), run_time=0.4)
            b.wait_until("hidden")
            oarr = Arrow(tf.box.get_right() + RIGHT * 0.02, tf.box.get_right() + RIGHT * 1.2, buff=0, color=ROW,
                         stroke_width=4, max_tip_length_to_length_ratio=0.3)
            oname = Mono("last_hidden_state", 20, INK)
            otyp = Mono("float32[batch, seq, 384]", 20, ROW)
            olab = VGroup(oname, otyp).arrange(DOWN, buff=0.04, aligned_edge=LEFT)
            olab.next_to(oarr, RIGHT, buff=0.2)
            self.play(Create(oarr), FadeIn(olab, shift=RIGHT * 0.3), run_time=0.7)
            b.wait(max(0, b.at_word("every") - b.elapsed()))
            self.play(Indicate(otyp, color=HILITE), run_time=0.8)

        # ------------------------------------------------------------ b03
        with self.beat("b03") as b:
            db = oracle_db().move_to([5.1, DY, 0])
            self.play(*[FadeOut(m) for m in [*labs, *arrs, oarr, olab]], FadeIn(db, shift=LEFT * 0.4), run_time=0.9)
            sarr = Arrow([3.8, DY + 0.5, 0], [1.7, DY + 0.5, 0], buff=0, color=ROW, stroke_width=4,
                         max_tip_length_to_length_ratio=0.3)
            slab = Mono("'hello world'", 20, ROW).next_to(sarr, UP, buff=0.12)
            b.wait_until("sql")
            self.play(Create(sarr), FadeIn(slab, shift=LEFT * 0.3), run_time=0.7)
            tfx = tf.box.get_right()[0]
            gy = DY + 0.5
            gap = VGroup(DashedLine([1.7, gy, 0], [tfx, gy, 0], color=HOT, stroke_width=4, dash_length=0.12),
                         Line([1.7, gy - 0.18, 0], [1.7, gy + 0.18, 0], color=HOT, stroke_width=4),
                         Line([tfx, gy - 0.18, 0], [tfx, gy + 0.18, 0], color=HOT, stroke_width=4))
            gcap = T("string is not int64", SMALL, HOT).move_to([(1.7 + tfx) / 2, 0.15 + 0.0, 0])
            gcap.set_x((1.7 + tfx) / 2 + 0.2)
            b.wait(max(0, b.at_word("string") - b.elapsed()))
            self.play(Create(gap), FadeIn(gcap, shift=DOWN * 0.15), run_time=0.7)
            rarr = Arrow([tfx + 0.05, DY - 0.55, 0], [3.8, DY - 0.55, 0], buff=0, color=PROJ, stroke_width=4,
                         max_tip_length_to_length_ratio=0.2)
            rlab = Mono("float32[384]", 20, PROJ).next_to(rarr, DOWN, buff=0.12)
            b.wait_until("one")
            self.play(Create(rarr), FadeIn(rlab, shift=RIGHT * 0.3), run_time=0.8)
            b.wait(max(0, b.at_word("Nothing") - b.elapsed()))
            self.play(ShowPassingFlash(rarr.copy().set_color(HILITE).set_stroke(width=8), time_width=0.6),
                      Indicate(rlab, color=HILITE), run_time=1.0)

        # ------------------------------------------------------------ b04
        with self.beat("b04", tail=1.0) as b:
            self.play(*[FadeOut(m) for m in [card, sarr, slab, gap, gcap, rarr, rlab]],
                      tf.animate.move_to([-4.6, DY + 1.25, 0]), db.animate.move_to([4.6, DY + 1.25, 0]),
                      run_time=0.9)
            chips = [Chip(t, HOT, filled=False, font_size=SMALL + 4) for t in ["tokenize", "pool", "normalize"]]
            VGroup(*chips).arrange(RIGHT, buff=0.35).move_to([0, 0, 0])
            for ch, w, occ in zip(chips, ["Tokenize", "Pool", "Normalize"], [1, 1, 1]):
                b.wait(max(0, b.at_word(w) - b.elapsed()))
                self.play(FadeIn(ch, shift=DOWN * 0.3), run_time=0.5)
            b.wait(max(0, b.at_word("all") - b.elapsed() - 0.1))
            self.play(Circumscribe(VGroup(*chips), color=HILITE, buff=0.2), run_time=0.6)
            b.wait_until("contract")

            chain = GraphChain()
            chain.move_to([0, -0.2, 0])
            targets = {"tokenize": "tok", "pool": "pool", "normalize": "l2"}
            nodes = VGroup(*[chain.node(k) for k in chain.order])
            self.play(FadeOut(tf), FadeOut(db),
                      *[ch.animate.set_color(PROJ).next_to(chain.node(k), UP, buff=bf)
                        for ch, k, bf in zip(chips, targets.values(), [0.5, 0.5, 1.25])],
                      LaggedStart(*[FadeIn(n, shift=UP * 0.2) for n in nodes], lag_ratio=0.12),
                      LaggedStart(*[Create(a) for a in chain.arrows], lag_ratio=0.12),
                      run_time=1.0)
            lights = [Indicate(chain.node(k).label, color=HILITE) for k in targets.values()]
            self.play(*lights, run_time=0.8)
            b.wait(max(0, b.at_word("pre") - b.elapsed()))
            self.play(FadeIn(chain.in_label, shift=UP * 0.2), run_time=0.5)
            self.play(Indicate(chain.in_label[0], color=HILITE), run_time=0.6)
            b.wait(max(0, b.at_word("embedding") - b.elapsed() - 0.15))
            self.play(FadeIn(chain.out_label, shift=UP * 0.2), run_time=0.5)
            self.play(Indicate(chain.out_label[0], color=HILITE), run_time=0.6)
        self.play(FadeOut(*self.mobjects), run_time=1.0)
