"""S15 - Limits: WordPiece vs SentencePiece, the seven presets, one round trip per document."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

EMB_PRESETS = ["all-MiniLM-L6-v2  384", "all-MiniLM-L12-v2  384", "all-mpnet-base-v2  768",
               "bge-small-en-v1.5  384", "nomic-embed-text-v1  768"]
RR_PRESETS = ["ms-marco-MiniLM-L-6-v2", "ms-marco-MiniLM-L-12-v2"]
CARD_Y = 0.4


def tok_card(title, color, x):
    panel = RoundedRectangle(corner_radius=0.2, width=5.7, height=3.4, stroke_color=color, stroke_width=3,
                             fill_color=PANEL, fill_opacity=1).move_to([x, CARD_Y, 0])
    ttl = T(title, 40, color).move_to(panel.get_center() + UP * 1.1)
    return panel, ttl


class S15_Limits(NarratedScene):
    def construct(self):
        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            header = SectionHeader("Limits")
            op = NodeBox("BertTokenizer", PROJ, font_size=24, min_width=3.0).move_to([-3.15, 2.8, 0])
            wp_panel, wp_title = tok_card("WordPiece", PROJ, -3.15)
            sp_panel, sp_title = tok_card("SentencePiece", HOT, 3.15)
            b.play(Write(header), FadeIn(op, shift=DOWN * 0.3), run_time=0.7)
            self.play(Create(wp_panel), run_time=0.6)
            b.wait(max(0, b.at_word("states") - b.elapsed()))
            self.play(Create(sp_panel), run_time=0.6)

            wp_tokens = VGroup(Mono("[UNK]", 28, PROJ), Mono("[CLS]", 28, PROJ), Mono("##ing", 28, PROJ))
            wp_tokens.arrange(RIGHT, buff=0.4).move_to(wp_panel.get_center() + UP * 0.25)
            wp_ok = VGroup(T("supported", 30, PROJ), check_mark(0.4)).arrange(RIGHT, buff=0.25)
            wp_ok.move_to(wp_panel.get_center() + DOWN * 1.05)
            arrow = Arrow(op.box.get_bottom(), wp_panel.get_top(), buff=0.06, color=PROJ, stroke_width=3,
                          max_tip_length_to_length_ratio=0.5)
            b.wait_until("wordpiece")
            self.play(Write(wp_title), Create(arrow), run_time=0.8)
            self.play(FadeIn(wp_tokens, shift=UP * 0.2), run_time=0.6)
            self.play(FadeIn(wp_ok, shift=UP * 0.2), run_time=0.5)

            sp_tokens = VGroup(Mono("<unk>", 28, HOT), Mono("\u2581the", 28, HOT))
            sp_tokens.arrange(RIGHT, buff=0.5).move_to(sp_panel.get_center() + UP * 0.25)
            names = VGroup(Mono("XLM-R", 24, MUTED), Mono("multilingual-e5", 24, MUTED)).arrange(RIGHT, buff=0.5)
            names.move_to(sp_panel.get_center() + DOWN * 0.55)
            no_unk = T("no [UNK] token", 30, HOT).move_to(sp_panel.get_center() + DOWN * 1.2)
            b.wait_until("sp")
            self.play(Write(sp_title), run_time=0.6)
            self.play(FadeIn(sp_tokens, shift=UP * 0.2), run_time=0.6)
            b.wait(max(0, b.at_word("XLM-RoBERTa") - b.elapsed()))
            self.play(FadeIn(names[0], shift=UP * 0.2), run_time=0.5)
            b.wait(max(0, b.at_word("multilingual") - b.elapsed()))
            self.play(FadeIn(names[1], shift=UP * 0.2), run_time=0.5)

            b.wait_until("unk")
            self.play(Indicate(wp_tokens[0], color=HILITE, scale_factor=1.3), FadeIn(no_unk, shift=UP * 0.2),
                      run_time=0.9)
            stamp = Stamp("NotImplementedError", HOT, size=34).move_to([3.15, -1.95, 0])
            b.wait(max(0, b.at_word("not") - b.elapsed()))
            self.play(FadeIn(stamp, scale=1.4), run_time=0.5)
        b01_all = [header, op, wp_panel, wp_title, wp_tokens, wp_ok, arrow, sp_panel, sp_title, sp_tokens,
                   names, no_unk, stamp]

        # ---------------------------------------------------------------- b02
        with self.beat("b02") as b:
            b.play(FadeOut(*b01_all), run_time=0.7)
            cap = T("Seven curated presets", 40, INK).move_to([0, 2.85, 0])
            self.play(Write(cap), run_time=1.0)
            emb = [Chip(t, PROJ, font_size=30) for t in EMB_PRESETS]
            xs = [-3.25, 3.25, -3.25, 3.25, 0]
            ys = [1.85, 1.85, 1.0, 1.0, 0.15]
            for c, x, y in zip(emb, xs, ys):
                c.move_to([x, y, 0])
            rr = [Chip(t, ROW, font_size=30) for t in RR_PRESETS]
            for c, x in zip(rr, [-3.25, 3.25]):
                c.move_to([x, -0.85, 0])
            b.wait_until("emb")
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in emb], lag_ratio=0.35), run_time=3.2)
            b.wait_until("rr")
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in rr], lag_ratio=0.4), run_time=1.0)
            b.wait(max(0, b.at_word("Any") - b.elapsed()))
            self.play(*[c.animate.fade_to(0.35) for c in emb + rr], run_time=0.8)
            term = Terminal(["$ onnx2oracle load --from-huggingface BAAI/bge-base-en-v1.5 \\",
                             "  --pooling cls --normalize --dims 768 --name BGE_BASE_EN_V1_5"],
                            font_size=22).move_to([0, -2.55, 0])
            term.line(1).set_color(INK)
            lines = [term.line(0), term.line(1)]
            term.remove(term.text)
            b.wait_until("hf")
            self.play(FadeIn(term), run_time=0.5)
            self.play(FadeIn(lines[0], shift=RIGHT * 0.2), run_time=0.4)
            self.play(FadeIn(lines[1], shift=RIGHT * 0.2), run_time=0.4)
        b02_all = [cap] + emb + rr + [term] + lines

        # ---------------------------------------------------------------- b03
        with self.beat("b03") as b:
            b.play(FadeOut(*b02_all), run_time=0.6)
            client = ConsumerIcon("app", "client", color=MUTED).scale(1.4).move_to([-5.0, 0.5, 0])
            db = oracle_db(0.9).move_to([4.9, 0.5, 0])
            self.play(FadeIn(client, shift=RIGHT * 0.3), FadeIn(db, shift=LEFT * 0.3), run_time=0.7)
            x0, x1 = -3.8, 3.4
            pairs = []
            b.wait_until("trip")
            for i, y in enumerate([1.7, 0.5, -0.7], start=1):
                lab = Mono(f"PREDICTION(q, d_{i})", 22, PROJ).move_to([(x0 + x1) / 2, y + 0.5, 0])
                req = Arrow([x0, y + 0.1, 0], [x1, y + 0.1, 0], buff=0, color=PROJ, stroke_width=4,
                            max_tip_length_to_length_ratio=0.1)
                res = Arrow([x1, y - 0.2, 0], [x0, y - 0.2, 0], buff=0, color=ROW, stroke_width=4,
                            max_tip_length_to_length_ratio=0.1)
                self.play(FadeIn(lab), Create(req), run_time=0.45)
                self.play(Create(res), run_time=0.4)
                pairs += [lab, req, res]
            kchip = Chip("K up to 100", PROJ, font_size=28).move_to([-3.0, -2.3, 0])
            b.wait(max(0, b.at_word("top") - b.elapsed()))
            self.play(FadeIn(kchip, shift=UP * 0.2), run_time=0.6)
            million = Chip("a million rows", HOT, font_size=28).move_to([2.3, -2.3, 0])
            cross = cross_mark(0.4).next_to(million, RIGHT, buff=0.25)
            b.wait(max(0, b.at_word("scoring") - b.elapsed()))
            self.play(FadeIn(million, shift=UP * 0.2), Create(cross), run_time=0.6)
        self.play(FadeOut(*self.mobjects), run_time=0.8)
