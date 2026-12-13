"""S16 - Close: the three-line creed, then the end card."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403


def creed(parts, size=38):
    """parts: [(text, is_key)] -> one centred line; key phrases serif italic HILITE."""
    items = [T(t, size, HILITE, slant=ITALIC) if key else T(t, size, INK) for t, key in parts]
    return VGroup(*items).arrange(RIGHT, buff=0.16, aligned_edge=DOWN)


class S16_Close(NarratedScene):
    def construct(self):
        chain = GraphChain(with_io=False).scale(0.95).move_to([0, -2.4, 0])
        chain.set_opacity(0.3)
        kick1 = T("So, what is an ONNX file?", 34, MUTED, slant=ITALIC).move_to([0, 2.9, 0])
        kick2 = T("And what does onnx2oracle add?", 34, MUTED, slant=ITALIC).move_to([0, 2.9, 0])
        line1 = creed([("A", False), ("protocol buffer", True), ("of named tensors and nodes.", False)]).move_to([0, 1.5, 0])
        line2 = creed([("Weights are", False), ("bytes.", True), ("Edges are", False), ("names.", True)]).move_to([0, 0.4, 0])
        line3 = creed([("One graph:", False), ("string in, unit vector out.", True)]).move_to([0, -0.7, 0])

        # ---------------------------------------------------------------- b01
        with self.beat("b01") as b:
            b.play(FadeIn(kick1, shift=UP * 0.2), FadeIn(chain), run_time=0.9)
            b.wait_until("c1")
            self.play(Write(line1), run_time=1.4)
            b.wait_until("c2")
            self.play(Write(line2), chain.animate.set_opacity(0.1), run_time=1.6)
            self.play(Indicate(line2[1], color=HILITE), run_time=0.7)

        # ---------------------------------------------------------------- b02
        with self.beat("b02") as b:
            b.play(FadeOut(kick1, shift=UP * 0.2), FadeIn(kick2, shift=UP * 0.2), chain.animate.set_opacity(0.35),
                   run_time=0.8)
            flash = Line(chain.get_left(), chain.get_right(), color=PROJ, stroke_width=12)
            b.wait_until("c3")
            self.play(Write(line3), run_time=1.3)
            self.play(ShowPassingFlash(flash, time_width=0.45), run_time=1.8)
            self.play(Indicate(line3[1], color=HILITE), run_time=0.8)

        # ---------------------------------------------------------------- b03
        with self.beat("b03") as b:
            title = Mono("onnx2oracle", HEADING, PROJ).move_to([0, 2.75, 0])
            term = Terminal(["$ pip install onnx2oracle",
                             "$ onnx2oracle docker up --wait",
                             "$ onnx2oracle load all-MiniLM-L6-v2 --target local",
                             "$ onnx2oracle verify --target local"], font_size=24).move_to([0, 0.4, 0])
            lines = [term.line(i) for i in range(4)]
            term.remove(term.text)
            credits = T("Animation: Manim Community Edition \u00b7 Narration: Kokoro-82M, open-weight TTS", 24,
                        MUTED).move_to([0, -2.1, 0])
            b.play(FadeOut(kick2), FadeOut(line1), FadeOut(line2), FadeOut(line3), FadeOut(chain),
                   FadeIn(title), FadeIn(term), FadeIn(lines[0], shift=RIGHT * 0.2), run_time=0.5)
            b.wait(max(0, b.at_word("onyx") - b.elapsed()))
            self.play(FadeIn(lines[1], shift=RIGHT * 0.2), run_time=0.4)
            b.wait(max(0, b.at_word("load") - b.elapsed()))
            self.play(FadeIn(lines[2], shift=RIGHT * 0.2), run_time=0.4)
            b.wait(max(0, b.at_word("call") - b.elapsed()))
            self.play(FadeIn(lines[3], shift=RIGHT * 0.2), run_time=0.4)
            b.wait(max(0, b.at_word("data") - b.elapsed()))
            self.play(FadeIn(credits, shift=UP * 0.2), run_time=0.7)
        self.silence(3.0)
        self.play(FadeOut(*self.mobjects), run_time=1.0)
