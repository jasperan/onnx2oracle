"""S12_Load: one PL/SQL call, the metadata JSON, idempotent load, seven preflight checks."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from scenes._shared import *  # noqa: E402,F401,F403

PLSQL = [
    "BEGIN",
    "  DBMS_VECTOR.LOAD_ONNX_MODEL(",
    "    model_name => :model_name,",
    "    model_data => :model_data,",
    "    metadata   => JSON(:metadata));",
    "END;",
]
JSON_LINES = [
    "{",
    '  "function": "embedding",',
    '  "embeddingOutput": "embedding",',
    '  "input": {"pre_text": ["DATA"]}',
    "}",
]
CHECKS = [
    "connect",
    "database version",
    "DBMS_VECTOR package",
    "VECTOR_EMBEDDING function",
    "CREATE MINING MODEL privilege",
    "EXECUTE on DBMS_VECTOR",
    "mining model catalog",
]


def wt(b, t):
    """Hold until t seconds after the beat start (no-op if already past)."""
    d = t - b.elapsed()
    if d > 0.04:
        b.wait(d)


def folder_icon(color=HOT, w=1.1):
    h = w * 0.72
    body = Rectangle(width=w, height=h, stroke_color=color, stroke_width=3, fill_color=color, fill_opacity=0.12)
    tab = Rectangle(width=w * 0.4, height=h * 0.2, stroke_color=color, stroke_width=3, fill_color=color,
                    fill_opacity=0.12).next_to(body, UP, buff=0).align_to(body, LEFT)
    return VGroup(body, tab)


def span_box(chars, color, buff=0.06):
    r = SurroundingRectangle(chars, color=color, buff=buff, stroke_width=2.5, corner_radius=0.06)
    r.set_fill(color, opacity=0.16)
    return r


class S12_Load(NarratedScene):
    def construct(self):
        play_chapter_card(self, "Part 4", "Into Oracle")
        self.beat_load_call()
        self.beat_metadata()
        self.beat_idempotent()
        self.beat_preflight()

    # ------------------------------------------------------------------ b01
    def beat_load_call(self):
        with self.beat("b01") as b:
            icon = file_icon("ALL_MINILM_L6_V2.onnx", width=1.3).move_to([-4.2, -1.75, 0])
            db = oracle_db().move_to([4.4, -1.75, 0])
            route = DashedLine(icon[0].get_right() + RIGHT * 0.3, db.get_left() + LEFT * 0.2, color=FAINT,
                               stroke_width=2, dash_length=0.12)
            route.set_y(icon[0].get_center()[1])
            b.play(FadeIn(icon, shift=RIGHT * 0.3), FadeIn(db, shift=LEFT * 0.3), run_time=0.9)
            code = CodeBlock(PLSQL, "sql", font_size=24).scale(1.1).move_to([-0.9, 1.35, 0])
            b.play(Create(route), FadeIn(code.panel), run_time=0.8)
            wt(b, b.mark("call"))
            b.play(LaggedStart(*[FadeIn(code.line(i), shift=RIGHT * 0.2) for i in range(code.n_lines)],
                               lag_ratio=0.18), run_time=1.0)
            # DBMS_VECTOR.LOAD_ONNX_MODEL named: DB, VECTOR, LOAD ONNX MODEL
            wt(b, b.at_word("load") - 0.1)
            b.play(Indicate(code.line(1), color=HILITE), run_time=0.9)

            # the bytes: highlight the bind variable, then stream
            wt(b, b.at_word("bytes", 2) - 0.1)
            b.play(Indicate(icon[2], color=HILITE), run_time=0.6)
            data_chars = code.chars(3, 18, 29)
            box = span_box(data_chars, ROW)
            box.set_z_index(0)
            stream_y = icon[0].get_center()[1]
            x0, x1 = icon[0].get_right()[0] + 0.25, db.get_left()[0] + 0.1
            squares = VGroup(*[Square(0.2, stroke_width=0, fill_color=ROW, fill_opacity=1) for _ in range(15)])
            phase = [0.0]
            life = 2.4

            def run_stream(m, dt):
                phase[0] += dt / life
                n = len(m)
                for i, sq in enumerate(m):
                    u = (phase[0] + i / n) % 1
                    sq.move_to([x0 + (x1 - x0) * u, stream_y, 0])
                    a = min(1.0, u / 0.08) * min(1.0, (1 - u) / 0.12)
                    sq.set_fill(ROW, opacity=max(0.0, a))

            run_stream(squares, 0)
            squares.add_updater(run_stream)
            size_lbl = Mono("90,714,721 bytes", 20, ROW).move_to([(x0 + x1) / 2, stream_y - 0.55, 0])
            wt(b, b.mark("bind"))
            data_chars.set_color(ROW)
            self.add(squares)
            b.play(FadeIn(box, scale=1.1), data_chars.animate.set_color(ROW), FadeIn(size_lbl, shift=UP * 0.2),
                   run_time=0.6)

            # no file staged on the database server
            folder = folder_icon().move_to([5.2, 0.5, 0])
            x_mark = cross_mark(0.8, HOT, 7).move_to(folder)
            staged = T("staged", LABEL, HOT).next_to(folder, DOWN, buff=0.2)
            wt(b, b.at_word("staged") - 0.15)
            b.play(FadeIn(folder, shift=DOWN * 0.2), FadeIn(staged, shift=UP * 0.1), run_time=0.45)
            b.play(Create(x_mark), run_time=0.4)
            wt(b, b.duration - 0.05)
            squares.remove_updater(run_stream)

    # ------------------------------------------------------------------ b02
    def beat_metadata(self):
        with self.beat("b02") as b:
            self.play(FadeOut(*self.mobjects), run_time=0.5)
            js = CodeBlock(JSON_LINES, "json", font_size=26).move_to([2.2, 0.2, 0])
            b.play(FadeIn(js, shift=UP * 0.3), run_time=1.0)

            hl = js.highlight(1, color=HILITE)
            hl.set_z_index(0)
            wt(b, b.mark("func"))
            b.play(FadeIn(hl, scale=1.05), run_time=0.4)

            wt(b, b.mark("out"))
            emb = VGroup(Mono("embedding", 24, PROJ), Mono("float32[384]", 22, MUTED)).arrange(DOWN, buff=0.1)
            emb.move_to([-4.7, 1.9, 0])
            ar_emb = Arrow(emb.get_right() + RIGHT * 0.1, [js.panel.get_left()[0] - 0.05, js.line(2).get_center()[1] + 0.03, 0], buff=0.05,
                           color=GRAPH, stroke_width=4, max_tip_length_to_length_ratio=0.15)
            b.play(hl.animate.move_to(js.highlight(2)), FadeIn(emb, shift=RIGHT * 0.2), Create(ar_emb),
                   run_time=0.7)

            wt(b, b.mark("in"))
            pre = VGroup(Mono("pre_text", 24, PROJ), Mono("string[1]", 22, MUTED)).arrange(DOWN, buff=0.1)
            pre.move_to([-4.7, -1.9, 0])
            ar_pre = Arrow(pre.get_right() + RIGHT * 0.1, [js.panel.get_left()[0] - 0.05, js.line(3).get_center()[1] + 0.03, 0], buff=0.05,
                           color=GRAPH, stroke_width=4, max_tip_length_to_length_ratio=0.15)
            b.play(hl.animate.move_to(js.highlight(3)), FadeIn(pre, shift=RIGHT * 0.2), Create(ar_pre),
                   run_time=0.7)

            wt(b, b.at_word("data") - 0.1)
            d0 = JSON_LINES[3].index("DATA")
            b.play(Indicate(js.chars(3, d0, d0 + 4), color=ROW, scale_factor=1.3), run_time=0.8)
            wt(b, b.duration - 0.05)

    # ------------------------------------------------------------------ b03
    def beat_idempotent(self):
        with self.beat("b03", tail=0.85) as b:
            self.play(FadeOut(*self.mobjects), run_time=0.5)
            head = T("idempotent", HEADING, INK).move_to([0, 2.75, 0])
            wt(b, b.at_word("idempotent") - 0.1)
            b.play(Write(head), run_time=1.0)

            table = RowTable(["model_name", "mining_function"], [["ALL_MINILM_L6_V2", "EMBEDDING"]],
                             font_size=30).move_to([0, 0.95, 0])
            title = Mono("user_mining_models", 26, ROW).next_to(table, UP, buff=0.18).align_to(table, LEFT)
            wt(b, b.mark("catalog"))
            b.play(FadeIn(table, shift=UP * 0.2), FadeIn(title, shift=DOWN * 0.1), run_time=0.7)

            wt(b, b.at_word("exists") - 0.1)
            b.play(Indicate(table.cell(0, 0), color=HILITE), run_time=0.7)

            c1 = Chip("exists", MUTED, font_size=28)
            c2 = Chip("skip", MUTED, font_size=28)
            arr = Arrow(LEFT * 0.4, RIGHT * 0.4, color=MUTED, buff=0, stroke_width=4)
            skip = VGroup(c1, arr, c2).arrange(RIGHT, buff=0.25).move_to([0, -0.7, 0])
            wt(b, b.at_word("nothing") - 0.1)
            b.play(FadeIn(c1, shift=RIGHT * 0.2), Create(arr), FadeIn(c2, shift=RIGHT * 0.2), run_time=0.7)

            force = NodeBox("--force", HOT, 26)
            drop = NodeBox("DROP_ONNX_MODEL", ROW, 26)
            load = NodeBox("LOAD_ONNX_MODEL", ROW, 26)
            a1 = Arrow(LEFT * 0.3, RIGHT * 0.3, color=MUTED, buff=0, stroke_width=4)
            a2 = Arrow(LEFT * 0.3, RIGHT * 0.3, color=MUTED, buff=0, stroke_width=4)
            chain = VGroup(force, a1, drop, a2, load).arrange(RIGHT, buff=0.22).move_to([0, -2.2, 0])
            wt(b, b.mark("force"))
            b.play(FadeIn(force, shift=UP * 0.2), c1.animate.fade_to(0.4), c2.animate.fade_to(0.4), arr.animate.set_opacity(0.4), run_time=0.5)
            wt(b, b.at_word("drops") - 0.1)
            b.play(Create(a1), FadeIn(drop, shift=RIGHT * 0.2), run_time=0.5)
            b.play(Indicate(table.row(0), color=HOT), run_time=0.7)
            wt(b, b.at_word("old") - 0.1)
            b.play(Create(a2), FadeIn(load, shift=RIGHT * 0.2), run_time=0.5)
            wt(b, b.duration - 0.05)

    # ------------------------------------------------------------------ b04
    def beat_preflight(self):
        with self.beat("b04", tail=0.2) as b:
            self.play(FadeOut(*self.mobjects), run_time=0.5)
            head = Mono("preflight", 32, PROJ).move_to([-4.6, 3.0, 0])
            b.play(FadeIn(head, shift=DOWN * 0.2), run_time=0.6)

            rows = VGroup(*[Mono(t, 26, INK) for t in CHECKS])
            rows.arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([0, 0.0, 0])
            rows.align_to([-6.2, 0, 0], LEFT)
            rows.set_y(-0.1)
            tick_x = rows.get_right()[0] + 0.55
            ticks = [check_mark(0.46).move_to([tick_x, r.get_center()[1], 0]) for r in rows]
            wt(b, b.mark("seven"))
            b.play(LaggedStart(*[FadeIn(r, shift=RIGHT * 0.25) for r in rows], lag_ratio=0.12), run_time=1.2)

            # word-synced ticks
            cues = [("connection", 0.35), ("version", 0.45), ("package", 0.35), ("function", 0.45),
                    ("two", 0.1), ("privileges", 0.45), ("catalog", 0.5)]
            for tk, (word, lag) in zip(ticks, cues):
                wt(b, b.at_word(word) + lag - 0.2)
                b.play(Create(tk), run_time=0.35)

            wt(b, b.at_word("recorded") - 0.1)
            cap = T("recorded run", BODY, MUTED).move_to([4.3, 1.5, 0])
            b.play(FadeIn(cap, shift=DOWN * 0.15), run_time=0.5)
            wt(b, b.at_word("seven", 2) - 0.1)
            b.play(LaggedStart(*[Indicate(tk, color=HILITE, scale_factor=1.5) for tk in ticks], lag_ratio=0.1),
                   run_time=1.0)

            ms = Mono("ms", 36, MUTED)
            val = ValueTracker(0)
            num = DecimalNumber(0, num_decimal_places=0, font_size=96, color=ROW)
            ms.move_to([5.5, 0.2, 0])
            num.next_to(ms, LEFT, buff=0.2, aligned_edge=DOWN)
            num.add_updater(lambda m: m.set_value(val.get_value()).next_to(ms, LEFT, buff=0.2,
                                                                          aligned_edge=DOWN))
            self.add(num)
            wt(b, b.mark("ms"))
            b.play(FadeIn(ms), val.animate.set_value(FACTS["preflight_ms"]), run_time=1.3,
                   rate_func=rate_functions.ease_out_cubic)
            num.clear_updaters()
            wt(b, b.duration - 0.02)
        self.play(FadeOut(*self.mobjects), run_time=0.7)
