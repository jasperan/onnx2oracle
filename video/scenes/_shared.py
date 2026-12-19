"""Recurring visuals for the onnx2oracle explainer. Orchestrator-owned; scene agents import, never edit.

    from lib import *
    from scenes._shared import *

Nothing here sets a final position except StageStrip (fixed top band) - place everything yourself.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib import *  # noqa: E402,F401,F403
from script import FACTS  # noqa: E402,F401

__all__ = ["NodeBox", "HexRow", "FileBar", "StageStrip", "GraphChain", "TensorGrid", "oracle_db",
           "file_icon", "cross_mark", "check_mark", "FACTS", "STAGES"]


# ------------------------------------------------------------------ primitives
class NodeBox(VGroup):
    """An ONNX node: rounded box with the op name in Mono. NodeBox("ReduceMean", PROJ).

    Multi-line op text via "\\n". attrs: box, label, accent. `port_in`/`port_out` = left/right edge midpoints.
    """

    def __init__(self, op: str, color=GRAPH, font_size: float = 22, min_width: float = 1.2,
                 height: float | None = None, fill_opacity: float = 0.12):
        super().__init__()
        self.accent = color
        lines = op.split("\n")
        label = VGroup(*[Mono(t, font_size, color) for t in lines]).arrange(DOWN, buff=0.12)
        self.label = label
        w = max(min_width, label.width + 0.45)
        h = height if height is not None else max(0.62, label.height + 0.36)
        self.box = RoundedRectangle(corner_radius=0.12, width=w, height=h, stroke_color=color,
                                    stroke_width=2.5, fill_color=color, fill_opacity=fill_opacity)
        label.move_to(self.box)
        label.set_z_index(2)
        self.add(self.box, label)

    @property
    def port_in(self):
        return self.box.get_left()

    @property
    def port_out(self):
        return self.box.get_right()


class HexRow(VGroup):
    """Byte cells: HexRow(["08", "07", ...], cols=12). attrs: boxes, texts; cell(i) -> VGroup(box, text).

    Cells are squares (size `cell`), Mono lowercase hex, ROW outline on PANEL fill. Rows wrap at `cols`
    and stay left-to-right, top-to-bottom. Group is centred at ORIGIN.
    """

    def __init__(self, hexes, cols: int | None = None, cell: float = 0.62, gap: float = 0.08,
                 font_size: float = 28, color=ROW):
        super().__init__()
        cols = cols or len(hexes)
        self.boxes, self.texts, self._cells = VGroup(), VGroup(), []
        for i, h in enumerate(hexes):
            r, c = divmod(i, cols)
            box = Square(side_length=cell, stroke_color=color, stroke_width=2,
                         fill_color=PANEL, fill_opacity=1.0)
            box.move_to([c * (cell + gap), -r * (cell + gap) * 1.0, 0])
            txt = Mono(h, font_size, INK).move_to(box)
            txt.set_z_index(2)
            self.boxes.add(box)
            self.texts.add(txt)
            self._cells.append(VGroup(box, txt))
        self.add(self.boxes, self.texts)
        self.move_to(ORIGIN)

    def cell(self, i: int) -> VGroup:
        return self._cells[i]

    def span(self, a: int, b: int) -> VGroup:
        """Cells a..b-1 as one VGroup (for braces/highlights)."""
        return VGroup(*self._cells[a:b])


class FileBar(VGroup):
    """The raw MiniLM model.onnx as a proportional bar (90,405,214 bytes).

    Layout left->right: header (23 bytes: tags + graph length), graph (90,405,187 bytes, GRAPH),
    tail (4 bytes: opset_import). The two tiny segments are drawn at `min_seg` width so they stay
    visible; the graph segment takes the rest. attrs: head, graph, tail, head_label, tail_label,
    graph_label, caption. x_at(byte_offset) maps a file offset to an x coordinate inside the graph segment.
    """

    TOTAL = 90_405_214
    HEAD = 23
    TAIL = 4

    def __init__(self, width: float = 11.6, height: float = 0.55, min_seg: float = 0.32,
                 labels: bool = True):
        super().__init__()
        self.width_total = width
        gw = width - 2 * min_seg
        self.head = Rectangle(width=min_seg, height=height, stroke_color=HILITE, stroke_width=2,
                              fill_color=HILITE, fill_opacity=0.35)
        self.graph = Rectangle(width=gw, height=height, stroke_color=GRAPH, stroke_width=2,
                               fill_color=GRAPH, fill_opacity=0.25)
        self.tail = Rectangle(width=min_seg, height=height, stroke_color=HILITE, stroke_width=2,
                              fill_color=HILITE, fill_opacity=0.35)
        VGroup(self.head, self.graph, self.tail).arrange(RIGHT, buff=0)
        self.add(self.head, self.graph, self.tail)
        self.head_label = Mono("23 bytes", 20, MUTED).next_to(self.head, DOWN, buff=0.18)
        self.tail_label = Mono("4 bytes", 20, MUTED).next_to(self.tail, DOWN, buff=0.18)
        self.graph_label = Mono("graph  90,405,187 bytes", 22, GRAPH).move_to(self.graph)
        self.graph_label.set_z_index(2)
        self.caption = Mono("model.onnx  90,405,214 bytes", 22, INK).next_to(self, UP, buff=0.25)
        if labels:
            self.add(self.head_label, self.tail_label, self.graph_label, self.caption)
        self.move_to(ORIGIN)

    def x_at(self, offset: int) -> float:
        """x coordinate of a file byte offset (graph region spans bytes HEAD .. TOTAL-TAIL)."""
        lo, hi = self.graph.get_left()[0], self.graph.get_right()[0]
        frac = (offset - self.HEAD) / (self.TOTAL - self.HEAD - self.TAIL)
        return lo + max(0.0, min(1.0, frac)) * (hi - lo)


STAGES = ["1 Download", "2 Tokenizer", "3 Align", "4 Unsqueeze", "5 Merge", "6 Pool + L2"]


class StageStrip(VGroup):
    """The six pipeline stages as a chip row fixed at the top band (y = 3.15), used S08-S11.

    StageStrip(active=k) builds with chip k (1-based) active. `activate(k)` returns an animation
    moving the highlight; `chips` holds the six Chip mobjects. Inactive: MUTED at 0.55; done: PROJ 0.55;
    active: PROJ filled.
    """

    Y = 3.15

    def __init__(self, active: int | None = None):
        super().__init__()
        self.chips = VGroup(*[Chip(s, MUTED, font_size=20) for s in STAGES]).arrange(RIGHT, buff=0.14)
        if self.chips.width > 12.8:
            self.chips.scale_to_fit_width(12.8)
        self.chips.move_to([0, self.Y, 0])
        self.add(self.chips)
        self._active = None
        if active:
            self._apply(active)

    def _styled(self, k: int):
        out = []
        for i, ch in enumerate(self.chips, start=1):
            c = ch.copy()
            if i < k:
                col, fill, lab = PROJ, 0.08, PROJ
            elif i == k:
                col, fill, lab = PROJ, 1.0, BLACK
            else:
                col, fill, lab = MUTED, 0.0, MUTED
            c.box.set_stroke(col, opacity=1.0 if i == k else 0.6)
            c.box.set_fill(col, opacity=fill)
            c.label.set_color(lab)
            c.label.set_opacity(1.0 if i <= k else 0.6)
            out.append(c)
        return out

    def _apply(self, k: int):
        for ch, tgt in zip(self.chips, self._styled(k)):
            ch.become(tgt)
        self._active = k

    def activate(self, k: int, run_time: float = 0.6):
        targets = self._styled(k)
        self._active = k
        return AnimationGroup(*[Transform(ch, t) for ch, t in zip(self.chips, targets)], run_time=run_time)


class GraphChain(VGroup):
    """The finished augmented graph, left->right, the recurring hero (S01, S07, S11, S16).

    pre_text -> BertTokenizer -> Slice/Unsqueeze -> Transformer -> ReduceMean -> L2 norm -> Squeeze -> embedding
    Keys: tok, unsq, core, pool, l2, sq. attrs: nodes (dict), arrows (VGroup), in_label, out_label,
    order (list of keys). node(key) -> NodeBox. Tokenizer + pipeline nodes PROJ, transformer DOC.
    Width ~12.4, centred at ORIGIN; place with .move_to / .to_edge yourself (keep scale >= 0.85).
    """

    order = ["tok", "unsq", "core", "pool", "l2", "sq"]

    def __init__(self, with_io: bool = True):
        super().__init__()
        spec = {
            "tok": ("Bert\nTokenizer", PROJ),
            "unsq": ("Slice\nUnsqueeze", PROJ),
            "core": ("Transformer\n780 nodes", DOC),
            "pool": ("Reduce\nMean", PROJ),
            "l2": ("L2\nnorm", PROJ),
            "sq": ("Squeeze", PROJ),
        }
        self.nodes = {k: NodeBox(t, c, font_size=20, height=1.05, min_width=1.05) for k, (t, c) in spec.items()}
        self.nodes["core"].box.stretch_to_fit_width(2.2)
        self.nodes["core"].label.move_to(self.nodes["core"].box)
        row = VGroup(*[self.nodes[k] for k in self.order]).arrange(RIGHT, buff=0.42)
        self.arrows = VGroup(*[
            Arrow(self.nodes[a].port_out, self.nodes[b].port_in, buff=0.04, stroke_width=3,
                  max_tip_length_to_length_ratio=0.35, color=MUTED)
            for a, b in zip(self.order, self.order[1:])
        ])
        self.add(row, self.arrows)
        if with_io:
            self.in_label = VGroup(Mono("pre_text", 20, PROJ), Mono("string[1]", 20, MUTED)).arrange(DOWN, buff=0.1)
            self.out_label = VGroup(Mono("embedding", 20, PROJ), Mono("float32[384]", 20, MUTED)).arrange(DOWN, buff=0.1)
            self.in_label.next_to(self.nodes["tok"], DOWN, buff=0.3).align_to(self.nodes["tok"], LEFT)
            self.out_label.next_to(self.nodes["sq"], DOWN, buff=0.3).align_to(self.nodes["sq"], RIGHT)
            self.add(self.in_label, self.out_label)
        self.move_to(ORIGIN)

    def node(self, key: str) -> NodeBox:
        return self.nodes[key]


class TensorGrid(VGroup):
    """A grid of cells standing for a tensor. TensorGrid(6, 24, cell=0.22, color=ROW, seed=0).

    Cell fill opacity is an illustrative pseudo-random shade (seeded, deterministic) unless `shade=False`.
    attrs: cells (VGroup, row-major), rows, cols; cell(r, c), row(r).
    """

    def __init__(self, rows: int, cols: int, cell: float = 0.22, gap: float = 0.03, color=ROW,
                 seed: int = 0, shade: bool = True):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.rows, self.cols = rows, cols
        self.cells = VGroup()
        for r in range(rows):
            for c in range(cols):
                sq = Square(side_length=cell, stroke_color=color, stroke_width=1,
                            fill_color=color,
                            fill_opacity=float(0.15 + 0.7 * rng.random()) if shade else 0.15)
                sq.move_to([c * (cell + gap), -r * (cell + gap), 0])
                self.cells.add(sq)
        self.add(self.cells)
        self.move_to(ORIGIN)

    def cell(self, r: int, c: int):
        return self.cells[r * self.cols + c]

    def row(self, r: int) -> VGroup:
        return VGroup(*self.cells[r * self.cols:(r + 1) * self.cols])


def oracle_db(scale: float = 1.0) -> DBCylinder:
    """The Oracle AI Database cylinder (ROW). Same everywhere it appears."""
    db = DBCylinder("Oracle AI\nDatabase", ROW, width=2.4)
    if scale != 1.0:
        db.scale(scale)
    return db


def file_icon(label: str, color=ROW, width: float = 1.1, font_size: float = 20) -> VGroup:
    """Document icon with folded corner and a Mono caption below. attrs via index: [0]=body, [1]=fold, [2]=label."""
    h = width * 1.3
    f = width * 0.28
    body = Polygon([0, 0, 0], [width - f, 0, 0], [width, -f, 0], [width, -h, 0], [0, -h, 0],
                   stroke_color=color, stroke_width=2.5, fill_color=color, fill_opacity=0.12)
    fold = VMobject(stroke_color=color, stroke_width=2).set_points_as_corners(
        [[width - f, 0, 0], [width - f, -f, 0], [width, -f, 0]])
    lab = Mono(label, font_size, INK).next_to(body, DOWN, buff=0.18)
    g = VGroup(body, fold, lab)
    g.move_to(ORIGIN)
    return g


def cross_mark(size: float = 0.5, color=HOT, stroke: float = 6) -> VGroup:
    """An X drawn with two lines (CMU has no ✗)."""
    a = Line([-size / 2, size / 2, 0], [size / 2, -size / 2, 0], color=color, stroke_width=stroke)
    b = Line([-size / 2, -size / 2, 0], [size / 2, size / 2, 0], color=color, stroke_width=stroke)
    return VGroup(a, b)


def check_mark(size: float = 0.4, color=PROJ, stroke: float = 6) -> VMobject:
    """A tick drawn as a polyline (CMU has no ✓)."""
    return VMobject(stroke_color=color, stroke_width=stroke).set_points_as_corners(
        [[-size / 2, 0, 0], [-size / 8, -size * 0.4, 0], [size / 2, size * 0.45, 0]])
