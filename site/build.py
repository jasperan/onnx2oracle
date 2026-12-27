"""Build the documentation site from docs/*.md into _site/, and fail on broken internal links.

uv run site/build.py            # build
uv run site/build.py --serve    # build and serve on http://localhost:8000
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template

from markdown_it import MarkdownIt
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name

from onnx2oracle import __version__

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
OUT = ROOT / "_site"
URL = "https://jasperan.github.io/onnx2oracle/"
REPOSITORY = "https://github.com/jasperan/onnx2oracle"

PAGES = {
    "quickstart": "Quickstart",
    "models": "Models",
    "sql": "Using SQL",
    "production": "Production",
    "how-it-works": "How it works",
    "benchmarks": "Benchmarks",
    "cli": "Command line",
    "troubleshooting": "Troubleshooting",
}


def _highlight(code: str, language: str, _attributes: str) -> str:
    if language in ("", "text"):
        return ""
    return highlight(code, get_lexer_by_name(language), HtmlFormatter(nowrap=True))


def _markdown() -> MarkdownIt:
    return MarkdownIt("commonmark", {"html": True, "highlight": _highlight, "typographer": False}).enable("table")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", re.sub(r"<[^>]+>|[()`]", "", text.lower())).strip("-")


def render_page(name: str, title: str, template: Template) -> str:
    source = (ROOT / "docs" / f"{name}.md").read_text(encoding="utf-8")
    body = _markdown().render(re.sub(r"<!-- /?generated.*?-->\n?", "", source))
    body = re.sub(r'href="([\w-]+)\.md(#[\w-]+)?"', lambda m: f'href="{m[1]}.html{m[2] or ""}"', body)
    sections: list[tuple[str, str]] = []

    def anchor(match: re.Match[str]) -> str:
        slug = _slug(match[2])
        if match[1] == "2":
            sections.append((slug, match[2]))
        return f'<h{match[1]} id="{slug}"><a href="#{slug}">{match[2]}</a></h{match[1]}>'

    body = re.sub(r"<h([23])>(.*?)</h\1>", anchor, body)
    button = '<button class="copy-code" type="button" hidden>Copy</button>'
    body = re.sub(
        r'<pre><code class="language-(?:bash|sql)">.*?</pre>',
        rf'<div class="code">\g<0>{button}</div>',
        body,
        flags=re.S,
    )
    body = body.replace("<table>", '<div class="table"><table>').replace("</table>", "</table></div>")
    # An empty header row is only there because Markdown requires one.
    body = re.sub(r"<thead>\s*<tr>\s*(<th[^>]*></th>\s*)+</tr>\s*</thead>", "", body)
    first = re.search(r"<p>(.*?)</p>", body, re.DOTALL)
    description = html.unescape(re.sub(r"<[^>]+>|\s+", " ", first[1] if first else title)).strip()
    names = list(PAGES)
    following = names[names.index(name) + 1 :][:1]
    return template.substitute(
        title=f"{title} · onnx2oracle",
        description=html.escape(description[:155]),
        canonical=f"{URL}{name}.html",
        nav="".join(
            f'<a href="{key}.html"{" aria-current=page" if key == name else ""}>{label}</a>'
            for key, label in PAGES.items()
        ),
        sections="".join(f'<a href="#{slug}">{label}</a>' for slug, label in sections)
        if 1 < len(sections) < 15
        else "",
        body=body,
        next="".join(f'<a class="next" href="{key}.html">Next: {PAGES[key]}</a>' for key in following),
        version=__version__,
    )


def overprint(original: list[float], other: list[float], count: int = 128) -> str:
    """Two vectors printed over each other: blue where only the original has ink, red where only the other has it,
    and solid where they agree."""
    width, height, step = 1280, 240, 10
    scale = (height / 2) / max(abs(x) for x in original[:count])
    middle = height / 2
    paths = {"original": "", "other": "", "both": ""}

    def bar(ink: str, i: int, start: float, end: float) -> None:
        start, end = (max(-middle, min(middle, v * scale)) for v in (start, end))
        if abs(end - start) >= 0.3:
            top = middle - max(start, end)
            paths[ink] += f"M{i * step + 1} {top:.1f}h{step - 2}v{abs(end - start):.1f}h{2 - step}z"

    for i, (a, b) in enumerate(zip(original[:count], other[:count], strict=True)):
        if a * b <= 0:
            bar("original", i, 0, a)
            bar("other", i, 0, b)
        else:
            shared = min(abs(a), abs(b)) * (1 if a > 0 else -1)
            bar("both", i, 0, shared)
            bar("original" if abs(a) > abs(b) else "other", i, shared, a if abs(a) > abs(b) else b)
    inner = "".join(f'<path class="{ink}" d="{path}"/>' for ink, path in paths.items() if path)
    return f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">{inner}</svg>'


def drift_rows(rows: list[dict]) -> str:
    out = []
    for row in sorted(
        (r for r in rows if "oracle_prebuilt" in r), key=lambda r: (-r["oracle_prebuilt"], -r["extensions"])
    ):
        cells = "".join(
            f'<td class="{"same" if row[key] > 0.9999 else "off"}">{row[key]:.3f}</td>'
            for key in ("extensions", "oracle_prebuilt")
        )
        out.append(
            f'<tr style="--extensions:{row["extensions"]:.4f};--prebuilt:{row["oracle_prebuilt"]:.4f}">'
            f'<th scope="row">{row["language"]}</th><td class="track"><i></i></td>{cells}'
            f"<td>{row['onnx2oracle']:.6f}</td></tr>"
        )
    return "".join(out)


def token_strip(tokens: list[str], reference: list[str]) -> str:
    """Token chips; the ones that carry no meaning any more are marked."""
    return "".join(
        f"<span{' class=lost' if token == '[UNK]' and token not in reference else ''}>{html.escape(token)}</span>"
        for token in tokens
    )


def facts() -> dict[str, str]:
    """Everything the home page and the slides show, from the benchmark results."""
    vectors = json.loads((ROOT / "benchmarks" / "vectors.json").read_text(encoding="utf-8"))
    results = json.loads((ROOT / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    german = vectors["German"]
    drift = {row["language"]: row for row in results["drift"] if "oracle_prebuilt" in row}
    memory = {row["shared_weights"]: row["mb_per_session"] for row in results["memory"]}
    scores = {(row["model"], row["precision"]): row for row in results["retrieval"]}
    retrieval = "".join(
        f'<tr><th scope="row">{model}</th><td>{row["ndcg10_sentence_transformers"]:.4f}</td>'
        f"<td>{row['ndcg10_oracle']:.4f}</td><td>{scores[model, 'int8']['ndcg10_oracle']:.4f}</td></tr>"
        for (model, precision), row in scores.items()
        if precision == "fp32"
    )
    rates = {(row["model"], row["precision"]): row["per_second"] for row in results["speed"]}
    return dict(
        url=URL,
        rerank_seconds=f"{20 / rates[results['reranking']['model'], 'fp32']:.0f}",
        embed_rate=f"{rates['all-MiniLM-L6-v2', 'fp32']:.0f}",
        version=__version__,
        repository=REPOSITORY,
        sentence=german["text"],
        tokens=token_strip(german["tokens"], german["tokens"]),
        extensions_tokens=token_strip(german["extensions_tokens"], german["tokens"]),
        extensions_plot=overprint(german["original"], german["extensions"]),
        oracle_plot=overprint(german["original"], german["onnx2oracle"]),
        extensions_cosine=f"{drift['German']['extensions']:.3f}",
        oracle_cosine=f"{drift['German']['onnx2oracle']:.6f}",
        drift=drift_rows(results["drift"]),
        retrieval=retrieval,
        memory_default=f"{memory[False]:.0f}",
        memory_shared=f"{memory[True]:.1f}",
        memory_ratio=f"{memory[True] / memory[False]:.4f}",
        rerank_before=f"{results['reranking']['ndcg10_before']:.4f}",
        rerank_after=f"{results['reranking']['ndcg10_oracle']:.4f}",
    )


def check_links() -> None:
    pages = {path.name: path.read_text(encoding="utf-8") for path in OUT.glob("*.html")}
    broken = []
    for name, text in pages.items():
        for link in re.findall(r'(?:href|src)="([^"]+)"', text):
            if re.match(r"[a-z]+:", link):
                continue
            target, _, fragment = link.partition("#")
            target = target or name
            if not (OUT / target).exists() or fragment and target in pages and f'id="{fragment}"' not in pages[target]:
                broken.append(f"{name}: {link}")
    if broken:
        sys.exit("Broken links:\n  " + "\n  ".join(broken))


def llms_txt() -> str:
    text = (SITE / "llms.txt").read_text(encoding="utf-8")
    return text + "".join(f"- [{title}]({URL}{name}.md)\n" for name, title in PAGES.items())


def build() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    page = Template((SITE / "page.html").read_text(encoding="utf-8"))
    for name, title in PAGES.items():
        (OUT / f"{name}.html").write_text(render_page(name, title, page), encoding="utf-8")
        shutil.copy(ROOT / "docs" / f"{name}.md", OUT)
    values = facts()
    for source, target in (("home.html", "index.html"), ("slides.html", "slides.html")):
        template = Template((SITE / source).read_text(encoding="utf-8"))
        (OUT / target).write_text(template.substitute(values), encoding="utf-8")
    (OUT / "llms.txt").write_text(llms_txt(), encoding="utf-8")
    for name in ("style.css", "site.js", "favicon.svg"):
        shutil.copy(SITE / name, OUT)
    shutil.copytree(SITE / "fonts", OUT / "fonts")
    shutil.copytree(ROOT / "docs" / "images", OUT / "images")
    check_links()
    print(f"built {len(PAGES) + 2} pages in {OUT}")


if __name__ == "__main__":
    build()
    if "--serve" in sys.argv:
        handler = partial(SimpleHTTPRequestHandler, directory=str(OUT))
        ThreadingHTTPServer(("localhost", 8000), handler).serve_forever()
