# /// script
# requires-python = ">=3.10"
# dependencies = ["onnx2oracle", "playwright"]
#
# [tool.uv.sources]
# onnx2oracle = { path = "..", editable = true }
# ///
"""Render the README and link-preview images from the website's own hero.

uv run site/build.py && uv run site/images.py   # needs Google Chrome
"""

from __future__ import annotations

import re
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SITE, IMAGES = ROOT / "_site", ROOT / "docs" / "images"


def card(kind: str) -> str:
    home = (SITE / "index.html").read_text(encoding="utf-8")

    def part(pattern: str) -> str:
        match = re.search(pattern, home, re.DOTALL)
        assert match, pattern
        return match[0]

    brand = part(r'<a class="brand".*?</a>')
    plot = part(r'<div class="ends">.*?<input[^>]*>\s*</div>')
    legend = part(r'<p class="legend">.*?</p>')
    return (
        '<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="style.css"><body>'
        f'<div class="card {kind}">{brand}<h1>The same vectors, inside Oracle</h1>{plot}{legend}</div>'
    )


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    page_file = SITE / "card.html"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", args=["--no-sandbox", "--allow-file-access-from-files"])
        for name, kind, scheme, scale in (
            ("hero-light", "", "light", 2),
            ("hero-dark", "", "dark", 2),
            ("social", "social", "light", 1),
        ):
            page_file.write_text(card(kind), encoding="utf-8")
            context = browser.new_context(
                color_scheme=scheme, device_scale_factor=scale, viewport={"width": 1280, "height": 900}
            )
            page = context.new_page()
            page.goto(page_file.as_uri())
            page.evaluate("document.fonts.ready")
            page.locator(".card").screenshot(path=IMAGES / f"{name}.png")
        browser.close()
    page_file.unlink()


if __name__ == "__main__":
    main()
