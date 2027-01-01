"""Regression tests for word-cloud image rendering and cross-page DOM hygiene.

Three guarantees are locked in here:

1. Word clouds are handed to ``st.image`` as self-contained PNG bytes.
2. Every ``st.markdown(..., unsafe_allow_html=True)`` block in the app opens and
   closes its own tags, so no wrapper ``<div>`` can ever leak into a later
   Streamlit DOM node (which is what makes elements bleed across pages).
3. Each page renders standalone with no duplicated or foreign sections.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.ui_theme import get_css, wordcloud_png_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]

HTML_SOURCES = [
    REPO_ROOT / "app.py",
    REPO_ROOT / "src" / "ui_theme.py",
    *(sorted((REPO_ROOT / "pages").glob("*.py"))),
]

ENTRYPOINTS = [
    "app.py",
    "pages/1_Overview_Dashboard.py",
    "pages/2_Analyze_Reviews.py",
    "pages/3_Review_Explorer.py",
    "pages/4_Admin_and_Model.py",
    "pages/5_Compare_Products.py",
]

# Sections that only ever belong to the Home entrypoint (app.py).
HOME_ONLY_MARKERS = ("Try Demo Workspace", "Quick Navigation", "What you can do right now")

_SAMPLE_CORPUS = (
    "battery life excellent sound quality great build premium design comfortable "
    "shipping slow packaging damaged screen cracked refund pending support unhelpful "
    "value money worth recommend friends family happy purchase again disappointed"
)

# Tags that must balance inside a single HTML block.
_TAG_PAIRS = ("div", "span", "p", "h1", "strong", "style")


# --- 1. Word cloud PNG bytes ------------------------------------------------


def test_wordcloud_png_bytes_are_valid_png():
    """The word cloud must arrive as real, non-empty PNG bytes."""
    png_bytes = wordcloud_png_bytes(_SAMPLE_CORPUS, colormap="viridis")

    assert isinstance(png_bytes, bytes)
    assert len(png_bytes) > 0, "word cloud payload is empty"
    assert png_bytes.startswith(b"\x89PNG"), "word cloud payload is not a PNG"


def test_wordcloud_png_bytes_open_as_an_image():
    """Pillow must be able to decode the buffer Streamlit is handed."""
    png_bytes = wordcloud_png_bytes(_SAMPLE_CORPUS, colormap="Greens")

    with Image.open(BytesIO(png_bytes)) as image:
        assert image.format == "PNG"
        assert image.width > 0 and image.height > 0


def test_wordcloud_requires_usable_text():
    """An empty corpus must raise instead of returning a broken/blank image."""
    with pytest.raises(ValueError):
        wordcloud_png_bytes("   ", colormap="Reds")


# --- 2. Balanced HTML tags in every st.markdown block -----------------------


def _module_string_constants(tree: ast.Module) -> dict[str, str]:
    """Collect module-level ``NAME = "literal"`` string assignments."""
    constants: dict[str, str] = {}
    for node in tree.body:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        for target in targets:
            if isinstance(target, ast.Name):
                value = _static_string(node.value)
                if value is not None:
                    constants[target.id] = value
    return constants


def _static_string(node: ast.expr | None, constants: dict[str, str] | None = None) -> str | None:
    """Resolve an AST expression to a string when it is statically knowable."""
    constants = constants or {}
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        # Rebuild the literal skeleton of an f-string: only the constant parts,
        # interpolated values cannot contribute balanced markup on their own.
        return "".join(
            part.value for part in node.values if isinstance(part, ast.Constant) and isinstance(part.value, str)
        )
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    return None


def _is_markdown_unsafe_call(node: ast.Call) -> bool:
    """True for ``st.markdown(..., unsafe_allow_html=True)`` and its sidebar form."""
    func = node.func
    if not isinstance(func, ast.Attribute) or func.attr != "markdown":
        return False
    return any(
        kw.arg == "unsafe_allow_html"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is True
        for kw in node.keywords
    )


def _html_blocks() -> list[tuple[str, int, str, str]]:
    """Return ``(file, lineno, source_snippet, resolved_html)`` for each HTML block."""
    blocks: list[tuple[str, int, str, str]] = []
    for path in HTML_SOURCES:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        constants = _module_string_constants(tree)
        lines = source.splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not _is_markdown_unsafe_call(node):
                continue
            resolved = _static_string(node.args[0] if node.args else None, constants)
            snippet = lines[node.lineno - 1].strip() if node.lineno <= len(lines) else ""
            blocks.append((path.name, node.lineno, snippet, resolved if resolved is not None else ""))
    return blocks


def test_every_html_block_has_balanced_tags():
    """No ``st.markdown`` HTML block may leave a tag open for a later call."""
    problems: list[str] = []
    checked = 0
    for name, lineno, snippet, resolved in _html_blocks():
        assert resolved, f"{name}:{lineno} has HTML that is not statically checkable -> {snippet}"
        checked += 1
        for tag in _TAG_PAIRS:
            opened = len(re.findall(rf"<{tag}\b", resolved))
            closed = len(re.findall(rf"</{tag}\s*>", resolved))
            if opened != closed:
                problems.append(
                    f"{name}:{lineno} unbalanced <{tag}> ({opened} open / {closed} close) -> {snippet}"
                )
    assert checked >= 10, f"expected to inspect every HTML block, only saw {checked}"
    assert not problems, "unclosed HTML wrappers found:\n" + "\n".join(problems)


def test_theme_css_style_block_is_balanced():
    """The injected stylesheet must be one complete ``<style>`` element."""
    css = get_css()
    assert css.count("<style") == 1
    assert css.count("</style>") == 1


# --- 3. Isolated page rendering ---------------------------------------------


def _text_blocks(app: AppTest) -> list[str]:
    """Collect the user-visible text of one page run."""
    blocks: list[str] = []
    for kind in ("markdown", "caption", "title", "header", "subheader", "info", "warning", "error"):
        try:
            elements = getattr(app, kind)
        except Exception:  # pragma: no cover - element kind unavailable in this version
            continue
        for element in elements:
            value = getattr(element, "value", None) or getattr(element, "body", None)
            if value:
                blocks.append(str(value))
    for button in app.button:
        blocks.append(str(button.label))
    return blocks


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_entrypoint_renders_in_isolation(entrypoint: str):
    """Each entrypoint must run alone, with no ghost sections from other pages."""
    app = AppTest.from_file(str(REPO_ROOT / entrypoint), default_timeout=180)
    app.run()

    assert not app.exception, f"{entrypoint} raised: {[str(e.value) for e in app.exception]}"

    blocks = _text_blocks(app)
    assert blocks, f"{entrypoint} rendered nothing"

    if entrypoint != "app.py":
        for marker in HOME_ONLY_MARKERS:
            assert not any(marker.lower() in block.lower() for block in blocks), (
                f"{entrypoint} is rendering the Home-only section {marker!r} (ghost widget bleed)"
            )

    duplicated = [text for text, count in Counter(blocks).items() if count > 1 and len(text) > 40]
    assert not duplicated, f"{entrypoint} rendered duplicated sections: {duplicated[:2]}"
