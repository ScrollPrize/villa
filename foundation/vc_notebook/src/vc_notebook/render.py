"""Render saved notebook data. No kernel, JavaScript output or raw notebook HTML."""

from __future__ import annotations

import base64
from html import escape
from html.parser import HTMLParser
import json
from pathlib import PurePosixPath
import posixpath
import re
from urllib.parse import unquote, urlsplit, quote

from .cells import CHECK_MIME
from .rule import is_rule, state as rule_state
from .catalog import asset, read_notebook, revision, source_digest

VERDICTS = {"passed": "Passed", "failed": "Failed", "error": "Could not be checked", "changed": "Changed since it was checked", "unchecked": "Not checked yet"}


def _text(value):
    return "".join(value) if isinstance(value, list) else str(value)


def _pre(value):
    text = re.sub(r"\x1b\[[0-9;]*[a-zA-Z]", "", _text(value))
    return "<pre>" + escape(text) + "</pre>"


class _Table(HTMLParser):
    """Keep text and table structure from e.g. pandas. Drop every attribute."""
    tags = {"table", "thead", "tbody", "tfoot", "th", "td", "tr", "b", "strong", "i", "em", "p", "pre", "code"}
    skip = {"script", "style", "iframe", "object"}

    def __init__(self):
        super().__init__()
        self.result = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.skip:
            self.hidden += 1
        elif tag in self.tags and not self.hidden:
            self.result.append(f"<{tag}>")

    def handle_endtag(self, tag):
        if tag in self.skip:
            self.hidden = max(0, self.hidden - 1)
        elif tag in self.tags and not self.hidden:
            self.result.append(f"</{tag}>")

    def handle_data(self, data):
        if not self.hidden:
            self.result.append(escape(data))


def _inline_image(mime, value):
    try:
        payload = "".join(_text(value).split())
        base64.b64decode(payload, validate=True)
    except ValueError:
        return ""
    return f"data:{mime};base64,{payload}"


IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")


class Document:
    def __init__(self, library, name):
        from markdown_it import MarkdownIt
        from pygments import highlight
        from pygments.formatters import HtmlFormatter
        from pygments.lexers import get_lexer_by_name
        from pygments.util import ClassNotFound

        self.library, self.name = library, name
        self.toc = []
        self.ids = set()
        self.attachments = {}
        self.lang = "python"

        def source(text, language, *_):
            try:
                lexer = get_lexer_by_name(language or "text")
                return highlight(text, lexer, HtmlFormatter(nowrap=True))
            except ClassNotFound:
                return escape(text)

        self.source = source
        self.md = MarkdownIt("commonmark", {"html": False, "highlight": source}).enable(["table", "strikethrough"])

    def link(self, url, image):
        parsed = urlsplit(url)
        if parsed.scheme == "attachment" and image:
            for mime, data in self.attachments.get(unquote(parsed.path), {}).items():
                if mime in IMAGE_TYPES:
                    return _inline_image(mime, data)
            return ""
        if parsed.scheme or parsed.netloc:
            if not image and parsed.scheme in ("http", "https", "mailto"):
                return url
            if image and any(url.startswith("data:" + mime + ";base64,") for mime in IMAGE_TYPES):
                return url
            return ""
        if not parsed.path:
            return url
        if parsed.path in ("/view", "/notebook", "/blind") or parsed.path.startswith("/experiment/"):
            return url if not image else ""
        rel = posixpath.normpath(posixpath.join(posixpath.dirname(self.name), unquote(parsed.path)))
        if rel.startswith(("/", "../")) or "\\" in rel:
            return ""
        rel = self.library.canonical(rel)
        suffix = "#" + parsed.fragment if parsed.fragment else ""
        if not image:
            if rel == self.library.index["page"]:
                return "/notebook" + suffix
            for entry in self.library.entries.values():
                if rel == entry["page"]:
                    return "/experiment/" + quote(entry["id"], safe="") + suffix
            if PurePosixPath(rel).suffix.lower() in (".md", ".ipynb"):
                return "/read/" + quote(rel) + suffix
        return "/files/" + quote(rel) + suffix

    def markdown(self, text):
        tokens = self.md.parse(text)
        for i, token in enumerate(tokens):
            if token.type == "heading_open":
                title = tokens[i + 1].content
                slug = re.sub(r"[^\w-]+", "-", title.lower()).strip("-") or "section"
                key = slug
                n = 1
                while key in self.ids:
                    key = f"{slug}-{n}"
                    n += 1
                self.ids.add(key)
                token.attrSet("id", key)
                if token.tag in ("h2", "h3"):
                    self.toc.append(dict(title=title, id=key, level=token.tag))
            for child in token.children or ():
                if child.type == "image":
                    child.attrSet("src", self.link(child.attrGet("src"), True))
                    child.attrSet("loading", "lazy")
                elif child.type == "link_open":
                    child.attrSet("href", self.link(child.attrGet("href"), False))
                    child.attrSet("rel", "noreferrer")
        return self.md.renderer.render(tokens, self.md.options, {})

    def output(self, item):
        if item.get("output_type") == "stream":
            return _pre(item.get("text", ""))
        if item.get("output_type") == "error" and item.get("ename") == "CheckFailed":
            return '<p class="check stopped">Stopped here: the check failed, so the cells after this one did not run.</p>'
        if item.get("output_type") == "error":
            return _pre("\n".join(item.get("traceback") or [item.get("evalue", "Error")]))
        data = item.get("data", {})
        if CHECK_MIME in data:
            c = data[CHECK_MIME]
            passed = c.get("passed") is True
            return (f'<p class="check {"passed" if passed else "failed"}"><b>{"Pass" if passed else "Fail"}</b> {escape(str(c.get("label", "")))}: '
                    f'<code>{escape(str(c.get("value", "")))}</code>' + (f' <small>expected {escape(str(c["limits"]))}</small>' if c.get("limits") else "") + "</p>")
        for mime in IMAGE_TYPES:
            if mime in data:
                src = _inline_image(mime, data[mime])
                if src:
                    return f'<img src="{src}" loading="lazy" alt="Saved cell output">'
        if "text/markdown" in data:
            return self.markdown(_text(data["text/markdown"]))
        if "text/html" in data:
            table = _Table()
            table.feed(_text(data["text/html"]))
            table.close()
            if "".join(table.result).strip():
                return "".join(table.result)
        if "application/json" in data:
            return _pre(json.dumps(data["application/json"], ensure_ascii=False, indent=2))
        return _pre(data.get("text/plain", "Interactive output omitted"))

    def ran(self, cell):
        """Where and when the cell ran, as ExecutionManager recorded it, and whether its source is still the one that ran."""
        ran = cell.get("metadata", {}).get("vc_notebook")
        if not isinstance(ran, dict):
            return ""
        parts = [str(ran.get("environment", "")), str(ran.get("started", ""))[:16].replace("T", " ")]
        if isinstance(ran.get("seconds"), (int, float)):
            parts.append(f"{ran['seconds']:g} s")
        stale = ran.get("source") != source_digest(cell)
        return (f'<span class="ran{" stale" if stale else ""}">{escape(" · ".join(p for p in parts if p))}'
                f'{" · edited since it ran" if stale else ""}</span>')

    def cell(self, cell, i):
        text = _text(cell.get("source", ""))
        kind = cell["cell_type"]
        self.attachments = cell.get("attachments", {})
        if kind == "markdown":
            content = self.markdown(text)
        elif kind == "code":
            count = cell.get("execution_count")
            label = f"In [{count}]" if isinstance(count, int) else "In [ ]"
            lang = cell.get("metadata", {}).get("vscode", {}).get("languageId", self.lang)
            code = self.source(text, lang)
            content = (f'<div class="input"><span class="prompt">{label}</span>'
                       f'<pre><code>{code}</code></pre>{self.ran(cell)}</div>')
            for item in cell.get("outputs", []):
                content += f'<div class="output">{self.output(item)}</div>'
        else:
            content = _pre(text)
        key = escape(str(cell.get("id", i)))
        if is_rule(cell):
            content, kind = self.rule(cell) + content, "code rule"
        return f'<section class="cell {kind}" data-cell="{key}" data-cell-index="{i}">{content}</section>'

    def rule(self, cell):
        """The heading of the experiment's rule: its verdict, and whether it was set before there were results."""
        r = rule_state(cell, asset(self.library.root, self.name).parent)
        when = f"Set {r['defined'][:16].replace('T', ' ')}, " + ("after there were results" if r["after_results"] else "before there were results") if r["defined"] else "Not recorded when it was set"
        return (f'<div class="ruleHead"><strong id="pass-fail-rule">Pass/fail rule</strong><span class="verdict {r["verdict"]}">{VERDICTS[r["verdict"]]}</span>'
                f'<span class="ruleWhen{" after" if r["after_results"] else ""}">{escape(when)}</span></div>')

    def render(self):
        if self.name not in self.library.pages:
            raise FileNotFoundError(self.name)
        path = asset(self.library.root, self.name)
        version = revision(path)
        if path.suffix.lower() == ".ipynb":
            book = read_notebook(path)
            meta = book.get("metadata", {})
            self.lang = meta.get("language_info", {}).get("name") or meta.get("kernelspec", {}).get("language") or "python"
            cells = book["cells"]
        else:
            cells = [dict(cell_type="markdown", source=path.read_text(encoding="utf-8"))]
        content = "\n".join(self.cell(cell, i) for i, cell in enumerate(cells))
        return dict(html=content, toc=self.toc, version=version, path=self.name, count=len(cells))
