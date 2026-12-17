from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

import fserver


def render(text: str) -> str:
    return fserver._new_md_converter().convert(text)


class MarkdownRenderTests(unittest.TestCase):
    def test_mermaid_source_is_kept_out_of_math_and_code(self):
        html = render(
            "```mermaid\n"
            'flowchart LR\n    A[("库")] --> B["x<br/>y"]\n'
            "```\n"
        )
        self.assertIn('class="mermaid-figure"', html)
        self.assertIn('<div class="mermaid">', html)
        self.assertIn("A[(&quot;库&quot;)] --&gt; B[&quot;x&lt;br/&gt;y&quot;]", html)
        self.assertIn('data-mermaid-copy="source"', html)
        self.assertIn('data-mermaid-copy="image"', html)
        self.assertIn('data-mermaid-source="flowchart LR', html)
        self.assertNotIn("arithmatex", html)
        self.assertNotIn("codehilite", html)

    def test_math_is_marked_by_parser(self):
        html = render("inline $a+b$ and\n\n$$\nx^2\n$$\n")
        self.assertIn('<span class="arithmatex">\\(a+b\\)</span>', html)
        self.assertIn('<div class="arithmatex">\\[', html)

    def test_dollars_and_brackets_in_code_or_text_are_not_math(self):
        html = render("price (a) [b] `$x$`\n\n```sh\necho $HOME $PATH\n```\n")
        self.assertNotIn("arithmatex", html)
        self.assertIn("codehilite", html)

    def test_markdown_tables_are_wrapped_for_scrolling_and_resizing(self):
        html = render("| alpha | beta |\n| --- | --- |\n| one | two |\n")
        wrapped = fserver._wrap_markdown_tables(html)
        self.assertIn('class="markdown-table-scroll"', wrapped)
        self.assertIn('tabindex="0"', wrapped)
        self.assertIn('data-markdown-table="1"', wrapped)
        self.assertIn("<table>", wrapped)
        self.assertIn('class="markdown-table-wrapper"', wrapped)
        self.assertIn('class="copy-table-button"', wrapped)
        self.assertIn('aria-label="复制表格 1"', wrapped)
        self.assertIn('type="button" aria-live="polite"', wrapped)

    def test_each_markdown_table_gets_a_unique_wrapper(self):
        html = (
            "<table><thead><tr><th>A</th></tr></thead></table>"
            "<p>between</p>"
            "<table><thead><tr><th>B</th></tr></thead></table>"
        )
        wrapped = fserver._wrap_markdown_tables(html)
        self.assertIn('data-markdown-table="1"', wrapped)
        self.assertIn('data-markdown-table="2"', wrapped)
        self.assertEqual(wrapped.count('class="markdown-table-scroll"'), 2)
        self.assertEqual(wrapped.count('class="copy-table-button"'), 2)
        self.assertIn('aria-label="复制表格 2"', wrapped)
        self.assertIn("</table></div></div><p>between</p>", wrapped)

    def test_table_copy_toolbar_is_outside_the_scroll_viewport(self):
        table = "<table><tr><th>Header</th><td>Value</td></tr></table>"
        wrapped = fserver._wrap_markdown_tables(table)
        self.assertLess(
            wrapped.index('class="copy-table-button"'),
            wrapped.index('class="markdown-table-scroll"'),
        )
        self.assertIn(f">{table}</div></div>", wrapped)

    def test_content_without_tables_is_unchanged(self):
        html = "<p>Some text with <code>&lt;table&gt;</code>.</p>"
        self.assertEqual(fserver._wrap_markdown_tables(html), html)

    def test_downloaded_html_includes_independent_table_copy_script(self):
        request = fserver.Request({"type": "http", "query_string": b"download=1"})
        response = asyncio.run(
            fserver.render_md(request, "tests/fixtures/wide-table.md")
        )
        html = response.body.decode("utf-8")
        self.assertIn("attachment;", response.headers["Content-Disposition"])
        self.assertIn('class="copy-table-button"', html)
        self.assertIn('<script id="markdown-table-copy-script">', html)
        self.assertLess(
            html.index('<script id="markdown-table-copy-script">'),
            html.index('<script src="https://cdn.jsdelivr.net/npm/column-resizer'),
        )
        self.assertIn("navigator.clipboard.write([new ClipboardItem(", html)
        self.assertIn("event.clipboardData.setData('text/html', data.html)", html)
        self.assertIn("if (!document.execCommand('copy'))", html)

    def test_mermaid_copy_actions_are_included_in_downloaded_html(self):
        request = fserver.Request({"type": "http", "query_string": b"download=1"})
        response = asyncio.run(
            fserver.render_md(request, "tests/fixtures/mermaid.md")
        )
        html = response.body.decode("utf-8")
        self.assertIn('class="mermaid-figure"', html)
        self.assertIn('data-mermaid-copy="source"', html)
        self.assertIn('data-mermaid-copy="image"', html)
        self.assertIn('<script id="mermaid-copy-script">', html)
        self.assertIn("new ClipboardItem({ [CONTENT_TYPE]: Promise.resolve(blob) })", html)
        self.assertIn("image/png", html)
        self.assertIn("MutationObserver", html)

    def test_markdown_page_uses_shared_breadcrumb_component(self):
        html = asyncio.run(
            fserver.render_markdown_file(Path("tests/fixtures/wide-table.md"))
        )
        self.assertIn('class="breadcrumbs"', html)
        self.assertIn('href="/list/"', html)
        self.assertIn(
            '<span class="current" title="wide-table.md">wide-table.md</span>',
            html,
        )
        self.assertIn("copy-path-button", html)
        self.assertIn(str(Path("tests/fixtures/wide-table.md").resolve()), html)

    def test_table_vertical_scroll_chains_to_page(self):
        html = asyncio.run(
            fserver.render_markdown_file(Path("tests/fixtures/wide-table.md"))
        )
        self.assertIn("overscroll-behavior-y: auto;", html)
        self.assertNotIn("overscroll-behavior: contain;", html)

    def test_live_markdown_rewrites_relative_images_to_view_and_adds_code_link(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            md_path = root / "doc.md"
            md_path.write_text("# Demo\n\n![pic](./img/demo.png)\n", encoding="utf-8")

            live_request = fserver.Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": fserver._route_url("/md", md_path),
                    "query_string": b"",
                    "headers": [],
                }
            )
            live_resp = asyncio.run(fserver.render_md(live_request, str(md_path)))
            live_html = live_resp.body.decode("utf-8")
            expected_img_src = fserver._route_url("/view", (root / "img" / "demo.png").resolve())
            self.assertIn(f'src="{expected_img_src}"', live_html)
            self.assertIn(f'href="{fserver._route_url("/code", md_path)}"', live_html)

            export_request = fserver.Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": fserver._route_url("/md", md_path),
                    "query_string": b"download=1",
                    "headers": [],
                }
            )
            export_resp = asyncio.run(fserver.render_md(export_request, str(md_path)))
            export_html = export_resp.body.decode("utf-8")
            self.assertIn('src="./img/demo.png"', export_html)
            self.assertNotIn(f'href="{fserver._route_url("/code", md_path)}"', export_html)


if __name__ == "__main__":
    unittest.main()
