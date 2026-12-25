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

    def test_live_markdown_rewrites_local_file_links_to_open(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            md_path = root / "report.md"
            md_path.write_text(
                "\n".join(
                    [
                        "# Links",
                        "",
                        "- [doc](file:///Users/demo/doc.md)",
                        "- [range](file:///Users/demo/schedules.md#L129-L143)",
                        "- [line](file:///Users/demo/schedules.md#L42)",
                        "- [section](file:///Users/demo/doc.md#overview)",
                        "- [space](file://localhost/Users/demo/with%20space/%E4%B8%AD%E6%96%87.md)",
                        "- [remote](file://other-host/share/a.md)",
                        "- [web](https://example.com)",
                        "- [rel](./rel.md)",
                        "- [toc](#links)",
                        "- `file:///Users/demo/inline.md`",
                        '- <a data-href="file:///Users/demo/attr.md" href="./rel.md">attr</a>',
                        "![pic](file:///Users/demo/pic.png)",
                        "![space](file://localhost/Users/demo/with%20space/%E5%9B%BE.png)",
                        "![remote](file://other-host/share/pic.png)",
                        "![web](https://example.com/a.png)",
                        '<img data-src="file:///Users/demo/lazy.png" src="https://example.com/a.png">',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            live_request = fserver.Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": fserver._route_url("/md", md_path),
                    "query_string": b"",
                    "headers": [],
                }
            )
            live_html = asyncio.run(fserver.render_md(live_request, str(md_path))).body.decode("utf-8")

            self.assertIn('href="/open//Users/demo/doc.md"', live_html)
            self.assertIn('href="/open//Users/demo/schedules.md?view=code#L129-L143"', live_html)
            self.assertIn('href="/open//Users/demo/schedules.md?view=code#L42"', live_html)
            self.assertIn('href="/open//Users/demo/doc.md#overview"', live_html)
            self.assertIn(
                'href="/open//Users/demo/with%20space/%E4%B8%AD%E6%96%87.md"',
                live_html,
            )
            self.assertIn('href="file://other-host/share/a.md"', live_html)
            self.assertIn('href="https://example.com"', live_html)
            self.assertIn('href="./rel.md"', live_html)
            self.assertIn('href="#links"', live_html)
            self.assertIn("<code>file:///Users/demo/inline.md</code>", live_html)
            self.assertIn('<a data-href="file:///Users/demo/attr.md" href="./rel.md">attr</a>', live_html)
            self.assertIn('src="/view//Users/demo/pic.png"', live_html)
            self.assertIn('src="/view//Users/demo/with%20space/%E5%9B%BE.png"', live_html)
            self.assertIn('src="file://other-host/share/pic.png"', live_html)
            self.assertIn('src="https://example.com/a.png"', live_html)
            self.assertIn(
                '<img data-src="file:///Users/demo/lazy.png" src="https://example.com/a.png">',
                live_html,
            )

    def test_download_and_export_preserve_file_links(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            md_path = root / "report.md"
            raw_md = (
                "# Links\n\n"
                "[doc](file:///Users/demo/doc.md)\n"
                "[range](file:///Users/demo/schedules.md#L129-L143)\n"
                "![pic](file:///Users/demo/pic.png)\n"
            )
            md_path.write_text(raw_md, encoding="utf-8")

            export_request = fserver.Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": fserver._route_url("/md", md_path),
                    "query_string": b"download=1",
                    "headers": [],
                }
            )
            export_html = asyncio.run(fserver.render_md(export_request, str(md_path))).body.decode("utf-8")
            self.assertIn('href="file:///Users/demo/doc.md"', export_html)
            self.assertIn('href="file:///Users/demo/schedules.md#L129-L143"', export_html)
            self.assertIn('src="file:///Users/demo/pic.png"', export_html)
            self.assertNotIn('href="/open/', export_html)
            self.assertNotIn('src="/view/', export_html)

            rendered_export = asyncio.run(fserver.render_markdown_file(md_path))
            self.assertIn('href="file:///Users/demo/doc.md"', rendered_export)
            self.assertIn('href="file:///Users/demo/schedules.md#L129-L143"', rendered_export)
            self.assertIn('src="file:///Users/demo/pic.png"', rendered_export)
            self.assertNotIn('href="/open/', rendered_export)
            self.assertNotIn('src="/view/', rendered_export)

            dl_resp = asyncio.run(fserver.download_file(str(md_path)))
            self.assertEqual(Path(dl_resp.path).read_text(encoding="utf-8"), raw_md)
            self.assertIn("attachment;", dl_resp.headers["content-disposition"])

    def test_two_space_nested_ordered_list_under_unordered_list(self):
        html = render(
            "- **Parent section**：\n"
            "  1. **First rule**：step one\n"
            "  2. **Second rule**：step two\n"
            "- **Sibling section**：next\n"
        )
        self.assertIn("<li><strong>Parent section</strong>：<ol>", html)
        self.assertIn("<li><strong>First rule</strong>：step one</li>", html)
        self.assertIn("<li><strong>Second rule</strong>：step two</li>", html)
        self.assertIn("</ol>\n</li>\n<li><strong>Sibling section</strong>：next</li>", html)

    def test_multi_level_two_and_three_space_and_four_space_nested_lists(self):
        html_2sp = render(
            "- level 1\n"
            "  - level 2\n"
            "    - level 3\n"
            "  - level 2b\n"
            "- level 1b\n"
        )
        self.assertEqual(html_2sp.count("<ul>"), 3)
        self.assertIn("<li>level 1<ul>\n<li>level 2<ul>\n<li>level 3</li>", html_2sp)
        self.assertIn("<li>level 2b</li>\n</ul>\n</li>\n<li>level 1b</li>", html_2sp)

        html_3sp = render(
            "1. parent\n"
            "   - child\n"
            "     - grandchild\n"
            "2. next\n"
        )
        self.assertIn("<ol>\n<li>parent<ul>\n<li>child<ul>\n<li>grandchild</li>", html_3sp)
        self.assertIn("</ul>\n</li>\n<li>next</li>\n</ol>", html_3sp)

        html_4sp = render(
            "- parent\n"
            "    1. child one\n"
            "    2. child two\n"
            "- next\n"
        )
        self.assertIn("<li>parent<ol>\n<li>child one</li>\n<li>child two</li>\n</ol>\n</li>", html_4sp)

    def test_nested_blocks_inside_two_and_three_space_lists(self):
        html_fence = render(
            "1. step\n"
            "\n"
            "   ```python\n"
            "   def f():\n"
            "       return 1\n"
            "   ```\n"
            "\n"
            "   follow-up note\n"
            "2. next step\n"
        )
        self.assertEqual(html_fence.count("<ol>"), 1)
        self.assertIn("codehilite", html_fence)
        self.assertIn("follow-up note", html_fence)
        self.assertIn("<li>\n<p>next step</p>\n</li>", html_fence)

        html_table_math_quote = render(
            "- item\n"
            "\n"
            "  | k | v |\n"
            "  | - | - |\n"
            "  | 1 | 2 |\n"
            "\n"
            "  $$\n"
            "  x^2\n"
            "  $$\n"
            "\n"
            "  > quoted line 1\n"
            "  > quoted line 2\n"
            "- next\n"
        )
        self.assertIn("<table>", html_table_math_quote)
        self.assertIn('<div class="arithmatex">', html_table_math_quote)
        self.assertIn("<blockquote>\n<p>quoted line 1<br />\nquoted line 2</p>\n</blockquote>", html_table_math_quote)
        self.assertIn("<li>\n<p>next</p>\n</li>", html_table_math_quote)

    def test_fenced_code_and_raw_html_are_not_modified(self):
        html_code = render(
            "```markdown\n"
            "- parent\n"
            "  1. child\n"
            "  2. child2\n"
            "```\n"
        )
        self.assertIn("  1. child", html_code)
        self.assertNotIn("    1. child", html_code)

        html_raw = render(
            "<pre>\n"
            "- parent\n"
            "  1. child\n"
            "</pre>\n"
        )
        self.assertIn("\n  1. child\n", html_raw)

    def test_blockquote_nested_lists_and_same_level_list_switches(self):
        html_bq = render(
            "> - parent\n"
            ">   1. one\n"
            ">   2. two\n"
            "> - next\n"
        )
        self.assertIn("<blockquote>\n<ul>\n<li>parent<ol>\n<li>one</li>\n<li>two</li>\n</ol>\n</li>", html_bq)

        html_switch = render(
            "- a\n"
            "- b\n"
            "3. c\n"
            "4. d\n"
        )
        self.assertIn("<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n<ol start=\"3\">\n<li>c</li>\n<li>d</li>\n</ol>", html_switch)

        html_hr = render(
            "- a\n"
            "- - -\n"
            "- b\n"
        )
        self.assertIn("<hr />", html_hr)

    def test_lists_interrupt_paragraphs_per_commonmark(self):
        html_ul = render(
            "**Section A**：\n"
            "- **Item 1**：alpha\n"
            "  1. sub one\n"
            "  2. sub two\n"
            "- **Item 2**：beta\n"
        )
        self.assertIn("<p><strong>Section A</strong>：</p>\n<ul>", html_ul)
        self.assertIn("<li><strong>Item 1</strong>：alpha<ol>\n<li>sub one</li>\n<li>sub two</li>\n</ol>\n</li>", html_ul)

        html_ol1 = render(
            "Steps:\n"
            "1. First step\n"
            "2. Second step\n"
        )
        self.assertIn("<p>Steps:</p>\n<ol>\n<li>First step</li>\n<li>Second step</li>\n</ol>", html_ol1)

        # CommonMark §5.2: ordered items not starting at 1 must not split a paragraph.
        html_year = render(
            "Released in\n"
            "2026. Enabled globally after that.\n"
        )
        self.assertNotIn("<ol", html_year)
        self.assertIn("2026. Enabled globally after that.", html_year)

        # Inside blockquote: paragraph followed directly by list + 2-space nested list.
        html_bq = render(
            "> **Changelog**:\n"
            "> - Entry points:\n"
            ">   1. Gateway\n"
            ">   2. Service\n"
        )
        self.assertIn("<blockquote>\n<p><strong>Changelog</strong>:</p>\n<ul>", html_bq)
        self.assertIn("<li>Entry points:<ol>\n<li>Gateway</li>\n<li>Service</li>\n</ol>\n</li>", html_bq)

        # Child paragraph inside a list item followed directly by a sub-list vs sibling item.
        html_child_para = render(
            "1. outer\n"
            "\n"
            "   detail:\n"
            "   - sub a\n"
            "   - sub b\n"
            "2. next outer\n"
        )
        self.assertIn("<p>detail:</p>\n<ul>\n<li>sub a</li>\n<li>sub b</li>\n</ul>", html_child_para)
        self.assertIn("<li>\n<p>next outer</p>\n</li>", html_child_para)

        # Display math block containing leading `- ` must not be split into a list.
        html_math = render(
            "$$\n"
            "x\n"
            "- y\n"
            "$$\n"
        )
        self.assertNotIn("<ul>", html_math)
        self.assertIn('<div class="arithmatex">\\[\nx\n- y\n\\]</div>', html_math)


if __name__ == "__main__":
    unittest.main()
