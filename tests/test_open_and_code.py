from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fserver
from fastapi import HTTPException
from starlette.requests import Request


def _make_request(route_path: str, query: str = "") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": route_path,
            "raw_path": route_path.encode(),
            "headers": [],
            "query_string": query.encode(),
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 1),
        }
    )


class OpenRouteTests(unittest.TestCase):
    def test_open_routes_directories_and_known_formats(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            md_file = root / "report.md"
            markdown_file = root / "notes.markdown"
            html_file = root / "review.html"
            htm_file = root / "legacy.htm"
            svg_file = root / "diagram.svg"
            png_file = root / "image.png"
            pdf_file = root / "doc.pdf"
            tsv_file = root / "data.tsv"
            csv_file = root / "data.csv"
            py_file = root / "script.py"
            json_file = root / "payload.json"
            jsonl_file = root / "records.jsonl"
            log_file = root / "run.log"
            env_local = root / ".env.local"
            dockerfile_prod = root / "Dockerfile.prod"
            lower_dockerfile = root / "dockerfile"
            script_no_ext = root / "myscript"
            binary_no_ext = root / "blob"
            binary_ext = root / "archive.bin"

            md_file.write_text("# title\n", encoding="utf-8")
            markdown_file.write_text("# notes\n", encoding="utf-8")
            html_file.write_text("<!doctype html><h1>ok</h1>\n", encoding="utf-8")
            htm_file.write_text("<html><body>ok</body></html>\n", encoding="utf-8")
            svg_file.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>\n', encoding="utf-8")
            png_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
            pdf_file.write_bytes(b"%PDF-1.7\n\x00")
            tsv_file.write_text("a\tb\n1\t2\n", encoding="utf-8")
            csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
            py_file.write_text("print('ok')\n", encoding="utf-8")
            json_file.write_text('{"ok": true}\n', encoding="utf-8")
            jsonl_file.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
            log_file.write_text("INFO started\n", encoding="utf-8")
            env_local.write_text("PORT=8113\n", encoding="utf-8")
            dockerfile_prod.write_text("FROM python:3.12\n", encoding="utf-8")
            lower_dockerfile.write_text("FROM alpine\n", encoding="utf-8")
            script_no_ext.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
            binary_no_ext.write_bytes(b"ELF\x00\x01\x02")
            binary_ext.write_bytes(b"\x00\x01\x02")

            cases = [
                (str(root), fserver._route_url("/list", root)),
                (str(md_file), fserver._route_url("/md", md_file)),
                (str(markdown_file), fserver._route_url("/md", markdown_file)),
                (str(html_file), fserver._route_url("/view", html_file)),
                (str(htm_file), fserver._route_url("/view", htm_file)),
                (str(svg_file), fserver._route_url("/view", svg_file)),
                (str(png_file), fserver._route_url("/view", png_file)),
                (str(pdf_file), fserver._route_url("/view", pdf_file)),
                (str(tsv_file), fserver._route_url("/tsv", tsv_file)),
                (str(csv_file), f"{fserver._route_url('/tsv', csv_file)}?delim=%2C"),
                (str(py_file), fserver._route_url("/code", py_file)),
                (str(json_file), fserver._route_url("/code", json_file)),
                (str(jsonl_file), fserver._route_url("/code", jsonl_file)),
                (str(log_file), fserver._route_url("/code", log_file)),
                (str(env_local), fserver._route_url("/code", env_local)),
                (str(dockerfile_prod), fserver._route_url("/code", dockerfile_prod)),
                (str(lower_dockerfile), fserver._route_url("/code", lower_dockerfile)),
                (str(script_no_ext), fserver._route_url("/code", script_no_ext)),
                (str(binary_no_ext), fserver._route_url("/download", binary_no_ext)),
                (str(binary_ext), fserver._route_url("/download", binary_ext)),
            ]

            for raw_input, expected in cases:
                with self.subTest(raw_input=raw_input):
                    response = asyncio.run(fserver.open_path(raw_input))
                    self.assertEqual(response.status_code, 307)
                    self.assertEqual(response.headers["location"], expected)

    def test_open_parses_line_specs_without_breaking_literal_colons(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            py_file = root / "app.py"
            py_file.write_text("line1\nline2\nline3\n", encoding="utf-8")
            literal_colon = root / "file:12"
            literal_colon.write_text("literal\n", encoding="utf-8")

            base_code_url = fserver._route_url("/code", py_file)
            cases = [
                (f"{py_file}:84", f"{base_code_url}#L84"),
                (f"{py_file}:84:12", f"{base_code_url}#L84"),
                (f"{py_file}:84-95", f"{base_code_url}#L84-L95"),
                (f"{py_file}:95-84", f"{base_code_url}#L84-L95"),
                (str(literal_colon), fserver._route_url("/code", literal_colon)),
            ]

            for raw_input, expected in cases:
                with self.subTest(raw_input=raw_input):
                    response = asyncio.run(fserver.open_path(raw_input))
                    self.assertEqual(response.status_code, 307)
                    self.assertEqual(response.headers["location"], expected)

    def test_open_adds_line_query_for_large_line_or_large_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            small_file = root / "small.py"
            small_file.write_text("x = 1\n", encoding="utf-8")

            response = asyncio.run(fserver.open_path(f"{small_file}:15000"))
            self.assertEqual(response.status_code, 307)
            self.assertEqual(
                response.headers["location"],
                f"{fserver._route_url('/code', small_file)}?line=15000#L15000",
            )

            with mock.patch.object(fserver, "CODE_FULL_MAX_BYTES", 4):
                response2 = asyncio.run(fserver.open_path(f"{small_file}:2"))
            self.assertEqual(response2.status_code, 307)
            self.assertEqual(
                response2.headers["location"],
                f"{fserver._route_url('/code', small_file)}?line=2#L2",
            )

    def test_open_missing_path_raises_404(self):
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(fserver.open_path("/ssd1/youbin/definitely_does_not_exist_12345.py"))
        self.assertEqual(ctx.exception.status_code, 404)


    def test_open_expands_tilde_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            home = Path(temp_dir)
            subdir = home / "subdir"
            subdir.mkdir()
            script = home / "script.py"
            script.write_text("line1\n" * 25, encoding="utf-8")

            with mock.patch.object(fserver.Path, "home", return_value=home):
                resp_line = asyncio.run(fserver.open_path("~/script.py:12"))
                self.assertEqual(resp_line.status_code, 307)
                self.assertEqual(resp_line.headers["location"], fserver._route_url("/code", script) + "#L12")

                resp_range = asyncio.run(fserver.open_path("~/script.py:12-20"))
                self.assertEqual(resp_range.status_code, 307)
                self.assertEqual(
                    resp_range.headers["location"],
                    fserver._route_url("/code", script) + "#L12-L20",
                )

                resp_subdir = asyncio.run(fserver.open_path("~/subdir/"))
                self.assertEqual(resp_subdir.status_code, 307)
                self.assertEqual(resp_subdir.headers["location"], fserver._route_url("/list", subdir))

                resp_home = asyncio.run(fserver.open_path("~"))
                self.assertEqual(resp_home.status_code, 307)
                self.assertEqual(resp_home.headers["location"], fserver._route_url("/list", home))

    def test_open_line_spec_routes_rendered_text_formats_to_code_and_supports_view_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            html_file = root / "review.html"
            svg_file = root / "icon.svg"
            md_file = root / "guide.markdown"
            csv_file = root / "data.csv"
            png_file = root / "photo.png"

            html_file.write_text("<html>\n<body>hi</body>\n</html>\n", encoding="utf-8")
            svg_file.write_text("<svg>\n<rect/>\n</svg>\n", encoding="utf-8")
            md_file.write_text("# head\n\nbody\n", encoding="utf-8")
            csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
            png_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")

            line_cases = [
                (f"{html_file}:2", f"{fserver._route_url('/code', html_file)}#L2"),
                (f"{svg_file}:1-3", f"{fserver._route_url('/code', svg_file)}#L1-L3"),
                (f"{md_file}:3", f"{fserver._route_url('/code', md_file)}#L3"),
                (f"{csv_file}:2", f"{fserver._route_url('/code', csv_file)}#L2"),
                (f"{png_file}:2", fserver._route_url("/view", png_file)),
            ]
            for raw_input, expected in line_cases:
                with self.subTest(raw_input=raw_input):
                    resp = asyncio.run(fserver.open_path(raw_input))
                    self.assertEqual(resp.status_code, 307)
                    self.assertEqual(resp.headers["location"], expected)

            override_cases = [
                (str(html_file), "code", fserver._route_url("/code", html_file)),
                (f"{html_file}:2", "source", f"{fserver._route_url('/code', html_file)}#L2"),
                (str(html_file), "download", fserver._route_url("/download", html_file)),
                (str(html_file), "raw", fserver._route_url("/txt", html_file)),
                (str(csv_file), "table", f"{fserver._route_url('/tsv', csv_file)}?delim=%2C"),
            ]
            for raw_input, view_mode, expected in override_cases:
                with self.subTest(raw_input=raw_input, view=view_mode):
                    resp = asyncio.run(fserver.open_path(raw_input, view=view_mode))
                    self.assertEqual(resp.status_code, 307)
                    self.assertEqual(resp.headers["location"], expected)

            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(fserver.open_path(str(html_file), view="bogus"))
            self.assertEqual(ctx.exception.status_code, 400)


class ViewAndDownloadRouteTests(unittest.TestCase):
    def test_view_serves_inline_and_download_sets_attachment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            html_file = root / "复核.html"
            svg_file = root / "chart.svg"
            html_file.write_text("<!doctype html><p>ok</p>", encoding="utf-8")
            svg_file.write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")

            view_route = fserver._route_url("/view", html_file)
            view_resp = asyncio.run(fserver.view_file(_make_request(view_route), str(html_file)))
            self.assertEqual(view_resp.media_type, "text/html")
            self.assertNotIn("content-disposition", view_resp.headers)

            svg_route = fserver._route_url("/view", svg_file)
            svg_resp = asyncio.run(fserver.view_file(_make_request(svg_route), str(svg_file)))
            self.assertEqual(svg_resp.media_type, "image/svg+xml")
            self.assertNotIn("content-disposition", svg_resp.headers)

            dl_resp = asyncio.run(fserver.download_file(str(html_file)))
            self.assertIn("attachment;", dl_resp.headers["content-disposition"])
            self.assertIn("filename*=utf-8''", dl_resp.headers["content-disposition"])

            dl_svg = asyncio.run(fserver.download_file(str(svg_file)))
            self.assertEqual(
                dl_svg.headers["content-disposition"],
                'attachment; filename="chart.svg"',
            )

    def test_view_redirects_directory_and_legacy_percent_encoded_url(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            html_file = root / "page.html"
            html_file.write_text("<p>hi</p>", encoding="utf-8")

            dir_resp = asyncio.run(
                fserver.view_file(_make_request(fserver._route_url("/view", root)), str(root))
            )
            self.assertEqual(dir_resp.status_code, 307)
            self.assertEqual(dir_resp.headers["location"], fserver._route_url("/list", root))

            encoded = str(html_file).replace("/", "%2F", 1)
            legacy_resp = asyncio.run(
                fserver.view_file(_make_request(f"/view/{encoded}"), str(html_file))
            )
            self.assertEqual(legacy_resp.status_code, 308)
            self.assertEqual(
                legacy_resp.headers["location"],
                f"/view//{str(html_file).lstrip('/')}",
            )

            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(
                    fserver.view_file(_make_request("/view//missing.html"), "/missing.html")
                )
            self.assertEqual(ctx.exception.status_code, 404)


class CodeViewerTests(unittest.TestCase):
    def test_code_renders_escaped_lines_breadcrumbs_and_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            py_file = Path(temp_dir) / "demo.py"
            py_file.write_text("x = '<script>alert(1)</script>'\ny = 2\n", encoding="utf-8")

            route = fserver._route_url("/code", py_file)
            response = asyncio.run(fserver.read_code(_make_request(route), str(py_file)))
            body = response.body.decode("utf-8")

            self.assertEqual(response.template.name, "code.html")
            self.assertIn("copy-path-button", body)
            self.assertIn('id="L1"', body)
            self.assertIn('id="L2"', body)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", body)
            self.assertNotIn("<script>alert(1)</script>", body)
            self.assertIn('"python"', body)

    def test_code_windowed_pagination_start_and_line(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "big.log"
            log_file.write_text(
                "".join(f"line-{i}\n" for i in range(1, 101)),
                encoding="utf-8",
            )

            route = fserver._route_url("/code", log_file)
            resp_start = asyncio.run(
                fserver.read_code(
                    _make_request(route, "start=10&limit=5"),
                    str(log_file),
                    start=10,
                    limit=5,
                )
            )
            body_start = resp_start.body.decode("utf-8")
            self.assertIn('id="L10"', body_start)
            self.assertIn('id="L14"', body_start)
            self.assertNotIn('id="L9"', body_start)
            self.assertNotIn('id="L15"', body_start)
            self.assertIn("上一页", body_start)
            self.assertIn("下一页", body_start)

            resp_line = asyncio.run(
                fserver.read_code(
                    _make_request(route, "line=50&limit=20"),
                    str(log_file),
                    line=50,
                    limit=20,
                )
            )
            body_line = resp_line.body.decode("utf-8")
            self.assertIn('id="L45"', body_line)
            self.assertIn('id="L50"', body_line)
            self.assertIn('id="L64"', body_line)
            self.assertNotIn('id="L44"', body_line)

    def test_code_redirects_binary_directory_and_legacy_percent_encoded_url(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bin_file = root / "data.bin"
            bin_file.write_bytes(b"abc\x00def")
            py_file = root / "hello.py"
            py_file.write_text("pass\n", encoding="utf-8")

            bin_route = fserver._route_url("/code", bin_file)
            bin_resp = asyncio.run(fserver.read_code(_make_request(bin_route), str(bin_file)))
            self.assertEqual(bin_resp.status_code, 307)
            self.assertEqual(bin_resp.headers["location"], fserver._route_url("/download", bin_file))

            dir_route = fserver._route_url("/code", root)
            dir_resp = asyncio.run(fserver.read_code(_make_request(dir_route), str(root)))
            self.assertEqual(dir_resp.status_code, 307)
            self.assertEqual(dir_resp.headers["location"], fserver._route_url("/list", root))

            encoded = str(py_file).replace("/", "%2F", 1)
            legacy_resp = asyncio.run(
                fserver.read_code(_make_request(f"/code/{encoded}"), str(py_file))
            )
            self.assertEqual(legacy_resp.status_code, 308)
            self.assertEqual(
                legacy_resp.headers["location"],
                f"/code//{str(py_file).lstrip('/')}",
            )

            png_file = root / "shot.png"
            png_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
            png_route = fserver._route_url("/code", png_file)
            png_resp = asyncio.run(fserver.read_code(_make_request(png_route), str(png_file)))
            self.assertEqual(png_resp.status_code, 307)
            self.assertEqual(png_resp.headers["location"], fserver._route_url("/view", png_file))

    def test_code_topbar_links_for_html_csv_jsonl_and_markdown(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            html_file = root / "review.html"
            csv_file = root / "items.csv"
            jsonl_file = root / "events.jsonl"
            markdown_file = root / "doc.markdown"

            html_file.write_text("<h1>Hello</h1>\n", encoding="utf-8")
            csv_file.write_text("a,b\n1,2\n", encoding="utf-8")
            jsonl_file.write_text('{"a": 1}\n', encoding="utf-8")
            markdown_file.write_text("# Doc\n", encoding="utf-8")

            html_resp = asyncio.run(
                fserver.read_code(_make_request(fserver._route_url("/code", html_file)), str(html_file))
            )
            html_body = html_resp.body.decode("utf-8")
            self.assertIn(f'href="{fserver._route_url("/view", html_file)}"', html_body)

            csv_resp = asyncio.run(
                fserver.read_code(_make_request(fserver._route_url("/code", csv_file)), str(csv_file))
            )
            self.assertEqual(
                csv_resp.context["tsv_url"],
                f"{fserver._route_url('/tsv', csv_file)}?delim=%2C",
            )

            jsonl_resp = asyncio.run(
                fserver.read_code(_make_request(fserver._route_url("/code", jsonl_file)), str(jsonl_file))
            )
            self.assertEqual(jsonl_resp.context["tsv_url"], fserver._route_url("/tsv", jsonl_file))

            md_resp = asyncio.run(
                fserver.read_code(_make_request(fserver._route_url("/code", markdown_file)), str(markdown_file))
            )
            self.assertEqual(md_resp.context["md_url"], fserver._route_url("/md", markdown_file))
            self.assertEqual(md_resp.context["language"], "markdown")


if __name__ == "__main__":
    unittest.main()
