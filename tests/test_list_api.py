from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import fserver
import pandas as pd
from starlette.requests import Request


class ListApiTests(unittest.TestCase):
    def test_directory_api_returns_entries_and_navigation(self):
        response = asyncio.run(fserver.api_list("tests/fixtures"))
        payload = json.loads(response.body)

        self.assertEqual(payload["path"], "tests/fixtures")
        self.assertTrue(payload["absolute_path"].endswith("/tests/fixtures"))
        self.assertGreaterEqual(payload["total"], 2)
        self.assertEqual(payload["breadcrumbs"][-1]["url"], "/list/tests/fixtures")

        files = {item["name"]: item for item in payload["items"]}
        self.assertEqual(files["wide.tsv"]["type"], "file")
        self.assertEqual(
            files["wide.tsv"]["url"],
            "/tsv/tests/fixtures/wide.tsv",
        )
        self.assertEqual(
            files["wide.tsv"]["preview_url"],
            "/tsv/tests/fixtures/wide.tsv",
        )
        self.assertEqual(
            files["wide.tsv"]["download_url"],
            "/download/tests/fixtures/wide.tsv",
        )
        self.assertEqual(
            files["simple.csv"]["url"],
            "/tsv/tests/fixtures/simple.csv?delim=%2C",
        )
        self.assertEqual(
            files["plain.txt"]["url"],
            "/code/tests/fixtures/plain.txt",
        )
        self.assertEqual(
            files["plain.txt"]["preview_url"],
            "/code/tests/fixtures/plain.txt",
        )
        self.assertEqual(
            files["plain.txt"]["download_url"],
            "/download/tests/fixtures/plain.txt",
        )

    def test_list_page_uses_the_tabulator_template(self):
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/list/tests/fixtures",
                "raw_path": b"/list/tests/fixtures",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
                "client": ("testclient", 1),
            }
        )
        response = asyncio.run(fserver.list_files(request, Path("tests/fixtures")))
        self.assertEqual(response.template.name, "list.html")
        self.assertIn("copy-path-button", response.body.decode())
        self.assertIn(str(Path("tests/fixtures").resolve()), response.body.decode())

    def test_absolute_paths_do_not_percent_encode_separators(self):
        absolute_directory = Path("tests/fixtures").resolve()
        files = {
            item["name"]: item
            for item in fserver.get_directory_contents(absolute_directory)
        }
        markdown_file = files["wide-table.md"]

        self.assertNotIn("%2F", markdown_file["url"])
        self.assertNotIn("%2F", markdown_file["preview_url"])
        self.assertNotIn("%2F", markdown_file["download_url"])
        self.assertTrue(markdown_file["url"].startswith("/md//"))
        self.assertTrue(markdown_file["preview_url"].startswith("/md//"))
        self.assertTrue(markdown_file["download_url"].startswith("/download//"))

        breadcrumbs = fserver.get_breadcrumbs(absolute_directory)
        self.assertTrue(breadcrumbs[-1]["url"].startswith("/list//"))
        self.assertNotIn("%2F", breadcrumbs[-1]["url"])

    def test_legacy_percent_encoded_list_urls_redirect_to_canonical_form(self):
        absolute_directory = Path("tests/fixtures").resolve()
        encoded_path = str(absolute_directory).replace("/", "%2F", 1)
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": str(absolute_directory),
                "raw_path": f"/list/{encoded_path}".encode(),
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
                "client": ("testclient", 1),
            }
        )
        response = asyncio.run(fserver.list_files(request, absolute_directory))

        self.assertEqual(response.status_code, 308)
        self.assertEqual(
            response.headers["location"],
            f"/list//{str(absolute_directory).lstrip('/')}",
        )

    def test_text_file_list_urls_open_code_viewer(self):
        file_path = Path("tests/fixtures/plain.txt")
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": "/list/tests/fixtures/plain.txt",
                "raw_path": b"/list/tests/fixtures/plain.txt",
                "headers": [],
                "query_string": b"",
                "scheme": "http",
                "server": ("testserver", 80),
                "client": ("testclient", 1),
            }
        )
        response = asyncio.run(fserver.list_files(request, file_path))

        self.assertEqual(response.status_code, 307)
        self.assertEqual(
            response.headers["location"],
            "/code/tests/fixtures/plain.txt",
        )

    def test_unsupported_file_urls_default_to_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            binary_path = Path(temp_dir) / "sample.bin"
            binary_path.write_bytes(b"\x00\x01\x02\xff")

            files = {
                item["name"]: item
                for item in fserver.get_directory_contents(temp_dir)
            }
            self.assertTrue(files["sample.bin"]["url"].startswith("/download/"))
            self.assertNotIn("preview_url", files["sample.bin"])

            list_route = fserver._route_url("/list", binary_path)
            request = Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": list_route,
                    "raw_path": list_route.encode(),
                    "headers": [],
                    "query_string": b"",
                    "scheme": "http",
                    "server": ("testserver", 80),
                    "client": ("testclient", 1),
                }
            )
            response = asyncio.run(fserver.list_files(request, binary_path))

            self.assertEqual(response.status_code, 307)
            self.assertEqual(
                response.headers["location"],
                fserver._route_url("/download", binary_path),
            )

    def test_xlsx_urls_open_the_xlsx_viewer(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            workbook_path = Path(temp_dir) / "sample.xlsx"
            pd.DataFrame({"name": ["example"], "count": [1]}).to_excel(
                workbook_path,
                index=False,
            )

            files = {
                item["name"]: item
                for item in fserver.get_directory_contents(temp_dir)
            }
            sample = files["sample.xlsx"]

            self.assertTrue(sample["url"].startswith("/xlsx/"))
            self.assertEqual(sample["url"], sample["preview_url"])
            self.assertTrue(sample["download_url"].startswith("/download/"))

            list_route = fserver._route_url("/list", workbook_path)
            request = Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": list_route,
                    "raw_path": list_route.encode(),
                    "headers": [],
                    "query_string": b"",
                    "scheme": "http",
                    "server": ("testserver", 80),
                    "client": ("testclient", 1),
                }
            )
            response = asyncio.run(fserver.list_files(request, workbook_path))

            self.assertEqual(response.status_code, 307)
            xlsx_route = response.headers["location"]
            self.assertTrue(xlsx_route.startswith("/xlsx/"))

            xlsx_request = Request(
                {
                    "type": "http",
                    "method": "GET",
                    "path": xlsx_route,
                    "raw_path": xlsx_route.encode(),
                    "headers": [],
                    "query_string": b"",
                    "scheme": "http",
                    "server": ("testserver", 80),
                    "client": ("testclient", 1),
                }
            )
            xlsx_response = asyncio.run(
                fserver.read_xlsx(xlsx_request, str(workbook_path))
            )

            self.assertEqual(xlsx_response.template.name, "xlsx.html")

    def test_inline_viewable_and_markdown_files_expose_view_code_and_download_urls(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "review.html").write_text("<h1>ok</h1>", encoding="utf-8")
            (root / "diagram.svg").write_text("<svg/>", encoding="utf-8")
            (root / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00")
            (root / "notes.markdown").write_text("# hi\n", encoding="utf-8")
            (root / "dockerfile").write_text("FROM alpine\n", encoding="utf-8")
            (root / ".env.local").write_text("A=1\n", encoding="utf-8")

            files = {
                item["name"]: item
                for item in fserver.get_directory_contents(root)
            }

            self.assertEqual(files["review.html"]["url"], fserver._route_url("/view", root / "review.html"))
            self.assertEqual(files["review.html"]["preview_url"], files["review.html"]["url"])
            self.assertEqual(files["review.html"]["code_url"], fserver._route_url("/code", root / "review.html"))
            self.assertEqual(files["review.html"]["download_url"], fserver._route_url("/download", root / "review.html"))

            self.assertEqual(files["diagram.svg"]["url"], fserver._route_url("/view", root / "diagram.svg"))
            self.assertEqual(files["diagram.svg"]["code_url"], fserver._route_url("/code", root / "diagram.svg"))

            self.assertEqual(files["photo.png"]["url"], fserver._route_url("/view", root / "photo.png"))
            self.assertEqual(files["photo.png"]["preview_url"], files["photo.png"]["url"])
            self.assertNotIn("code_url", files["photo.png"])

            self.assertEqual(files["notes.markdown"]["url"], fserver._route_url("/md", root / "notes.markdown"))
            self.assertEqual(files["notes.markdown"]["code_url"], fserver._route_url("/code", root / "notes.markdown"))

            self.assertEqual(files["dockerfile"]["url"], fserver._route_url("/code", root / "dockerfile"))
            self.assertEqual(files[".env.local"]["url"], fserver._route_url("/code", root / ".env.local"))


if __name__ == "__main__":
    unittest.main()
