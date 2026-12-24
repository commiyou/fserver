from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from urllib.parse import quote

import fserver


def _asgi_request(
    method: str,
    path: str,
    *,
    query: str = "",
    headers: dict[str, str] | None = None,
    expect_reraise: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    """Invoke fserver.app directly over ASGI and return (status, headers, body)."""
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": query.encode("ascii"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8113),
    }

    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    async def _run() -> None:
        try:
            await fserver.app(scope, receive, send)
        except Exception:
            if not expect_reraise:
                raise

    asyncio.run(_run())
    start = next(msg for msg in sent if msg["type"] == "http.response.start")
    resp_headers = {
        k.decode("latin-1").lower(): v.decode("latin-1")
        for k, v in start.get("headers", [])
    }
    body = b"".join(
        msg.get("body", b"") for msg in sent if msg["type"] == "http.response.body"
    )
    return start["status"], resp_headers, body


class HeadMethodTests(unittest.TestCase):
    def test_head_supported_on_get_routes_with_empty_body(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            md_file = root / "HANDOFF.md"
            md_file.write_text("# Handoff\n\nhello\n", encoding="utf-8")
            encoded_file = quote(str(md_file), safe="/")
            encoded_dir = quote(str(root), safe="/")

            status, headers, body = _asgi_request("HEAD", f"/open/{encoded_file}")
            self.assertEqual(status, 307)
            self.assertEqual(headers["location"], fserver._route_url("/md", md_file))
            self.assertEqual(body, b"")

            for prefix in ("/md", "/code", "/txt", "/download", "/view"):
                with self.subTest(prefix=prefix):
                    st, hdrs, resp_body = _asgi_request("HEAD", f"{prefix}/{encoded_file}")
                    self.assertEqual(st, 200)
                    self.assertEqual(resp_body, b"")
                    self.assertGreater(int(hdrs["content-length"]), 0)

            st_list, _, body_list = _asgi_request("HEAD", f"/list/{encoded_dir}")
            self.assertEqual(st_list, 200)
            self.assertEqual(body_list, b"")

            st_api, _, body_api = _asgi_request("HEAD", f"/api/list/{encoded_dir}")
            self.assertEqual(st_api, 200)
            self.assertEqual(body_api, b"")

    def test_head_rejected_on_post_only_upload_route(self):
        status, headers, body = _asgi_request("HEAD", "/upload//tmp")
        self.assertEqual(status, 405)
        self.assertIn("POST", headers.get("allow", ""))
        self.assertEqual(body, b"")

    def test_openapi_schema_has_no_duplicate_operation_id_warnings(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fserver.app.openapi_schema = None
            schema = fserver.app.openapi()
        self.assertIn("paths", schema)
        dup_warnings = [w for w in caught if "Duplicate Operation ID" in str(w.message)]
        self.assertEqual(dup_warnings, [])


class ErrorTracebackTests(unittest.TestCase):
    def test_unhandled_500_returns_traceback_for_html_text_and_json(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            bad_utf8 = Path(temp_dir) / "binary.md"
            bad_utf8.write_bytes(b"\x80\x81\x82\xff")
            path = f"/md/{quote(str(bad_utf8), safe='/')}"

            status_html, hdrs_html, body_html = _asgi_request(
                "GET",
                path,
                headers={"Accept": "text/html,application/xhtml+xml"},
                expect_reraise=True,
            )
            html_text = body_html.decode("utf-8")
            self.assertEqual(status_html, 500)
            self.assertIn("text/html", hdrs_html["content-type"])
            self.assertIn("UnicodeDecodeError", html_text)
            self.assertIn("Traceback (most recent call last):", html_text)
            self.assertIn("render_md", html_text)

            status_txt, hdrs_txt, body_txt = _asgi_request(
                "GET",
                path,
                headers={"Accept": "*/*"},
                expect_reraise=True,
            )
            plain_text = body_txt.decode("utf-8")
            self.assertEqual(status_txt, 500)
            self.assertIn("text/plain", hdrs_txt["content-type"])
            self.assertIn("HTTP 500 Internal Server Error (UnicodeDecodeError)", plain_text)
            self.assertIn("Traceback (most recent call last):", plain_text)
            self.assertIn("render_md", plain_text)

            status_json, hdrs_json, body_json = _asgi_request(
                "GET",
                path,
                headers={"Accept": "application/json"},
                expect_reraise=True,
            )
            payload = json.loads(body_json.decode("utf-8"))
            self.assertEqual(status_json, 500)
            self.assertIn("application/json", hdrs_json["content-type"])
            self.assertEqual(payload["status_code"], 500)
            self.assertEqual(payload["error_type"], "UnicodeDecodeError")
            self.assertIn("Traceback (most recent call last):", payload["traceback"])
            self.assertIn("render_md", payload["traceback"])

    def test_wrapped_http_500_preserves_original_exception_traceback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            bad_utf8 = Path(temp_dir) / "binary.txt"
            bad_utf8.write_bytes(b"\x80\x81\x82\xff")
            path = f"/txt/{quote(str(bad_utf8), safe='/')}"

            status, _, body = _asgi_request("GET", path, headers={"Accept": "*/*"})
            text = body.decode("utf-8")
            self.assertEqual(status, 500)
            self.assertIn("UnicodeDecodeError", text)
            self.assertIn("Traceback (most recent call last):", text)
            self.assertIn("get_txt_content", text)

    def test_api_http_error_returns_json_with_detail_and_traceback(self):
        status, headers, body = _asgi_request(
            "GET",
            "/api/list//ssd1/youbin/definitely_does_not_exist_12345",
            headers={"Accept": "text/html"},
        )
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(status, 404)
        self.assertIn("application/json", headers["content-type"])
        self.assertIn("Directory not found", payload["detail"])
        self.assertIn("Traceback (most recent call last):", payload["traceback"])
        self.assertIn("api_list", payload["traceback"])

    def test_method_not_allowed_preserves_allow_header_and_includes_traceback(self):
        status, headers, body = _asgi_request("POST", "/open//tmp/nonexistent")
        text = body.decode("utf-8")
        self.assertEqual(status, 405)
        self.assertIn("GET", headers.get("allow", ""))
        self.assertIn("Method Not Allowed", text)
        self.assertIn("Traceback (most recent call last):", text)

    def test_validation_error_returns_422_with_traceback(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            sample = Path(temp_dir) / "sample.py"
            sample.write_text("print(1)\n", encoding="utf-8")
            path = f"/code/{quote(str(sample), safe='/')}"

            status, _, body = _asgi_request("GET", path, query="start=notanint")
            text = body.decode("utf-8")
            self.assertEqual(status, 422)
            self.assertIn("start", text)
            self.assertIn("Traceback (most recent call last):", text)

    def test_head_error_returns_status_and_empty_body(self):
        status, headers, body = _asgi_request(
            "HEAD", "/open//ssd1/youbin/definitely_does_not_exist_12345"
        )
        self.assertEqual(status, 404)
        self.assertGreater(int(headers["content-length"]), 0)
        self.assertEqual(body, b"")


if __name__ == "__main__":
    unittest.main()
