from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import fp


class DefaultHostTests(unittest.TestCase):
    @patch.object(fp.sys, "platform", "darwin")
    @patch.object(fp.socket, "gethostname", return_value="mbp-baidu.local")
    @patch.object(fp.socket, "getfqdn", return_value="1.0.0.127.in-addr.arpa")
    def test_macos_uses_hostname_instead_of_reverse_loopback_name(self, _getfqdn, _gethostname):
        self.assertEqual(fp.default_host(), "mbp-baidu.local")

    @patch.object(fp.sys, "platform", "darwin")
    @patch.object(fp.socket, "gethostname", return_value="mbp-baidu.local")
    @patch.object(fp.socket, "getfqdn", return_value="mbp.example.com")
    def test_macos_keeps_valid_fqdn(self, _getfqdn, _gethostname):
        self.assertEqual(fp.default_host(), "mbp.example.com")

    @patch.object(fp.sys, "platform", "linux")
    @patch.object(fp.socket, "gethostname", return_value="devbox")
    @patch.object(fp.socket, "getfqdn", return_value="devbox.example.com")
    def test_other_platforms_keep_fqdn(self, _getfqdn, _gethostname):
        self.assertEqual(fp.default_host(), "devbox.example.com")



class DefaultPortTests(unittest.TestCase):
    def test_env_overrides_runtime_state(self):
        with tempfile.TemporaryDirectory() as td:
            state_dir = Path(td) / "fserver"
            state_dir.mkdir(parents=True)
            (state_dir / "runtime").write_text(f"port=8115\npid={os.getpid()}\n", encoding="utf-8")
            with patch.dict(os.environ, {"XDG_STATE_HOME": td, "FSERVER_PORT": "8119"}, clear=False):
                self.assertEqual(fp.default_port(), 8119)

    def test_live_runtime_state_used_when_env_unset(self):
        with tempfile.TemporaryDirectory() as td:
            state_dir = Path(td) / "fserver"
            state_dir.mkdir(parents=True)
            (state_dir / "runtime").write_text(f"port=8115\npid={os.getpid()}\n", encoding="utf-8")
            env = {k: v for k, v in os.environ.items() if k != "FSERVER_PORT"}
            env["XDG_STATE_HOME"] = td
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(fp.default_port(), 8115)

    def test_stale_runtime_state_falls_back_to_default(self):
        with tempfile.TemporaryDirectory() as td:
            state_dir = Path(td) / "fserver"
            state_dir.mkdir(parents=True)
            (state_dir / "runtime").write_text("port=8115\npid=999999\n", encoding="utf-8")
            env = {k: v for k, v in os.environ.items() if k != "FSERVER_PORT"}
            env["XDG_STATE_HOME"] = td
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(fp, "_is_pid_alive", return_value=False),
            ):
                self.assertEqual(fp.default_port(), 8113)

    def test_explicit_cli_port_overrides_env_and_runtime_state(self):
        with tempfile.TemporaryDirectory() as td:
            state_dir = Path(td) / "fserver"
            state_dir.mkdir(parents=True)
            (state_dir / "runtime").write_text(f"port=8115\npid={os.getpid()}\n", encoding="utf-8")
            target = Path(td) / "demo.txt"
            target.write_text("hi\n", encoding="utf-8")
            stdout = io.StringIO()
            with (
                patch.dict(os.environ, {"XDG_STATE_HOME": td, "FSERVER_PORT": "8119"}, clear=False),
                redirect_stdout(stdout),
            ):
                exit_code = fp.main(["--host", "localhost", "--port", "8120", str(target)])
            self.assertEqual(exit_code, 0)
            self.assertIn("http://localhost:8120/list/", stdout.getvalue())


class HtmlExportTests(unittest.TestCase):
    def test_html_flag_writes_sibling_html_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            markdown_path = Path(temporary_directory) / "示例.md"
            markdown_path.write_text("# 标题\n\n正文。\n", encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = fp.main(["--html", "--host", "localhost", str(markdown_path)])

            html_path = markdown_path.with_suffix(".html")
            resolved_html_path = markdown_path.resolve().with_suffix(".html")
            self.assertEqual(exit_code, 0)
            self.assertTrue(html_path.is_file())
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("<!DOCTYPE html>", html)
            self.assertIn("<h1", html)
            self.assertIn("标题</h1>", html)
            self.assertIn(f"exported {resolved_html_path}", stdout.getvalue())

    def test_html_flag_is_reported_in_json_output(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            markdown_path = Path(temporary_directory) / "example.md"
            markdown_path.write_text("# Example\n", encoding="utf-8")

            stdout = io.StringIO()
            with redirect_stdout(stdout):
                exit_code = fp.main(
                    ["--html", "--format", "json", "--host", "localhost", str(markdown_path)],
                )

            result = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 0)
            self.assertEqual(result[0]["html_path"], str(markdown_path.resolve().with_suffix(".html")))

    def test_html_flag_rejects_non_markdown_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            text_path = Path(temporary_directory) / "example.txt"
            text_path.write_text("plain text\n", encoding="utf-8")

            with redirect_stdout(io.StringIO()):
                exit_code = fp.main(["--html", "--host", "localhost", str(text_path)])

            self.assertEqual(exit_code, 1)
            self.assertFalse(text_path.with_suffix(".html").exists())


class PathPickerTests(unittest.TestCase):
    def test_unique_nested_basename_is_resolved_with_fzf(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            nested = root / "a" / "b"
            nested.mkdir(parents=True)
            target = nested / "picker-fixture.md"
            target.write_text("# README\n", encoding="utf-8")

            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "find_named_paths", return_value=[target.resolve()]),
                patch.object(fp, "select_with_fzf") as select,
            ):
                resolved = fp.resolve_input_path("picker-fixture.md", directory=False, fzf_args=[], use_fzf=True)

            self.assertEqual(resolved, target.resolve())
            select.assert_not_called()

    def test_existing_basename_is_still_searchable_with_fzf(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            direct = root / "data.txt"
            nested = root / "nested" / "data.txt"
            nested.parent.mkdir()
            direct.write_text("direct\n", encoding="utf-8")
            nested.write_text("nested\n", encoding="utf-8")

            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "find_named_paths", return_value=[nested.resolve()]),
                patch.object(fp, "select_with_fzf", return_value=nested.resolve()) as select,
            ):
                resolved = fp.resolve_input_path("data.txt", directory=False, fzf_args=[], use_fzf=True)

            self.assertEqual(resolved, nested.resolve())
            select.assert_called_once()

    def test_existing_path_wins_without_fzf(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            direct = root / "data.txt"
            nested = root / "nested" / "data.txt"
            nested.parent.mkdir()
            direct.write_text("direct\n", encoding="utf-8")
            nested.write_text("nested\n", encoding="utf-8")

            with (
                chdir(root),
                patch.object(fp, "find_named_paths") as find,
            ):
                resolved = fp.resolve_input_path("data.txt", directory=False, fzf_args=[], use_fzf=False)

            self.assertEqual(resolved, direct.resolve())
            find.assert_not_called()

    def test_missing_bare_name_without_fzf_does_not_search(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            nested = root / "nested" / "data.txt"
            nested.parent.mkdir()
            nested.write_text("nested\n", encoding="utf-8")

            stderr = io.StringIO()
            with (
                chdir(root),
                patch.object(fp, "find_named_paths") as find,
                patch("sys.stderr", stderr),
            ):
                resolved = fp.resolve_input_path("data.txt", directory=False, fzf_args=[], use_fzf=False)

            self.assertIsNone(resolved)
            find.assert_not_called()
            self.assertIn("can NOT find data.txt", stderr.getvalue())

    def test_directory_lookup_only_returns_directories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            target = root / "source"
            target.mkdir()
            (root / "file.txt").write_text("not a directory\n", encoding="utf-8")

            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "find_named_paths", return_value=[target.resolve()]),
            ):
                resolved = fp.resolve_input_path("source", directory=True, fzf_args=[], use_fzf=True)

            self.assertEqual(resolved, target.resolve())

    def test_multiple_matches_are_passed_to_fzf(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "first" / "data.txt"
            second = root / "second" / "data.txt"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_text("first\n", encoding="utf-8")
            second.write_text("second\n", encoding="utf-8")

            with (
                patch.object(fp, "find_named_paths", return_value=[first.resolve(), second.resolve()]),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "select_with_fzf", return_value=second.resolve()) as select,
            ):
                resolved = fp.resolve_input_path("data.txt", directory=False, fzf_args=[], use_fzf=True)

            self.assertEqual(resolved, second.resolve())
            select.assert_called_once()

if __name__ == "__main__":
    unittest.main()
