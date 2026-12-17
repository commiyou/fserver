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
    def test_existing_local_path_wins_directly_without_searching(self):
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
                patch.object(fp, "_has_tty", return_value=True),
                patch.object(fp, "pick_with_fzf") as pick,
            ):
                resolved = fp.resolve_input_paths(
                    "data.txt",
                    directory=False,
                    fzf_args=[],
                    use_fzf=True,
                )
                parent_resolved = fp.resolve_input_paths(
                    "..",
                    directory=False,
                    fzf_args=[],
                    use_fzf=True,
                )

            self.assertEqual(resolved, [direct.resolve()])
            self.assertEqual(parent_resolved, [root.parent.resolve()])
            pick.assert_not_called()

    def test_missing_relative_query_including_subpath_uses_fzf_and_supports_multi_select(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            first = root / "runs" / "b3" / "attempt_11" / "review.html"
            second = root / "runs" / "b3" / "attempt_12" / "review.html"
            first.parent.mkdir(parents=True)
            second.parent.mkdir(parents=True)
            first.write_text("<h1>11</h1>\n", encoding="utf-8")
            second.write_text("<h1>12</h1>\n", encoding="utf-8")

            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "_has_tty", return_value=True),
                patch.object(
                    fp,
                    "pick_with_fzf",
                    return_value=([first.resolve(), second.resolve()], 0),
                ) as pick,
            ):
                resolved = fp.resolve_input_paths(
                    "b3/review",
                    directory=False,
                    fzf_args=["--exact"],
                    use_fzf=True,
                )

            self.assertEqual(resolved, [first.resolve(), second.resolve()])
            pick.assert_called_once_with(
                "b3/review",
                root.resolve(),
                directory=False,
                include_all=False,
                fzf_args=["--exact"],
            )

    def test_missing_absolute_home_no_fzf_or_non_tty_does_not_invoke_fzf(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            nested = root / "nested" / "review.html"
            nested.parent.mkdir()
            nested.write_text("<p>hi</p>\n", encoding="utf-8")

            cases = [
                ("/definitely/missing/file.txt", True, True),
                ("~/definitely_missing_fp_file_12345.txt", True, True),
                ("review", False, True),
                ("review", True, False),
            ]
            for raw_input, use_fzf, has_tty in cases:
                with self.subTest(raw_input=raw_input, use_fzf=use_fzf, has_tty=has_tty):
                    stderr = io.StringIO()
                    with (
                        chdir(root),
                        patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                        patch.object(fp, "_has_tty", return_value=has_tty),
                        patch.object(fp, "pick_with_fzf") as pick,
                        patch("sys.stderr", stderr),
                    ):
                        resolved = fp.resolve_input_paths(
                            raw_input,
                            directory=False,
                            fzf_args=[],
                            use_fzf=use_fzf,
                        )
                    self.assertEqual(resolved, [])
                    pick.assert_not_called()
                    self.assertIn(f"can NOT find {raw_input}", stderr.getvalue())

    def test_zero_match_and_cancel_exit_immediately_with_clear_messages(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)

            stderr_nomatch = io.StringIO()
            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "_has_tty", return_value=True),
                patch.object(fp, "pick_with_fzf", return_value=([], 1)),
                patch("sys.stderr", stderr_nomatch),
            ):
                res1 = fp.resolve_input_paths("missing", directory=False, fzf_args=[], use_fzf=True)
            self.assertEqual(res1, [])
            self.assertIn("can NOT find missing", stderr_nomatch.getvalue())

            stderr_cancel = io.StringIO()
            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "_has_tty", return_value=True),
                patch.object(fp, "pick_with_fzf", return_value=([], 130)),
                patch("sys.stderr", stderr_cancel),
            ):
                res2 = fp.resolve_input_paths("review", directory=False, fzf_args=[], use_fzf=True)
            self.assertEqual(res2, [])
            self.assertIn("fp: no selection for 'review'", stderr_cancel.getvalue())

    def test_find_flag_joins_multi_token_query_and_forces_search_even_when_local_exists(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            local_file = root / "data.txt"
            nested_file = root / "runs" / "b3" / "data.txt"
            nested_file.parent.mkdir(parents=True)
            local_file.write_text("local\n", encoding="utf-8")
            nested_file.write_text("nested\n", encoding="utf-8")

            stdout = io.StringIO()
            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "_has_tty", return_value=True),
                patch.object(
                    fp,
                    "pick_with_fzf",
                    return_value=([local_file.resolve(), nested_file.resolve()], 0),
                ) as pick,
                redirect_stdout(stdout),
            ):
                exit_code = fp.main(["--host", "localhost", "--port", "8113", "-f", "b3", "data"])

            self.assertEqual(exit_code, 0)
            pick.assert_called_once_with(
                "b3 data",
                root.resolve(),
                directory=False,
                include_all=False,
                fzf_args=[],
            )
            self.assertIn(str(local_file.resolve()), stdout.getvalue())
            self.assertIn(str(nested_file.resolve()), stdout.getvalue())

    def test_find_flag_with_no_args_opens_empty_query_picker(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            target = root / "review.html"
            target.write_text("<h1>ok</h1>\n", encoding="utf-8")

            stdout = io.StringIO()
            with (
                chdir(root),
                patch.object(fp.shutil, "which", return_value="/usr/bin/fzf"),
                patch.object(fp, "_has_tty", return_value=True),
                patch.object(fp, "pick_with_fzf", return_value=([target.resolve()], 0)) as pick,
                redirect_stdout(stdout),
            ):
                exit_code = fp.main(["--host", "localhost", "--port", "8113", "-f"])

            self.assertEqual(exit_code, 0)
            pick.assert_called_once_with(
                "",
                root.resolve(),
                directory=False,
                include_all=False,
                fzf_args=[],
            )
            self.assertIn("/view/", stdout.getvalue())

    def test_iter_walk_paths_and_fd_command_include_runs_and_prune_noisy_dirs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / ".git").mkdir()
            (root / ".git" / "config").write_text("x", encoding="utf-8")
            (root / ".venv").mkdir()
            (root / ".venv" / "pyvenv.cfg").write_text("x", encoding="utf-8")
            (root / "runs" / "b3").mkdir(parents=True)
            (root / "runs" / "b3" / "review.html").write_text("<p>ok</p>", encoding="utf-8")
            (root / ".env.local").write_text("A=1\n", encoding="utf-8")

            default_files = list(fp.iter_walk_paths(root, directory=False, include_all=False))
            self.assertIn("runs/b3/review.html", default_files)
            self.assertIn(".env.local", default_files)
            self.assertNotIn(".git/config", default_files)
            self.assertNotIn(".venv/pyvenv.cfg", default_files)

            all_files = list(fp.iter_walk_paths(root, directory=False, include_all=True))
            self.assertIn(".git/config", all_files)
            self.assertIn(".venv/pyvenv.cfg", all_files)

            dirs_only = list(fp.iter_walk_paths(root, directory=True, include_all=False))
            self.assertEqual(dirs_only, ["runs", "runs/b3"])

        with patch.object(fp.shutil, "which", side_effect=lambda name: "/usr/bin/fd" if name == "fd" else None):
            fd_cmd = fp._build_fd_command(directory=False, include_all=False)
            assert fd_cmd is not None
            self.assertIn("--no-ignore-vcs", fd_cmd)
            self.assertIn("--hidden", fd_cmd)
            self.assertIn("--print0", fd_cmd)
            self.assertIn(".git", fd_cmd)
            self.assertIn(".venv", fd_cmd)

            fd_all_cmd = fp._build_fd_command(directory=True, include_all=True)
            assert fd_all_cmd is not None
            self.assertIn("--type", fd_all_cmd)
            self.assertIn("d", fd_all_cmd)
            self.assertIn("--no-ignore", fd_all_cmd)
            self.assertNotIn("--exclude", fd_all_cmd)

    def test_build_fzf_command_sets_query_select_1_exit_0_and_multi(self):
        cmd_with_query = fp._build_fzf_command(
            "/usr/bin/fzf",
            "b3 review",
            directory=False,
            fzf_args=["--border"],
        )
        self.assertIn("--query", cmd_with_query)
        self.assertIn("b3 review", cmd_with_query)
        self.assertIn("--select-1", cmd_with_query)
        self.assertIn("--exit-0", cmd_with_query)
        self.assertIn("--multi", cmd_with_query)
        self.assertIn("--read0", cmd_with_query)
        self.assertIn("--print0", cmd_with_query)
        self.assertEqual(cmd_with_query[-1], "--border")

        cmd_empty = fp._build_fzf_command(
            "/usr/bin/fzf",
            "",
            directory=True,
            fzf_args=[],
        )
        self.assertNotIn("--query", cmd_empty)
        self.assertNotIn("--select-1", cmd_empty)
        self.assertIn("--exit-0", cmd_empty)
        self.assertIn("--prompt=fp(dir)> ", cmd_empty)

    def test_pick_with_fzf_streams_walk_and_fd_pipelines_end_to_end(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            (root / "runs" / "b3").mkdir(parents=True)
            target_a = root / "runs" / "b3" / "review 1.html"
            target_b = root / "runs" / "b3" / "复核.html"
            target_a.write_text("<h1>1</h1>", encoding="utf-8")
            target_b.write_text("<h1>2</h1>", encoding="utf-8")

            fake_fzf = bin_dir / "fzf"
            fake_fzf.write_text(
                f"#!{fp.sys.executable}\n"
                "import sys\n"
                "args = sys.argv[1:]\n"
                "query = args[args.index('--query') + 1] if '--query' in args else ''\n"
                "items = [x for x in sys.stdin.buffer.read().split(b'\\0') if x]\n"
                "matched = [x for x in items if query.encode() in x]\n"
                "if not matched:\n"
                "    sys.exit(1)\n"
                "sys.stdout.buffer.write(b'\\0'.join(matched) + b'\\0')\n",
                encoding="utf-8",
            )
            fake_fzf.chmod(0o755)

            fake_fd = bin_dir / "fd"
            fake_fd.write_text(
                f"#!{fp.sys.executable}\n"
                "import sys\n"
                "sys.stdout.buffer.write(b'runs/b3/review 1.html\\0runs/b3/\\xe5\\xa4\\x8d\\xe6\\xa0\\xb8.html\\0')\n",
                encoding="utf-8",
            )
            fake_fd.chmod(0o755)

            # 1. os.walk streaming fallback (no fd)
            with patch.object(
                fp.shutil,
                "which",
                side_effect=lambda name: str(fake_fzf) if name == "fzf" else None,
            ):
                selected, rc = fp.pick_with_fzf("b3", root)
                self.assertEqual(rc, 0)
                self.assertEqual(selected, [target_a.resolve(), target_b.resolve()])

                none_selected, none_rc = fp.pick_with_fzf("no-such-token", root)
                self.assertEqual(none_rc, 1)
                self.assertEqual(none_selected, [])

            # 2. fd -> fzf OS pipe streaming path
            with patch.object(
                fp.shutil,
                "which",
                side_effect=lambda name: {
                    "fzf": str(fake_fzf),
                    "fd": str(fake_fd),
                }.get(name),
            ):
                selected_fd, rc_fd = fp.pick_with_fzf("review", root)
                self.assertEqual(rc_fd, 0)
                self.assertEqual(selected_fd, [target_a.resolve()])


class BuildLinksTests(unittest.TestCase):
    def test_build_links_for_inline_viewable_csv_jsonl_and_markdown(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            html_file = root / "review.html"
            png_file = root / "shot.png"
            csv_file = root / "items.csv"
            jsonl_file = root / "events.jsonl"
            markdown_file = root / "notes.markdown"
            for f in (html_file, png_file, csv_file, jsonl_file, markdown_file):
                f.write_text("x\n", encoding="utf-8")

            html_links = dict(fp.build_links(html_file, "http://localhost:8113"))
            self.assertTrue(html_links["view"].startswith("http://localhost:8113/view/"))
            self.assertTrue(html_links["code"].startswith("http://localhost:8113/code/"))

            png_links = dict(fp.build_links(png_file, "http://localhost:8113"))
            self.assertTrue(png_links["view"].startswith("http://localhost:8113/view/"))
            self.assertNotIn("code", png_links)

            csv_links = dict(fp.build_links(csv_file, "http://localhost:8113"))
            self.assertIn("?delim=%2C&reload=1", csv_links["table"])

            jsonl_links = dict(fp.build_links(jsonl_file, "http://localhost:8113"))
            self.assertIn("/tsv/", jsonl_links["table"])
            self.assertIn("/excel/", jsonl_links["excel"])

            md_links = dict(fp.build_links(markdown_file, "http://localhost:8113"))
            self.assertIn("/md/", md_links["markdown"])
            self.assertIn("?download=1", md_links["html"])

if __name__ == "__main__":
    unittest.main()
