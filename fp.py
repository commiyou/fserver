"""Print fserver URLs for local files and directories."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from urllib.parse import quote

MARKDOWN_EXTENSIONS = {".md", ".markdown"}
TABLE_EXTENSIONS = {".csv", ".json", ".jsonl", ".ndjson", ".tsv", ".xls", ".xlsx"}
INLINE_TEXT_VIEW_EXTENSIONS = {".html", ".htm", ".svg"}
INLINE_VIEW_EXTENSIONS = INLINE_TEXT_VIEW_EXTENSIONS | {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".avif",
    ".pdf",
    ".mp3", ".mp4", ".webm", ".ogg", ".wav", ".m4a", ".m4v", ".mov",
}
EXCLUDED_DIRS = (
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
)
DEFAULT_PORT = 8113


def runtime_state_path() -> Path:
    """Return the user-level runtime state file written by fserver."""
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_home) / "fserver" / "runtime"


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID exists."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def read_runtime_port(state_path: Path | None = None) -> int | None:
    """Read the listening port from the runtime file when its PID is alive."""
    target = state_path or runtime_state_path()
    try:
        content = target.read_text(encoding="utf-8")
    except OSError:
        return None

    port: int | None = None
    pid: int | None = None
    for line in content.splitlines():
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        if key == "port":
            try:
                candidate = int(val)
            except ValueError:
                return None
            if 1 <= candidate <= 65535:
                port = candidate
        elif key == "pid":
            try:
                pid = int(val)
            except ValueError:
                return None

    if port is not None and pid is not None and _is_pid_alive(pid):
        return port
    return None


def default_port() -> int:
    """Resolve default port from FSERVER_PORT, live runtime state, or 8113."""
    env_raw = os.environ.get("FSERVER_PORT")
    if env_raw:
        try:
            env_port = int(env_raw.strip())
            if 1 <= env_port <= 65535:
                return env_port
        except ValueError:
            pass
    runtime_port = read_runtime_port()
    if runtime_port is not None:
        return runtime_port
    return DEFAULT_PORT


def default_host() -> str:
    """Return a browser-friendly default hostname for this machine."""
    hostname = socket.gethostname()
    fqdn = socket.getfqdn()
    if sys.platform == "darwin" and fqdn.endswith((".in-addr.arpa", ".ip6.arpa")):
        # On macOS, getfqdn() can reverse-resolve 127.0.0.1 to the unusable
        # DNS record 1.0.0.127.in-addr.arpa. The Bonjour hostname is usable.
        return hostname
    if fqdn.endswith((".in-addr.arpa", ".ip6.arpa")):
        return hostname
    return fqdn


def export_markdown_html(path: Path) -> Path:
    """Render a Markdown file and write a sibling .html file."""
    from fserver import render_markdown_file

    output_path = path.with_suffix(".html")
    html = asyncio.run(render_markdown_file(path))
    output_path.write_text(html, encoding="utf-8")
    return output_path


def _url(base_url: str, endpoint: str, path: Path, query: str = "") -> str:
    # Keep the leading slash in an absolute filesystem path. This produces
    # /md//absolute/path, which the existing catch-all routes resolve correctly.
    encoded_path = quote(path.as_posix(), safe="/")
    return f"{base_url}/{endpoint}/{encoded_path}{query}"


def build_links(path: Path, base_url: str) -> list[tuple[str, str]]:
    """Return the useful fserver links for one absolute path."""
    if path.is_dir():
        return [("list", _url(base_url, "list", path))]

    links = [
        ("list", _url(base_url, "list", path.parent)),
        ("download", _url(base_url, "download", path)),
    ]
    suffix = path.suffix.lower()
    if suffix in MARKDOWN_EXTENSIONS:
        links.extend(
            [
                ("markdown", _url(base_url, "md", path)),
                ("html", _url(base_url, "md", path, "?download=1")),
            ],
        )
    elif suffix == ".xlsx":
        links.extend(
            [
                ("xlsx", _url(base_url, "xlsx", path)),
                ("table", _url(base_url, "tsv", path, "?mode=tsv&reload=1")),
            ],
        )
    elif suffix in TABLE_EXTENSIONS:
        table_query = "?delim=%2C&reload=1" if suffix == ".csv" else "?reload=1"
        links.extend(
            [
                ("table", _url(base_url, "tsv", path, table_query)),
                ("excel", _url(base_url, "excel", path)),
            ],
        )
    elif suffix in INLINE_VIEW_EXTENSIONS:
        links.append(("view", _url(base_url, "view", path)))
        if suffix in INLINE_TEXT_VIEW_EXTENSIONS:
            links.append(("code", _url(base_url, "code", path)))

    return links


def _has_tty() -> bool:
    """Return True when an interactive terminal is available for fzf."""
    return sys.stdin.isatty() or sys.stderr.isatty()


def _build_fd_command(*, directory: bool, include_all: bool) -> list[str] | None:
    """Build a streaming NUL-delimited fd command, or return None if fd is unavailable."""
    fd = shutil.which("fd") or shutil.which("fdfind")
    if fd is None:
        return None
    entry_type = "d" if directory else "f"
    cmd = [fd, "--type", entry_type, "--hidden", "--no-ignore-vcs", "--print0", "--color", "never"]
    if include_all:
        cmd.append("--no-ignore")
    else:
        for excluded in EXCLUDED_DIRS:
            cmd.extend(["--exclude", excluded])
    return cmd


def iter_walk_paths(root: Path, *, directory: bool = False, include_all: bool = False) -> Iterator[str]:
    """Yield relative POSIX paths under root, pruning noisy directories unless include_all."""
    excluded = set() if include_all else set(EXCLUDED_DIRS)
    for current_dir, dirnames, filenames in os.walk(root):
        if excluded:
            dirnames[:] = [name for name in dirnames if name not in excluded]
        dirnames.sort()
        rel_dir = os.path.relpath(current_dir, root)
        prefix = "" if rel_dir == "." else rel_dir.replace(os.sep, "/") + "/"
        names = dirnames if directory else sorted(filenames)
        for name in names:
            yield f"{prefix}{name}"


def _build_fzf_command(
    fzf: str,
    query: str,
    *,
    directory: bool,
    fzf_args: list[str],
    multi: bool = True,
) -> list[str]:
    """Build the fzf invocation with streaming NUL I/O and optional initial query."""
    mode = "dir" if directory else "file"
    cmd = [
        fzf,
        "--height=40%",
        "--reverse",
        "--read0",
        "--print0",
        f"--prompt=fp({mode})> ",
    ]
    if multi:
        cmd.append("--multi")
    if query:
        cmd.extend(["--query", query, "--select-1", "--exit-0"])
    else:
        cmd.append("--exit-0")
    cmd.extend(fzf_args)
    return cmd


def _parse_fzf_selection(stdout_bytes: bytes, root: Path, *, directory: bool) -> list[Path]:
    """Decode NUL-delimited relative paths returned by fzf into resolved existing Paths."""
    selected: list[Path] = []
    seen: set[Path] = set()
    for raw_item in stdout_bytes.split(b"\0"):
        if not raw_item:
            continue
        candidate = (root / os.fsdecode(raw_item)).resolve()
        if candidate in seen or not candidate.exists():
            continue
        if directory and not candidate.is_dir():
            continue
        if not directory and not candidate.is_file():
            continue
        seen.add(candidate)
        selected.append(candidate)
    return selected


def pick_with_fzf(
    query: str,
    root: Path,
    *,
    directory: bool = False,
    include_all: bool = False,
    fzf_args: list[str] | None = None,
    multi: bool = True,
) -> tuple[list[Path], int]:
    """Stream relative paths under root into fzf and return (selected_paths, returncode)."""
    fzf = shutil.which("fzf")
    if fzf is None:
        return [], 127

    root = root.resolve()
    fzf_cmd = _build_fzf_command(
        fzf,
        query,
        directory=directory,
        fzf_args=fzf_args or [],
        multi=multi,
    )
    fd_cmd = _build_fd_command(directory=directory, include_all=include_all)

    if fd_cmd is not None:
        producer = subprocess.Popen(
            fd_cmd,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        picker: subprocess.Popen[bytes] | None = None
        try:
            picker = subprocess.Popen(
                fzf_cmd,
                cwd=root,
                stdin=producer.stdout,
                stdout=subprocess.PIPE,
            )
            assert producer.stdout is not None
            producer.stdout.close()
            assert picker.stdout is not None
            stdout_bytes = picker.stdout.read()
            picker.stdout.close()
            returncode = picker.wait()
        finally:
            if picker is not None and picker.poll() is None:
                picker.terminate()
                with suppress(subprocess.TimeoutExpired):
                    picker.wait(timeout=1)
            if producer.poll() is None:
                producer.terminate()
                try:
                    producer.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    producer.kill()
                    producer.wait()
    else:
        picker = subprocess.Popen(
            fzf_cmd,
            cwd=root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        stop_event = threading.Event()

        def _feed() -> None:
            assert picker.stdin is not None
            try:
                for rel_path in iter_walk_paths(root, directory=directory, include_all=include_all):
                    if stop_event.is_set():
                        break
                    picker.stdin.write(os.fsencode(rel_path) + b"\0")
            except (BrokenPipeError, OSError):
                pass
            finally:
                with suppress(OSError):
                    picker.stdin.close()

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        try:
            assert picker.stdout is not None
            stdout_bytes = picker.stdout.read()
            picker.stdout.close()
            returncode = picker.wait()
        finally:
            stop_event.set()
            if picker.poll() is None:
                picker.terminate()
                with suppress(subprocess.TimeoutExpired):
                    picker.wait(timeout=1)
            feeder.join(timeout=1)

    if returncode != 0:
        return [], returncode
    return _parse_fzf_selection(stdout_bytes, root, directory=directory), 0


def resolve_input_paths(
    raw_path: str,
    *,
    directory: bool,
    fzf_args: list[str],
    use_fzf: bool,
    include_all: bool = False,
    force_find: bool = False,
) -> list[Path]:
    """Resolve an existing local path directly, or fall back to fzf fuzzy path search."""
    direct_path = Path(raw_path).expanduser() if raw_path else None
    direct_is_valid = (
        direct_path is not None
        and direct_path.exists()
        and (not directory or direct_path.is_dir())
    )

    if not force_find and direct_is_valid:
        assert direct_path is not None
        return [direct_path.resolve()]

    can_search_query = force_find or (
        direct_path is not None
        and not direct_path.is_absolute()
        and not raw_path.startswith("~")
    )
    picker_available = use_fzf and can_search_query and shutil.which("fzf") is not None and _has_tty()

    if not picker_available:
        if force_find:
            if not use_fzf:
                print("fp: --find cannot be used with --no-fzf", file=sys.stderr)
            elif shutil.which("fzf") is None:
                print("fp: fzf not found in PATH", file=sys.stderr)
            else:
                print("fp: interactive terminal required for --find", file=sys.stderr)
        elif directory and direct_path is not None and direct_path.exists():
            print(f"can NOT find directory {raw_path}", file=sys.stderr)
        else:
            print(f"can NOT find {raw_path}", file=sys.stderr)
        return []

    selected, returncode = pick_with_fzf(
        raw_path,
        Path.cwd().resolve(),
        directory=directory,
        include_all=include_all,
        fzf_args=fzf_args,
    )
    if selected:
        return selected
    if returncode == 1:
        if directory:
            msg = f"can NOT find directory {raw_path}" if raw_path else "can NOT find any directory"
        else:
            msg = f"can NOT find {raw_path}" if raw_path else "can NOT find any file"
        print(msg, file=sys.stderr)
    else:
        label = f" for '{raw_path}'" if raw_path else ""
        print(f"fp: no selection{label}", file=sys.stderr)
    return []


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fp",
        description="Print absolute-path URLs for files and directories served by fserver.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        metavar="PATH",
        help="path or fuzzy query (defaults to the current directory unless -f/--find is set)",
    )
    parser.add_argument("--host", default=default_host(), help="server hostname or IP (default: local hostname)")
    parser.add_argument(
        "--port",
        type=int,
        default=default_port(),
        help="server port (default: FSERVER_PORT, running fserver, or 8113)",
    )
    parser.add_argument("--scheme", choices=("http", "https"), default="http", help="URL scheme (default: http)")
    parser.add_argument("--format", choices=("text", "json"), default="text", dest="output_format")
    parser.add_argument(
        "-f",
        "--find",
        action="store_true",
        help="search recursively with fzf (joins PATH args as query; works with no args)",
    )
    parser.add_argument(
        "-d",
        "--directory",
        action="store_true",
        help="only match directories",
    )
    parser.add_argument(
        "-a",
        "--all",
        action="store_true",
        dest="include_all",
        help="include normally excluded directories (.git, .venv, node_modules, etc.) when searching",
    )
    parser.add_argument(
        "--no-fzf",
        action="store_true",
        help="treat PATH arguments strictly as direct paths without invoking fzf",
    )
    parser.add_argument(
        "--fzf-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="pass one additional argument to fzf; may be repeated",
    )
    parser.add_argument(
        "--html",
        "--export-html",
        action="store_true",
        dest="export_html",
        help="render each Markdown input to a sibling .html file",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    base_url = f"{args.scheme}://{args.host}:{args.port}"
    results: list[dict[str, object]] = []
    exit_code = 0

    if args.find:
        queries = [(" ".join(args.paths), True)]
    else:
        queries = [(raw_path, False) for raw_path in (args.paths or ["."])]

    for raw_path, force_find in queries:
        matched_paths = resolve_input_paths(
            raw_path,
            directory=args.directory,
            fzf_args=args.fzf_arg,
            use_fzf=not args.no_fzf,
            include_all=args.include_all,
            force_find=force_find,
        )
        if not matched_paths:
            exit_code = 1
            continue
        for path in matched_paths:
            html_path: Path | None = None
            if args.export_html:
                if path.is_file() and path.suffix.lower() in MARKDOWN_EXTENSIONS:
                    try:
                        html_path = export_markdown_html(path)
                    except Exception as error:  # noqa: BLE001
                        print(f"can NOT export {raw_path or path}: {error}", file=sys.stderr)
                        exit_code = 1
                else:
                    print(f"can NOT export {raw_path or path}: expected a Markdown file", file=sys.stderr)
                    exit_code = 1
            links = build_links(path, base_url)
            result: dict[str, object] = {
                "input": raw_path,
                "path": str(path),
                "type": "directory" if path.is_dir() else "file",
                "links": [{"kind": kind, "url": url} for kind, url in links],
            }
            if html_path is not None:
                result["html_path"] = str(html_path)
            results.append(result)

    if args.output_format == "json":
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for index, item in enumerate(results):
            if len(results) > 1:
                print(f"[{item['path']}]")
            for link in item["links"]:  # type: ignore[union-attr]
                print(f"{link['kind']:<8} {link['url']}")  # type: ignore[index]
            if "html_path" in item:
                print(f"{'exported':<8} {item['html_path']}")
            if index < len(results) - 1:
                print()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
