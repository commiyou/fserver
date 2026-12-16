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
from pathlib import Path
from urllib.parse import quote

TABLE_EXTENSIONS = {".csv", ".json", ".ndjson", ".tsv", ".xls", ".xlsx"}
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
    if suffix == ".md":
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
        links.extend(
            [
                ("table", _url(base_url, "tsv", path, "?reload=1")),
                ("excel", _url(base_url, "excel", path)),
            ],
        )

    return links


def find_named_paths(name: str, root: Path, directory: bool = False) -> list[Path]:
    """Find paths whose final component exactly matches name."""
    if not name or Path(name).name != name:
        return []

    root = root.resolve()
    entries: list[Path] = []
    fd = shutil.which("fd")
    completed: subprocess.CompletedProcess[str] | None = None
    if fd is not None:
        entry_type = "d" if directory else "f"
        completed = subprocess.run(
            [fd, "--type", entry_type, "--fixed-strings", "--", name, str(root)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            entries = [Path(line).resolve() for line in completed.stdout.splitlines() if line]

    if completed is None or completed.returncode != 0:
        if directory:
            found_directories: list[Path] = []
            for current_directory, directory_names, _file_names in os.walk(root):
                for directory_name in directory_names:
                    if directory_name == name:
                        found_directories.append((Path(current_directory) / directory_name).resolve())
            entries = found_directories
        else:
            found_files: list[Path] = []
            for current_directory, _directory_names, file_names in os.walk(root):
                if name in file_names:
                    found_files.append((Path(current_directory) / name).resolve())
            entries = found_files

    return sorted(
        {
            path
            for path in entries
            if path.name == name and path.exists() and (path.is_dir() if directory else path.is_file())
        },
    )


def select_with_fzf(paths: list[Path], name: str, fzf_args: list[str]) -> Path | None:
    """Let the user choose one path with fzf, returning None if cancelled."""
    fzf = shutil.which("fzf")
    if fzf is None:
        return None

    current_directory = Path.cwd().resolve()
    display_paths: dict[str, Path] = {}
    for path in paths:
        try:
            display = path.relative_to(current_directory).as_posix()
        except ValueError:
            display = path.as_posix()
        display_paths[display] = path

    mode = "dir" if paths and paths[0].is_dir() else "file"
    completed = subprocess.run(
        [
            fzf,
            "--height=40%",
            "--reverse",
            f"--prompt=fp({mode}:{name})> ",
            "--read0",
            "--print0",
            *fzf_args,
        ],
        input="\0".join(display_paths) + "\0",
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None

    selected = completed.stdout.removesuffix("\0")
    return display_paths.get(selected)


def resolve_input_path(raw_path: str, directory: bool, fzf_args: list[str], use_fzf: bool) -> Path | None:
    """Resolve a direct path, falling back to exact basename lookup."""
    direct_path = Path(raw_path).expanduser()
    direct_is_valid = direct_path.exists() and (not directory or direct_path.is_dir())
    picker_available = use_fzf and shutil.which("fzf") is not None
    search_by_name = picker_available and Path(raw_path).name == raw_path

    if not search_by_name:
        if direct_is_valid:
            return direct_path.resolve()
        if directory and direct_path.exists():
            print(f"can NOT find directory {raw_path}", file=sys.stderr)
        else:
            print(f"can NOT find {raw_path}", file=sys.stderr)
        return None

    matches = find_named_paths(raw_path, Path.cwd(), directory=directory)
    if direct_is_valid:
        matches = sorted(set(matches) | {direct_path.resolve()})
    if not matches:
        print(f"can NOT find {raw_path}", file=sys.stderr)
        return None
    if len(matches) == 1:
        return matches[0]

    selected = select_with_fzf(matches, raw_path, fzf_args)
    if selected is not None:
        return selected
    print(f"fp: no selection for '{raw_path}'", file=sys.stderr)
    return None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fp",
        description="Print absolute-path URLs for files and directories served by fserver.",
    )
    parser.add_argument("paths", nargs="*", metavar="PATH", help="file or directory (defaults to the current directory)")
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
        "-d",
        "--directory",
        action="store_true",
        help="only match directories when fzf picks a bare PATH name",
    )
    parser.add_argument(
        "--no-fzf",
        action="store_true",
        help="treat bare PATH names as direct paths instead of searching with fzf",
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
    input_paths = args.paths or ["."]
    base_url = f"{args.scheme}://{args.host}:{args.port}"
    results: list[dict[str, object]] = []
    exit_code = 0

    for raw_path in input_paths:
        path = resolve_input_path(
            raw_path,
            directory=args.directory,
            fzf_args=args.fzf_arg,
            use_fzf=not args.no_fzf,
        )
        if path is None:
            exit_code = 1
            continue
        html_path: Path | None = None
        if args.export_html:
            if path.is_file() and path.suffix.lower() == ".md":
                try:
                    html_path = export_markdown_html(path)
                except Exception as error:  # noqa: BLE001
                    print(f"can NOT export {raw_path}: {error}", file=sys.stderr)
                    exit_code = 1
            else:
                print(f"can NOT export {raw_path}: expected a Markdown file", file=sys.stderr)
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
