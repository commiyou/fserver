import argparse
import codecs
import datetime
import html as html_mod
import http
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import tempfile
import traceback
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Annotated, Any, Optional

import aiofiles
import human_readable
import markdown as md_lib
from markdown.extensions import Extension as MdExtension
from markdown.preprocessors import Preprocessor as MdPreprocessor
import pandas as pd
from cachetools import TTLCache
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import PlainTextResponse
from fastapi.routing import APIRoute
from fastapi.templating import Jinja2Templates
from pandas import DataFrame, ExcelWriter
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import FileResponse, JSONResponse, RedirectResponse
from starlette.routing import Match

from xlsx_viewer import (
    get_workbook_meta,
    load_xlsx_workbook,
    resolve_sheet,
    slice_sheet_data,
)

cache = TTLCache(maxsize=30, ttl=3600 * 48)  # 缓存最多10个文件，每个文件缓存48h

# Excel 不允许的控制字符（TAB/LF/CR 除外）
_EXCEL_ILLEGAL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Excel 临时文件目录
EXCEL_TEMP_DIR = Path(tempfile.gettempdir()) / "fserver_excel"
EXCEL_TEMP_DIR.mkdir(exist_ok=True)


def _clean_for_excel(df: DataFrame) -> DataFrame:
    """移除 DataFrame 中 Excel 不支持的控制字符。"""
    def _clean(val: Any) -> Any:
        if isinstance(val, str):
            return _EXCEL_ILLEGAL_CHARS_RE.sub("", val)
        return val
    return df.map(_clean)


DEFAULT_PORT = 8113
DEFAULT_PORT_SCAN_END = 8132


def runtime_state_path() -> Path:
    """Return the user-level state file path recording the active fserver port and PID."""
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(state_home) / "fserver" / "runtime"


def _parse_valid_port(raw: str | None) -> int | None:
    """Parse a TCP port string in 1..65535, returning None if invalid."""
    if not raw:
        return None
    try:
        port = int(raw.strip())
    except ValueError:
        return None
    return port if 1 <= port <= 65535 else None


def _parse_port_from_argv(argv: list[str]) -> int | None:
    """Extract --port/-p value from an argument list."""
    for index, arg in enumerate(argv):
        if arg in ("--port", "-p") and index + 1 < len(argv):
            return _parse_valid_port(argv[index + 1])
        for prefix in ("--port=", "-p="):
            if arg.startswith(prefix):
                return _parse_valid_port(arg[len(prefix) :])
    return None


def _detect_active_port() -> int:
    """Detect the listening port from env, argv, parent cmdline (for reloader), or default."""
    env_port = _parse_valid_port(os.environ.get("FSERVER_PORT"))
    if env_port is not None:
        return env_port

    argv_port = _parse_port_from_argv(sys.argv)
    if argv_port is not None:
        return argv_port

    proc_cmdline = Path(f"/proc/{os.getppid()}/cmdline")
    if proc_cmdline.is_file():
        with suppress(OSError):
            parent_args = [part for part in proc_cmdline.read_bytes().decode("utf-8", errors="ignore").split("\0") if part]
            parent_port = _parse_port_from_argv(parent_args)
            if parent_port is not None:
                return parent_port

    return DEFAULT_PORT


def _write_runtime_state(port: int, pid: int | None = None) -> Path:
    """Atomically write the active port and PID to the runtime state file."""
    target = runtime_state_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    active_pid = pid if pid is not None else os.getpid()
    fd, tmp_name = tempfile.mkstemp(prefix=".runtime.", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"port={port}\npid={active_pid}\n")
        os.replace(tmp_name, target)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise
    return target


def _cleanup_runtime_state(pid: int | None = None) -> None:
    """Remove the runtime state file only if it still belongs to the given PID."""
    target = runtime_state_path()
    if not target.is_file():
        return
    expected_pid = pid if pid is not None else os.getpid()
    recorded_pid: int | None = None
    with suppress(OSError):
        for line in target.read_text(encoding="utf-8").splitlines():
            key, _, val = line.partition("=")
            if key.strip() == "pid":
                try:
                    recorded_pid = int(val.strip())
                except ValueError:
                    recorded_pid = None
    if recorded_pid == expected_pid:
        with suppress(OSError):
            target.unlink()


def _is_port_available(host: str, port: int) -> bool:
    """Return True if port is free on loopback and can be bound on host."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.05):
            return False
    except OSError:
        pass

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _parse_port_range(raw: str | None) -> tuple[int, int]:
    """Parse start-end range from FSERVER_PORT_RANGE, falling back to defaults."""
    if raw:
        parts = raw.strip().split("-", 1)
        if len(parts) == 2:
            start = _parse_valid_port(parts[0])
            end = _parse_valid_port(parts[1])
            if start is not None and end is not None and start <= end:
                return start, end
    return DEFAULT_PORT, DEFAULT_PORT_SCAN_END


def select_available_port(
    host: str = "0.0.0.0",
    preferred_port: int | None = None,
    start: int = DEFAULT_PORT,
    end: int = DEFAULT_PORT_SCAN_END,
) -> int:
    """Select an available TCP port or validate an explicitly requested preferred_port."""
    if preferred_port is not None:
        if not _is_port_available(host, preferred_port):
            raise RuntimeError(f"Port {preferred_port} is already in use")
        return preferred_port

    for candidate in range(start, end + 1):
        if _is_port_available(host, candidate):
            return candidate
    raise RuntimeError(f"No available port found in range {start}-{end}")


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Publish the running port/PID on startup and clean up if owned on shutdown."""
    with suppress(OSError):
        _write_runtime_state(_detect_active_port(), os.getpid())
    try:
        yield
    finally:
        with suppress(OSError):
            _cleanup_runtime_state(os.getpid())


class _GetHeadRoute(APIRoute):
    """Allow HEAD requests on GET routes without duplicating OpenAPI operations."""

    def matches(self, scope: dict[str, Any]) -> tuple[Match, dict[str, Any]]:
        if scope["type"] == "http" and scope.get("method") == "HEAD" and "GET" in self.methods:
            return super().matches({**scope, "method": "GET"})
        return super().matches(scope)

    async def handle(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http" and scope.get("method") == "HEAD" and "GET" in self.methods:
            async def _head_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.body":
                    message = {**message, "body": b""}
                await send(message)

            await self.app(scope, receive, _head_send)
            return
        await super().handle(scope, receive, send)


app = FastAPI(lifespan=_lifespan)
app.router.route_class = _GetHeadRoute
templates = Jinja2Templates(directory="templates")


def _format_exception_traceback(exc: BaseException) -> str:
    """Format an exception (including chained causes/contexts) into a traceback string."""
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def _http_status_phrase(status_code: int) -> str:
    """Return the standard HTTP reason phrase for a status code."""
    try:
        return http.HTTPStatus(status_code).phrase
    except ValueError:
        return "Error"


def _wants_json_error(request: Request) -> bool:
    """Return True when the caller is an API endpoint or prefers JSON responses."""
    if request.url.path.startswith("/api/"):
        return True
    accept = request.headers.get("accept", "").lower()
    return "application/json" in accept and "text/html" not in accept


def _wants_html_error(request: Request) -> bool:
    """Return True when the caller is a browser expecting HTML."""
    if _wants_json_error(request):
        return False
    accept = request.headers.get("accept", "").lower()
    return "text/html" in accept or "application/xhtml+xml" in accept


def _format_detail_text(detail: Any) -> str:
    """Render an error detail payload as readable text."""
    if isinstance(detail, str):
        return detail
    return json.dumps(detail, ensure_ascii=False, indent=2)


def _render_error_html(
    *,
    status_code: int,
    phrase: str,
    method: str,
    target: str,
    error_type: str,
    detail_text: str,
    tb_text: str,
) -> str:
    """Render a self-contained HTML error page with full Python traceback."""
    esc = html_mod.escape
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{status_code} {esc(phrase)}</title>
  <style>
    body {{
      margin: 0; padding: 24px; background: #f6f8fa; color: #1f2328;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    }}
    .card {{
      max-width: 1100px; margin: 0 auto; background: #fff;
      border: 1px solid #d0d7de; border-radius: 8px; overflow: hidden;
      box-shadow: 0 1px 3px rgba(0,0,0,.06);
    }}
    .header {{
      padding: 16px 20px; background: #fff5f5; border-bottom: 1px solid #f5c2c7;
    }}
    .status {{
      display: inline-block; padding: 2px 8px; border-radius: 4px;
      background: #cf222e; color: #fff; font-weight: 600; font-size: 14px;
      margin-right: 8px;
    }}
    .title {{ font-size: 18px; font-weight: 600; color: #82071e; }}
    .meta {{
      margin-top: 8px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px; color: #57606a; word-break: break-all;
    }}
    .section {{ padding: 16px 20px; border-top: 1px solid #eaeef2; }}
    .section:first-of-type {{ border-top: none; }}
    .label {{ font-size: 12px; font-weight: 600; color: #57606a; text-transform: uppercase; margin-bottom: 8px; }}
    pre {{
      margin: 0; padding: 14px 16px; background: #f6f8fa; border: 1px solid #d0d7de;
      border-radius: 6px; overflow-x: auto; font-size: 13px; line-height: 1.5;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      white-space: pre-wrap; word-break: break-word;
    }}
  </style>
</head>
<body>
  <div class="card">
    <div class="header">
      <div><span class="status">{status_code}</span><span class="title">{esc(phrase)} ({esc(error_type)})</span></div>
      <div class="meta">{esc(method)} {esc(target)}</div>
    </div>
    <div class="section">
      <div class="label">Detail</div>
      <pre>{esc(detail_text)}</pre>
    </div>
    <div class="section">
      <div class="label">Traceback</div>
      <pre>{esc(tb_text)}</pre>
    </div>
  </div>
</body>
</html>"""


def _build_error_response(
    request: Request,
    *,
    status_code: int,
    detail: Any,
    exc: BaseException,
    headers: dict[str, str] | None = None,
) -> Response:
    """Return a JSON, HTML, or plain-text error response that always includes the Python traceback."""
    if status_code in {204, 304}:
        return Response(status_code=status_code, headers=headers)

    phrase = _http_status_phrase(status_code)
    root_exc = exc.__cause__ or exc.__context__ or exc
    error_type = type(root_exc).__name__
    tb_text = _format_exception_traceback(exc)
    target = request.url.path + (f"?{request.url.query}" if request.url.query else "")

    if _wants_json_error(request):
        response: Response = JSONResponse(
            status_code=status_code,
            content={
                "detail": detail,
                "status_code": status_code,
                "error_type": error_type,
                "method": request.method,
                "path": target,
                "traceback": tb_text,
            },
            headers=headers,
        )
    else:
        detail_text = _format_detail_text(detail)
        if _wants_html_error(request):
            html = _render_error_html(
                status_code=status_code,
                phrase=phrase,
                method=request.method,
                target=target,
                error_type=error_type,
                detail_text=detail_text,
                tb_text=tb_text,
            )
            response = Response(
                content=html,
                status_code=status_code,
                media_type="text/html; charset=utf-8",
                headers=headers,
            )
        else:
            text = (
                f"HTTP {status_code} {phrase} ({error_type})\n"
                f"Request: {request.method} {target}\n"
                f"Detail: {detail_text}\n\n"
                f"{tb_text}"
            )
            response = PlainTextResponse(text, status_code=status_code, headers=headers)

    if request.method == "HEAD":
        response.body = b""
    return response


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(request: Request, exc: StarletteHTTPException) -> Response:
    return _build_error_response(
        request,
        status_code=exc.status_code,
        detail=exc.detail,
        exc=exc,
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError) -> Response:
    return _build_error_response(
        request,
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail=jsonable_encoder(exc.errors()),
        exc=exc,
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> Response:
    detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return _build_error_response(
        request,
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=detail,
        exc=exc,
    )


def _quote_route_path(path: Path) -> str:
    """Percent-encode path components while preserving filesystem separators."""
    from urllib.parse import quote

    absolute = bool(path.parts and path.parts[0].startswith("/"))
    parts = [
        quote(part, safe="")
        for part in path.parts
        if part and not part.startswith("/") and part != "."
    ]
    encoded = "/".join(parts)
    return f"/{encoded}" if absolute else encoded


def _route_url(prefix: str, path: Path) -> str:
    """Build a route URL without encoding filesystem separators."""
    return f"{prefix}/{_quote_route_path(path)}"


MARKDOWN_EXTENSIONS = {".md", ".markdown"}

INLINE_TEXT_VIEW_EXTENSIONS = {".html", ".htm", ".svg"}

INLINE_BINARY_VIEW_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".avif",
    ".pdf",
    ".mp3", ".mp4", ".webm", ".ogg", ".wav", ".m4a", ".m4v", ".mov",
}

INLINE_VIEW_EXTENSIONS = INLINE_TEXT_VIEW_EXTENSIONS | INLINE_BINARY_VIEW_EXTENSIONS

CODE_TEXT_EXTENSIONS = {
    ".py", ".pyi", ".sh", ".bash", ".zsh", ".fish",
    ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx",
    ".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env",
    ".sql", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
    ".java", ".kt", ".scala", ".rb", ".php", ".pl", ".lua", ".r", ".m", ".swift",
    ".css", ".scss", ".less", ".xml",
    ".log", ".txt", ".out", ".err", ".diff", ".patch",
    ".mk", ".cmake", ".proto", ".thrift", ".graphql", ".tf", ".hcl",
    ".dockerfile", ".gitignore", ".gitattributes", ".editorconfig", ".vim", ".tmux",
}

CODE_TEXT_FILENAMES = {
    "Makefile", "makefile", "GNUmakefile", "Dockerfile", "Justfile",
    "Procfile", "Jenkinsfile", "Vagrantfile", "README", "LICENSE",
    "NOTICE", "CHANGELOG", "AGENTS", "CLAUDE",
    ".bashrc", ".zshrc", ".zshenv", ".profile", ".vimrc", ".tmux.conf",
    ".gitignore", ".gitattributes", ".editorconfig", ".env",
}
CODE_TEXT_FILENAMES_LOWER = {name.lower() for name in CODE_TEXT_FILENAMES}
CODE_TEXT_NAME_PREFIXES = (".env.", "dockerfile.", "makefile.")

KNOWN_BINARY_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".avif", ".heic", ".tif", ".tiff",
    ".pdf", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".zst", ".lz4", ".snappy",
    ".whl", ".so", ".dylib", ".dll", ".exe", ".o", ".a", ".pyc", ".pyo",
    ".class", ".jar", ".parquet", ".feather", ".arrow", ".orc", ".avro", ".db", ".sqlite", ".sqlite3",
    ".xls", ".xlsm", ".doc", ".docx", ".ppt", ".pptx", ".odt", ".ods", ".epub",
    ".hdf5", ".h5", ".npy", ".npz", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".pkl", ".pickle", ".pb",
    ".bin", ".dat", ".mp3", ".mp4", ".mov", ".avi", ".wav", ".webm", ".mkv", ".m4v", ".m4a", ".ogg", ".flac", ".aac",
    ".ttf", ".otf", ".woff", ".woff2",
}

CODE_LANGUAGE_MAP = {
    ".py": "python", ".pyi": "python",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash", ".fish": "bash",
    ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript", ".jsx": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".json": "json", ".jsonl": "json", ".ndjson": "json",
    ".yaml": "yaml", ".yml": "yaml",
    ".toml": "ini", ".ini": "ini", ".cfg": "ini", ".conf": "ini", ".env": "ini",
    ".sql": "sql",
    ".go": "go",
    ".rs": "rust",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp",
    ".java": "java",
    ".kt": "kotlin",
    ".scala": "scala",
    ".rb": "ruby",
    ".php": "php",
    ".pl": "perl",
    ".lua": "lua",
    ".r": "r",
    ".swift": "swift",
    ".html": "xml", ".htm": "xml", ".xml": "xml", ".svg": "xml",
    ".css": "css", ".scss": "scss", ".less": "less",
    ".diff": "diff", ".patch": "diff",
    ".mk": "makefile", ".cmake": "cmake",
    ".dockerfile": "dockerfile",
    ".md": "markdown", ".markdown": "markdown",
    ".proto": "protobuf",
    ".graphql": "graphql",
    ".vim": "vim",
    "makefile": "makefile", "gnumakefile": "makefile",
    "dockerfile": "dockerfile",
    ".bashrc": "bash", ".zshrc": "bash", ".zshenv": "bash", ".profile": "bash",
}

CODE_FULL_MAX_BYTES = 1 * 1024 * 1024
CODE_FULL_MAX_LINES = 10_000
CODE_WINDOW_LINES = 1_000
CODE_MAX_WINDOW_LINES = 5_000
CODE_SNIFF_BYTES = 8192
_LINE_SPEC_RE = re.compile(
    r"^(?P<path>.+?):(?P<start>[1-9]\d*)(?:-(?P<end>[1-9]\d*)|:(?P<col>\d+))?$"
)


def _is_known_text_file(path: Path) -> bool:
    """Return True if path matches a known text/code extension or filename."""
    name_lower = path.name.lower()
    return (
        path.suffix.lower() in CODE_TEXT_EXTENSIONS
        or name_lower in CODE_TEXT_FILENAMES_LOWER
        or name_lower.startswith(CODE_TEXT_NAME_PREFIXES)
    )


def _looks_like_text_file(path: Path) -> bool:
    """Sniff up to 8 KiB to detect UTF-8 text files when extension is unknown."""
    suffix = path.suffix.lower()
    if suffix in INLINE_BINARY_VIEW_EXTENSIONS or suffix in KNOWN_BINARY_EXTENSIONS:
        return False
    if (
        _is_known_text_file(path)
        or suffix in INLINE_TEXT_VIEW_EXTENSIONS
        or suffix in MARKDOWN_EXTENSIONS
        or suffix in {".tsv", ".csv"}
    ):
        return True
    try:
        with path.open("rb") as f:
            sample = f.read(CODE_SNIFF_BYTES)
    except OSError:
        return False
    if b"\x00" in sample:
        return False
    try:
        codecs.getincrementaldecoder("utf-8")().decode(sample, final=False)
    except UnicodeDecodeError:
        return False
    return True


def _code_language(path: Path) -> str:
    """Return a highlight.js language name for a file path."""
    name_lower = path.name.lower()
    if name_lower in CODE_LANGUAGE_MAP:
        return CODE_LANGUAGE_MAP[name_lower]
    if name_lower.startswith(".env."):
        return "ini"
    if name_lower.startswith("dockerfile."):
        return "dockerfile"
    if name_lower.startswith("makefile."):
        return "makefile"
    return CODE_LANGUAGE_MAP.get(path.suffix.lower(), "plaintext")


def _split_path_and_line_spec(raw_path: str) -> tuple[Path, int | None, int | None]:
    """Extract optional :line[:col] or :start-end suffix when literal path does not exist."""
    if raw_path == "~" or raw_path.startswith("~/"):
        raw_path = f"{Path.home()}{raw_path[1:]}"
    literal = Path(raw_path)
    if literal.exists():
        return literal, None, None
    match = _LINE_SPEC_RE.match(raw_path)
    if match:
        candidate = Path(match.group("path"))
        if candidate.exists():
            start = int(match.group("start"))
            end_raw = match.group("end")
            end = int(end_raw) if end_raw else None
            if end is not None and end < start:
                start, end = end, start
            return candidate, start, end
    return literal, None, None


def _line_fragment(start_line: int | None, end_line: int | None) -> str:
    """Build a #L... URL fragment for a line or line range."""
    if start_line is None:
        return ""
    if end_line is None or end_line == start_line:
        return f"#L{start_line}"
    return f"#L{start_line}-L{end_line}"


def _tsv_view_url(path: Path) -> str:
    """Build the /tsv viewer URL, appending comma delimiter for .csv files."""
    base = _route_url("/tsv", path)
    if path.suffix.lower() == ".csv":
        return f"{base}?delim=%2C"
    return base


def _file_open_url(path: Path, *, sniff_text: bool = False) -> str:
    """Return the default action URL for a file."""
    suffix = path.suffix.lower()
    if suffix in MARKDOWN_EXTENSIONS:
        return _route_url("/md", path)
    if suffix == ".xlsx":
        return _route_url("/xlsx", path)
    if suffix == ".tsv":
        return _route_url("/tsv", path)
    if suffix == ".csv":
        return _tsv_view_url(path)
    if suffix in INLINE_VIEW_EXTENSIONS:
        return _route_url("/view", path)
    is_text = _looks_like_text_file(path) if sniff_text else _is_known_text_file(path)
    if is_text:
        return _route_url("/code", path)
    return _route_url("/download", path)


def _file_preview_url(path: Path) -> str | None:
    """Return a preview URL for document formats with a dedicated viewer or inline preview."""
    suffix = path.suffix.lower()
    if (
        suffix in MARKDOWN_EXTENSIONS
        or suffix in {".tsv", ".csv", ".xlsx"}
        or suffix in INLINE_VIEW_EXTENSIONS
        or _is_known_text_file(path)
    ):
        return _file_open_url(path)
    return None


def _canonical_route_redirect(request: Request, prefix: str, path: Path) -> RedirectResponse | None:
    """Redirect legacy percent-encoded navigation URLs to their clean form."""
    raw_path = request.scope.get("raw_path", b"").decode("ascii", errors="ignore")
    canonical = _route_url(prefix, path)
    if raw_path == canonical:
        return None
    query = request.url.query
    if query:
        canonical = f"{canonical}?{query}"
    return RedirectResponse(canonical, status_code=status.HTTP_308_PERMANENT_REDIRECT)


def get_directory_contents(directory: Path | str) -> list[dict[str, Any]]:
    """Return directory entries with metadata and ready-to-use URLs."""
    contents = []
    base_path = Path(directory)
    for item in os.scandir(base_path):
        try:
            stat_result = item.stat()
        except OSError:
            continue
        if os.path.exists(item.path):
            is_dir = item.is_dir()
            item_path = base_path / item.name
            mtime = stat_result.st_mtime
            item_info = {
                "name": item.name,
                "size": stat_result.st_size if not is_dir else None,
                "time": mtime,
                "type": "dir" if is_dir else "file",
                "human_size": human_readable.file_size(stat_result.st_size, gnu=True) if not is_dir else "—",
                "human_time": human_readable.date_time(datetime.datetime.fromtimestamp(mtime)),  # noqa: DTZ006
                "date_str": datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),  # noqa: DTZ006
                "url": _route_url("/list", item_path),
            }
            if not is_dir:
                item_info["url"] = _file_open_url(item_path)
                preview_url = _file_preview_url(item_path)
                if preview_url:
                    item_info["preview_url"] = preview_url
                if item_path.suffix.lower() in (INLINE_TEXT_VIEW_EXTENSIONS | MARKDOWN_EXTENSIONS):
                    item_info["code_url"] = _route_url("/code", item_path)
                item_info["download_url"] = _route_url("/download", item_path)
            contents.append(item_info)
    return contents


def get_breadcrumbs(path: Path) -> list[dict[str, str]]:
    """Return breadcrumb entries whose URLs are safe to use directly."""
    breadcrumbs: list[dict[str, str]] = []
    for index, part in enumerate(path.parts):
        if part in {"", ".", "/"}:
            continue
        target = Path(*path.parts[: index + 1])
        breadcrumbs.append({"name": part, "url": _route_url("/list", target)})
    return breadcrumbs


def render_breadcrumbs_html(parent_path: Path, current_name: str | None) -> str:
    """Render the shared breadcrumb component used by list and Markdown pages."""
    parts = [
        '<ol class="breadcrumbs" aria-label="面包屑导航">',
        '<li><a class="home-link" href="/list/" title="根目录">⌂</a></li>',
    ]
    for crumb in get_breadcrumbs(parent_path):
        name = html_mod.escape(crumb["name"])
        url = html_mod.escape(crumb["url"], quote=True)
        parts.append(f'<li><a href="{url}" title="{name}">{name}</a></li>')
    if current_name:
        name = html_mod.escape(current_name)
        parts.append(f'<li><span class="current" title="{name}">{name}</span></li>')
    parts.append("</ol>")
    return "".join(parts)


@app.get("/list/{file_path:path}", name="list")
async def list_files(request: Request, file_path: Path) -> Response:
    """list files in `file_path`"""
    path = Path(file_path)
    redirect = _canonical_route_redirect(request, "/list", path)
    if redirect:
        return redirect
    if path.is_file():
        return RedirectResponse(url=_file_open_url(path))
    if not path.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {file_path}")
    template_path = "" if str(file_path) == "." else str(file_path)
    current_name = "根目录" if not template_path else path.name
    breadcrumbs_html = render_breadcrumbs_html(path.parent, current_name)

    return templates.TemplateResponse(
        request,
        "list.html",
        {
            "path": template_path,
            "copy_path": str(path.resolve()),
            "breadcrumbs_html": breadcrumbs_html,
        },
    )


@app.get("/api/list/{file_path:path}", name="api_list")
async def api_list(file_path: str):
    """Return a directory listing and breadcrumbs as JSON."""
    path = Path(file_path)
    if path.is_file():
        raise HTTPException(status_code=409, detail="Requested path is a file, not a directory.")
    if not path.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {file_path}")
    files = get_directory_contents(path)
    return JSONResponse(
        {
            "path": file_path,
            "absolute_path": str(path.resolve()),
            "parent_path": str(path.parent),
            "total": len(files),
            "breadcrumbs": get_breadcrumbs(path),
            "items": files,
        }
    )


@app.post("/upload/{file_path:path}")
async def upload_file(file_path: str, file: UploadFile = File(...)) -> RedirectResponse:  # noqa: B008
    """upload file to `file_path`"""
    if not file:
        return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded.")
    assert file.filename is not None
    path = Path(file_path) / file.filename
    i = 1
    while path.exists():
        path = Path(file_path) / f"{file.filename}.new{i}"
        i += 1

    # with path.open("wb") as buffer:
    #     shutil.copyfileobj(file.file, buffer)
    async with aiofiles.open(path, "wb") as buffer:
        content = await file.read()
        await buffer.write(content)

    url = _route_url("/list", Path(file_path))
    response = RedirectResponse(url=url, status_code=status.HTTP_303_SEE_OTHER)
    return response


@app.get("/excel/{file_path:path}")
async def download_excel(
    file_path: str,
    names: Optional[str] = None,
    header: Optional[bool] = True,
    json_cols: Optional[str] = None,
    delim: str = "\t",
):
    """download file as excel"""
    path = Path(file_path)

    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    if path.suffix in {".xls", ".xlsx"}:
        return FileResponse(path)
    names_list = None
    if names:
        names_list = tuple(str(x) for x in names.split(","))
    df = read_file(file_path, names_list, header=header, delim=delim)

    if df is None:
        raise HTTPException(status_code=404, detail="File not found")

    try:
        excel_file_name = path.stem + ".xlsx"
        buf = BytesIO()
        with ExcelWriter(buf, engine="openpyxl") as writer:
            _clean_for_excel(df).to_excel(writer, index=False)
        data = buf.getvalue()
        # 直接用 Response 返回字节，避免 FileResponse 的 Range/206 处理（h11 Content-Length 不一致问题）
        from urllib.parse import quote
        return Response(
            content=data,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={
                "Content-Disposition": f"attachment; filename*=UTF-8''{quote(excel_file_name)}",
                "Content-Length": str(len(data)),
                "Accept-Ranges": "none",
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/view/{file_path:path}", name="view")
async def view_file(request: Request, file_path: str) -> Response:
    """Serve a file inline with its detected MIME type for browser rendering."""
    path = Path(file_path)
    if path.is_dir():
        return RedirectResponse(
            url=_route_url("/list", path),
            status_code=status.HTTP_307_TEMPORARY_REDIRECT,
        )
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    redirect = _canonical_route_redirect(request, "/view", path)
    if redirect is not None:
        return redirect
    return FileResponse(path)


@app.get("/download/{file_path:path}", name="download")
async def download_file(file_path: str) -> Response:
    """Download a file as an attachment."""
    path = Path(file_path)
    if not path.exists() and file_path != file_path.strip():
        path = Path(file_path.strip())
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    if path.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is a directory: {file_path}.")
    return FileResponse(path, filename=path.name)


def _tsv_cache_key(
    path: Path,
    names_list: tuple[str, ...] | None,
    header: bool,
    delim: str,
    sheet: str | None,
) -> tuple[Any, ...]:
    stat = path.stat()
    return (
        str(path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
        names_list,
        header,
        delim,
        sheet,
    )


def read_file(
    file_path: str,
    names_list: tuple[str, ...] | None = None,
    *,
    header: bool = True,
    delim: str = "\t",
    sheet: str | None = None,
    reload: bool = False,
) -> DataFrame | None:
    """以文件路径及 mtime/size 为 key load&cache 文件"""
    if not delim:
        raise HTTPException(status_code=400, detail="delim must not be empty")
    path = Path(file_path)
    if not path.is_file():
        return None
    if path.stat().st_size == 0:
        return None
    k = _tsv_cache_key(path, names_list, header, delim, sheet)
    if reload and k in cache:
        del cache[k]
    if k in cache:
        return cache[k]
    if path.is_file():
        if path.suffix.lower() == ".xlsx":
            df = pd.read_excel(path, sheet_name=sheet if sheet else 0, dtype=str)
            df = df.fillna("")
            df.columns = [str(x).replace(".", "-") for x in df.columns]
        elif path.suffix.lower() in {".jsonl", ".ndjson"}:
            try:
                df = pd.read_json(path, dtype=str, lines=True).fillna("")
            except ValueError as e:
                raise HTTPException(status_code=400, detail=f"JSONL Parse Error: {e}") from e
            df.columns = [str(x).replace(".", "-") for x in df.columns]
        elif path.suffix.lower() == ".json":
            with path.open("rb") as fb:
                prefix = fb.read(4096).lstrip()
            try_lines_first = not prefix.startswith(b"[")
            try:
                df = pd.read_json(path, dtype=str, lines=try_lines_first).fillna("")
            except ValueError:
                try:
                    df = pd.read_json(path, dtype=str, lines=not try_lines_first).fillna("")
                except ValueError as e:
                    raise HTTPException(status_code=400, detail=f"JSON Parse Error: {e}") from e
            df.columns = [str(x).replace(".", "-") for x in df.columns]
        else:
            try:
                if names_list:
                    df = pd.read_csv(
                        path,
                        sep=delim,
                        names=list(names_list),
                        dtype=str,
                        keep_default_na=False,
                    )
                elif header:
                    df = pd.read_csv(
                        path,
                        sep=delim,
                        dtype=str,
                        keep_default_na=False,
                    )
                else:
                    df = pd.read_csv(
                        path,
                        sep=delim,
                        header=None,
                        dtype=str,
                        keep_default_na=False,
                    )
                    df.columns = [f"col{i}" for i in range(df.shape[1])]
                # 列名中的 '.' 会被前端 Tabulator 当作嵌套路径，统一替换
                df.columns = [str(x).replace(".", "-") for x in df.columns]
            except pd.errors.ParserError:
                # Fallback for ragged files (variable column counts)
                # "Good Taste": Don't crash, handle the data structure as it is (a ragged matrix)
                try:
                    with path.open("r", encoding="utf-8", errors="replace") as f:
                        lines = [line.rstrip("\n").split(delim) for line in f]
                    
                    if not lines:
                        return None
                        
                    df = pd.DataFrame(lines)
                    
                    if names_list:
                        # Best effort: Assign provided names to the first N columns
                        # If data has more columns than names, they keep default int indices or we can rename them
                        current_cols = list(df.columns)
                        limit = min(len(names_list), len(current_cols))
                        
                        new_cols = list(names_list)[:limit] + [f"col{i}" for i in range(limit, len(current_cols))]
                        df.columns = new_cols

                    elif header:
                        # First row is header
                        if len(df) > 0:
                            # Extract headers from the first row of the data (which is now in the DF)
                            # Note: lines[0] might be shorter than max width of DF
                            headers = lines[0]
                            # Pad headers if the DF is wider than the first row
                            if len(df.columns) > len(headers):
                                headers += [f"col{i}" for i in range(len(headers), len(df.columns))]
                            
                            df.columns = headers
                            # Drop the first row as it's now the header
                            df = df.iloc[1:].reset_index(drop=True)
                    else:
                        # No header, just rename all columns
                        df.columns = [f"col{i}" for i in range(df.shape[1])]

                    df.columns = [str(x).replace(".", "-") for x in df.columns]
                    
                    # Attach a warning to the DataFrame to notify the UI
                    df.attrs["warning_msg"] = "⚠️ 注意：检测到文件列数不规则（Ragged Data）。已启用兼容模式加载，部分列可能自动填充为空值。"

                except Exception as e:
                     # If fallback also fails, then we truly fail
                    raise HTTPException(status_code=400, detail=f"CSV/TSV Parse Error: {e}") from e

        cache[k] = df
        return df
    return None


def get_col_indices(df: DataFrame, cols: Optional[str]) -> list[int]:
    """Resolve column names or indices to a list of 0-based integer indices."""
    if not cols:
        return []
    indices = []
    for x in cols.split(","):
        x = x.strip()
        if not x:
            continue
        try:
            # Try as integer index
            idx = int(x)
            if 0 <= idx < len(df.columns):
                indices.append(idx)
        except ValueError:
            # Try as column name
            if x in df.columns:
                indices.append(df.columns.get_loc(x))
    return indices


def _build_tsv_context(  # noqa: PLR0913
    request: Request,
    file_path: str,
    start: int | None,
    length: int | None,
    reload: bool | None,
    names: str | None,
    header: bool | None,
    json_link_cols: str | None,
    json_cols: str | None,
    image_cols: str | None,
    hide_cols: str | None,
    delim: str,
    sheet: str | None = None,
) -> dict[str, Any]:
    """Build the shared template context for tabular previews."""
    path = Path(file_path)
    if not path.is_file():
        return {"error": f"File not found: {file_path}"}

    names_list = tuple(names.split(",")) if names else None

    df = read_file(
        file_path,
        names_list,
        header=header if header is not None else True,
        delim=delim,
        sheet=sheet,
        reload=bool(reload),
    )
    if df is None:
        return {"error": "File not found or empty."}

    # Resolve columns to indices
    json_link_col_list = get_col_indices(df, json_link_cols)
    json_col_list = get_col_indices(df, json_cols)
    image_col_list = get_col_indices(df, image_cols)
    hide_col_list = get_col_indices(df, hide_cols)

    columns = df.columns.tolist()
    name = path.name
    parent_path = path.parent

    # Check if a warning was attached during parsing (e.g. fallback triggered)
    warning_msg = getattr(df, "attrs", {}).get("warning_msg", None)

    # Build extra params to pass through to API calls in the template
    extra_params = ""
    if names:
        extra_params += f"&names={names}"
    if not header:
        extra_params += "&header=false"
    from urllib.parse import quote
    extra_params += f"&delim={quote(delim, safe='')}"
    if sheet:
        extra_params += f"&sheet={quote(sheet, safe='')}"

    is_xlsx = path.suffix.lower() == ".xlsx"
    xlsx_url = ""
    if is_xlsx:
        xlsx_url = _route_url("/xlsx", path)
        if sheet:
            xlsx_url = f"{xlsx_url}?sheet={quote(sheet, safe='')}"

    return {
        "request": request,
        "path": file_path,
        "encoded_path": _quote_route_path(path),
        "copy_path": str(path.resolve()),
        "parent_path": str(parent_path),
        "parent_url": _route_url("/list", parent_path),
        "excel_url": _route_url("/excel", path),
        "name": name,
        "columns": columns,
        "length": length,
        "start": start,
        "recordsTotal": len(df),
        "json_link_cols": json_link_col_list,
        "json_cols": json_col_list,
        "image_cols": image_col_list,
        "hide_cols": hide_col_list,
        "warning_msg": warning_msg,
        "extra_params": extra_params,
        "param_names": names or "",
        "param_header": header if header is not None else True,
        "param_delim": delim,
        "param_sheet": sheet or "",
        "is_xlsx": is_xlsx,
        "xlsx_url": xlsx_url,
        "param_json_cols": json_cols or "",
        "param_json_link_cols": json_link_cols or "",
        "param_image_cols": image_cols or "",
        "param_hide_cols": hide_cols or "",
    }


@app.get("/xlsx/{file_path:path}", name="xlsx")
async def read_xlsx(
    request: Request,
    file_path: str,
    sheet: Optional[str] = None,
    row_start: int = 0,
    row_limit: int = 500,
    reload: bool = False,
):
    """Show the dedicated spreadsheet viewer for .xlsx workbooks."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    if path.suffix.lower() != ".xlsx":
        raise HTTPException(status_code=400, detail="Only .xlsx files are supported by /xlsx")

    redirect = _canonical_route_redirect(request, "/xlsx", path)
    if redirect is not None:
        return redirect

    try:
        parsed = load_xlsx_workbook(path, reload=reload)
        meta = get_workbook_meta(parsed)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read workbook: {exc}") from exc

    active_sheet = sheet or (meta["sheets"][0]["name"] if meta["sheets"] else "")
    context = {
        "request": request,
        "path": _quote_route_path(path),
        "copy_path": str(path.resolve()),
        "parent_url": _route_url("/list", path.parent),
        "download_url": _route_url("/download", path),
        "tsv_base_url": _route_url("/tsv", path),
        "name": path.name,
        "sheets_meta": meta["sheets"],
        "initial_sheet": active_sheet,
        "row_start": max(0, row_start),
        "row_limit": row_limit,
    }
    return templates.TemplateResponse(request, "xlsx.html", context)


@app.get("/api/xlsx/meta/{file_path:path}")
async def api_xlsx_meta(
    file_path: str,
    reload: bool = False,
) -> JSONResponse:
    """Return workbook metadata and sheet list for an .xlsx file."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    try:
        parsed = load_xlsx_workbook(path, reload=reload)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read workbook: {exc}") from exc
    return JSONResponse(get_workbook_meta(parsed))


@app.get("/api/xlsx/sheet/{file_path:path}")
async def api_xlsx_sheet(
    file_path: str,
    sheet: Optional[str] = None,
    row_start: int = 0,
    row_limit: int = 500,
    reload: bool = False,
) -> JSONResponse:
    """Return paginated grid cells, styles, charts, and floating image metadata for one sheet."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    try:
        parsed = load_xlsx_workbook(path, reload=reload)
        sheet_data = resolve_sheet(parsed, sheet)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read workbook: {exc}") from exc

    return JSONResponse(
        slice_sheet_data(sheet_data, row_start=row_start, row_limit=row_limit)
    )


@app.get("/api/xlsx/image/{file_path:path}")
async def api_xlsx_image(
    file_path: str,
    id: str = Query(..., alias="id"),
) -> Response:
    """Return an extracted floating or DISPIMG cell image from an .xlsx workbook."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    parsed = load_xlsx_workbook(path)
    image_entry = parsed["images"].get(id)
    if image_entry is None:
        raise HTTPException(status_code=404, detail=f"Image not found: {id}")
    mime, raw = image_entry
    return Response(
        content=raw,
        media_type=mime,
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/tsv/{file_path:path}", name="tsv")
async def read_tsv(  # noqa: PLR0917
    request: Request,
    file_path: str,
    start: Optional[int] = 0,
    length: Optional[int] = 1000,
    reload: Optional[bool] = False,
    key: Optional[str] = None,
    value: Optional[str] = None,
    names: Optional[str] = None,
    header: Optional[bool] = True,
    json_link_cols: Optional[str] = None,
    json_cols: Optional[str] = None,
    image_cols: Optional[str] = None,
    hide_cols: Optional[str] = None,
    delim: str = "\t",
    sheet: Optional[str] = None,
    mode: Optional[str] = None,
):
    """Show the primary Tabulator-based tabular page."""
    path = Path(file_path)
    if path.suffix.lower() == ".xlsx" and mode != "tsv":
        from urllib.parse import urlencode

        target = _route_url("/xlsx", path)
        params: dict[str, str] = {}
        if sheet:
            params["sheet"] = sheet
        if reload:
            params["reload"] = "true"
        if params:
            target = f"{target}?{urlencode(params)}"
        return RedirectResponse(target, status_code=status.HTTP_307_TEMPORARY_REDIRECT)

    context = _build_tsv_context(
        request,
        file_path,
        start,
        length,
        reload,
        names,
        header,
        json_link_cols,
        json_cols,
        image_cols,
        hide_cols,
        delim,
        sheet=sheet,
    )
    if "error" in context:
        return context
    return templates.TemplateResponse(request, "tsv.html", context)


def _read_code_window(
    path: Path,
    *,
    start: int | None = None,
    limit: int | None = None,
    line: int | None = None,
    full: bool = False,
) -> dict[str, Any]:
    """Stream a text file or line window without loading large logs completely."""
    file_size = path.stat().st_size
    with path.open("rb") as fb:
        sample = fb.read(CODE_SNIFF_BYTES)
    if b"\x00" in sample:
        return {"is_binary": True}

    explicit_window = start is not None or line is not None or limit is not None
    full_max_bytes = 5 * 1024 * 1024
    full_max_lines = 50_000

    if full and not explicit_window and file_size <= full_max_bytes:
        window_start = 1
        window_limit = full_max_lines
        is_windowed = False
    elif not explicit_window:
        if file_size <= CODE_FULL_MAX_BYTES:
            window_start = 1
            window_limit = CODE_FULL_MAX_LINES
            is_windowed = False
        else:
            window_start = 1
            window_limit = CODE_WINDOW_LINES
            is_windowed = True
    else:
        window_limit = min(limit or CODE_WINDOW_LINES, CODE_MAX_WINDOW_LINES)
        if start is not None:
            window_start = max(1, start)
        elif line is not None:
            window_start = max(1, line - window_limit // 4)
        else:
            window_start = 1
        is_windowed = True

    lines: list[tuple[int, str]] = []
    has_more = False
    last_line_no = 0
    char_count = 0
    window_end_limit = window_start + window_limit

    with path.open("r", encoding="utf-8", errors="replace") as ft:
        for line_no, raw_line in enumerate(ft, start=1):
            last_line_no = line_no
            if line_no < window_start:
                continue
            if line_no >= window_end_limit:
                has_more = True
                break
            text = raw_line.rstrip("\r\n")
            lines.append((line_no, text))
            char_count += len(text) + 1

    if has_more:
        is_windowed = True
        total_lines: int | None = None
    else:
        total_lines = last_line_no

    start_line = lines[0][0] if lines else window_start
    end_line = lines[-1][0] if lines else window_start - 1
    return {
        "is_binary": False,
        "lines": lines,
        "start_line": start_line,
        "end_line": end_line,
        "limit": window_limit,
        "has_prev": window_start > 1,
        "has_more": has_more,
        "total_lines": total_lines,
        "is_windowed": is_windowed,
        "file_size": file_size,
        "human_size": human_readable.file_size(file_size, gnu=True),
        "char_count": char_count,
    }


@app.get("/open/{file_path:path}", name="open_path")
async def open_path(
    file_path: str,
    view: Annotated[Optional[str], Query()] = None,
) -> RedirectResponse:
    """Resolve a path (with optional :line[:col] or :start-end) and redirect to its viewer."""
    path, start_line, end_line = _split_path_and_line_spec(file_path)
    if path.is_dir():
        return RedirectResponse(
            url=_route_url("/list", path),
            status_code=status.HTTP_307_TEMPORARY_REDIRECT,
        )
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"Path not found: {file_path}")

    view_mode = view.strip().lower() if view else None
    if view_mode is not None:
        if view_mode in {"code", "source"}:
            target_url = _route_url("/code", path)
        elif view_mode in {"view", "inline"}:
            target_url = _route_url("/view", path)
        elif view_mode in {"raw", "txt"}:
            target_url = _route_url("/txt", path)
        elif view_mode == "download":
            target_url = _route_url("/download", path)
        elif view_mode in {"md", "markdown"}:
            target_url = _route_url("/md", path)
        elif view_mode in {"tsv", "table"}:
            target_url = _tsv_view_url(path)
        elif view_mode == "xlsx":
            target_url = _route_url("/xlsx", path)
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported view mode: {view}")
    elif start_line is not None and _looks_like_text_file(path):
        target_url = _route_url("/code", path)
    else:
        target_url = _file_open_url(path, sniff_text=True)

    if target_url.startswith("/code/"):
        fragment = _line_fragment(start_line, end_line)
        if start_line is not None:
            file_size = path.stat().st_size
            if file_size > CODE_FULL_MAX_BYTES or start_line > CODE_FULL_MAX_LINES:
                target_url = f"{target_url}?line={start_line}"
        target_url = f"{target_url}{fragment}"
    return RedirectResponse(url=target_url, status_code=status.HTTP_307_TEMPORARY_REDIRECT)


@app.get("/code/{file_path:path}", name="code")
async def read_code(
    request: Request,
    file_path: str,
    start: Annotated[Optional[int], Query(ge=1)] = None,
    limit: Annotated[Optional[int], Query(ge=1, le=CODE_MAX_WINDOW_LINES)] = None,
    line: Annotated[Optional[int], Query(ge=1)] = None,
    full: Annotated[bool, Query()] = False,
) -> Response:
    """Render a syntax-highlighted, line-numbered code/text viewer."""
    path = Path(file_path)
    if path.is_dir():
        return RedirectResponse(
            url=_route_url("/list", path),
            status_code=status.HTTP_307_TEMPORARY_REDIRECT,
        )
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")

    redirect = _canonical_route_redirect(request, "/code", path)
    if redirect is not None:
        return redirect

    result = _read_code_window(path, start=start, limit=limit, line=line, full=full)
    if result["is_binary"]:
        fallback_prefix = "/view" if path.suffix.lower() in INLINE_BINARY_VIEW_EXTENSIONS else "/download"
        return RedirectResponse(
            url=_route_url(fallback_prefix, path),
            status_code=status.HTTP_307_TEMPORARY_REDIRECT,
        )

    code_url = _route_url("/code", path)
    suffix = path.suffix.lower()
    language = _code_language(path)
    enable_highlight = language != "plaintext" and result["char_count"] <= 300_000
    can_load_full = result["is_windowed"] and result["file_size"] <= 5 * 1024 * 1024

    prev_start: int | None = None
    if result["has_prev"]:
        if result["lines"]:
            prev_start = max(1, result["start_line"] - result["limit"])
        elif result["total_lines"] is not None:
            prev_start = max(1, result["total_lines"] - result["limit"] + 1)
        else:
            prev_start = max(1, result["start_line"] - result["limit"])
    next_start = result["end_line"] + 1 if result["has_more"] else None

    context = {
        "request": request,
        "name": path.name,
        "copy_path": str(path.resolve()),
        "breadcrumbs_html": render_breadcrumbs_html(path.parent, path.name),
        "code_url": code_url,
        "txt_url": _route_url("/txt", path),
        "download_url": _route_url("/download", path),
        "view_url": _route_url("/view", path) if suffix in INLINE_TEXT_VIEW_EXTENSIONS else None,
        "md_url": _route_url("/md", path) if suffix in MARKDOWN_EXTENSIONS else None,
        "tsv_url": _tsv_view_url(path) if suffix in {".json", ".jsonl", ".ndjson", ".tsv", ".csv"} else None,
        "language": language,
        "enable_highlight": enable_highlight,
        "lines": result["lines"],
        "start_line": result["start_line"],
        "end_line": result["end_line"],
        "limit": result["limit"],
        "has_prev": result["has_prev"],
        "has_more": result["has_more"],
        "prev_start": prev_start,
        "next_start": next_start,
        "total_lines": result["total_lines"],
        "is_windowed": result["is_windowed"],
        "can_load_full": can_load_full,
        "human_size": result["human_size"],
        "code_window_lines": CODE_WINDOW_LINES,
    }
    return templates.TemplateResponse(request, "code.html", context)


@app.get("/txt/{file_path:path}")
async def get_txt_content(file_path: str) -> PlainTextResponse:
    """
    返回指定路径的txt文件内容作为纯文本。

    - **file_path**: 文件的相对路径，可以包含子目录。
    """
    path = Path(file_path)

    # 检查文件是否存在且为txt文件
    if not path.is_file():
        raise HTTPException(status_code=404, detail="TXT文件未找到")

    try:
        async with aiofiles.open(path, encoding="utf-8") as f:
            content = await f.read()
        return PlainTextResponse(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"读取文件失败: {e}") from e


_IMG_SRC_RE = re.compile(r'(<img\b[^>]*?\s+src=)(["\'])(.*?)\2', re.IGNORECASE)
_A_HREF_RE = re.compile(r'(<a\b[^>]*?\s+href=)(["\'])(.*?)\2', re.IGNORECASE)
_LINE_FRAGMENT_RE = re.compile(r"^L[1-9]\d*(?:-L?[1-9]\d*)?$", re.IGNORECASE)


def _local_file_uri_path(parts: Any) -> Path | None:
    """Return a normalized local filesystem Path for file:/// or file://localhost/ URIs."""
    from urllib.parse import unquote

    if parts.scheme.lower() != "file":
        return None
    if parts.netloc.lower() not in {"", "localhost"}:
        return None
    raw_path = unquote(parts.path)
    if not raw_path.startswith("/"):
        return None
    return Path(os.path.normpath(raw_path))


def _rewrite_relative_img_src(html_body: str, base_dir: Path) -> str:
    """Point relative and local file:// <img src> values at /view/<absolute path>."""
    from urllib.parse import unquote, urlsplit

    def _sub(m: re.Match) -> str:
        src = html_mod.unescape(m.group(3))
        parts = urlsplit(src)
        if parts.scheme.lower() == "file":
            target = _local_file_uri_path(parts)
            if target is None:
                return m.group(0)
        elif parts.scheme or parts.netloc or src.startswith(("/", "#")) or not parts.path:
            return m.group(0)
        else:
            target = Path(os.path.normpath(base_dir / unquote(parts.path)))
        rewritten = html_mod.escape(_route_url("/view", target), quote=True)
        return f"{m.group(1)}{m.group(2)}{rewritten}{m.group(2)}"

    return _IMG_SRC_RE.sub(_sub, html_body)


def _rewrite_file_hrefs(html_body: str) -> str:
    """Rewrite local <a href="file://..."> links to /open/<absolute path>."""
    from urllib.parse import urlsplit

    def _sub(m: re.Match) -> str:
        href = html_mod.unescape(m.group(3))
        parts = urlsplit(href)
        target = _local_file_uri_path(parts)
        if target is None:
            return m.group(0)

        rewritten = _route_url("/open", target)
        if parts.fragment:
            if _LINE_FRAGMENT_RE.match(parts.fragment):
                rewritten = f"{rewritten}?view=code#{parts.fragment}"
            else:
                rewritten = f"{rewritten}#{parts.fragment}"
        return f"{m.group(1)}{m.group(2)}{html_mod.escape(rewritten, quote=True)}{m.group(2)}"

    return _A_HREF_RE.sub(_sub, html_body)


_MD_TABLE_RE = re.compile(r"<table(?:\s[^>]*)?>.*?</table>", re.IGNORECASE | re.DOTALL)


def _wrap_markdown_tables(html_body: str) -> str:
    """Give each rendered table a copy toolbar and accessible scroll viewport."""
    table_index = 0

    def _sub(match: re.Match) -> str:
        nonlocal table_index
        table_index += 1
        return (
            '<div class="markdown-table-wrapper">'
            '<div class="markdown-table-toolbar">'
            '<button class="copy-table-button" type="button" aria-live="polite" '
            f'aria-label="复制表格 {table_index}" '
            'title="复制整个表格（含表头），可粘贴到 Excel 或文档">复制表格</button>'
            '</div>'
            f'<div class="markdown-table-scroll" tabindex="0" role="region" '
            f'aria-label="表格 {table_index}，可横向、纵向滚动并调整列宽" '
            f'data-markdown-table="{table_index}">{match.group(0)}</div></div>'
        )

    return _MD_TABLE_RE.sub(_sub, html_body)


def _mermaid_fence(source, language, css_class, options, md, **kwargs):
    """Keep copyable source around the element mermaid.js turns into an SVG."""
    escaped_source = html_mod.escape(source, quote=True)
    return (
        f'<div class="mermaid-figure" data-mermaid-source="{escaped_source}">'
        '<div class="mermaid-toolbar">'
        '<button class="mermaid-copy-button" type="button" data-mermaid-copy="source" '
        'data-label="复制源码" aria-live="polite" '
        'title="复制 Mermaid 源码">复制源码</button>'
        '<button class="mermaid-copy-button" type="button" data-mermaid-copy="image" '
        'data-label="复制图片" aria-live="polite" disabled '
        'title="图表渲染后可复制图片">复制图片</button>'
        '</div>'
        f'<div class="mermaid">{html_mod.escape(source)}</div>'
        '</div>'
    )


_MD_SINGLE_BQ_RE = re.compile(r"^[ ]{0,3}>[ ]?")
_MD_FENCE_OPEN_RE = re.compile(r"^( *)(`{3,}|~{3,})(.*)$")
_MD_MATH_DELIM_RE = re.compile(r"^( *)\$\$[ ]*$")
_MD_HR_BODY_RE = re.compile(r"^ {0,3}(?:(?:\*[ ]*){3,}|(?:-[ ]*){3,}|(?:_[ ]*){3,})$")
_MD_LIST_ITEM_RE = re.compile(r"^( *)((?:[*+-])|(?:\d{1,9}\.))( +)(.*)$")
_MD_HEADING_RE = re.compile(r"^ {0,3}#{1,6}(?:[ ]|$)")
_MD_RAW_HTML_OPEN_RE = re.compile(r"^ {0,3}<(pre|script|style)(?=[\s>/]|$)", re.IGNORECASE)
_MD_HTML_COMMENT_OPEN_RE = re.compile(r"^ {0,3}<!--")
_MD_HTML_COMMENT_CLOSE_RE = re.compile(r"-->")


@dataclass
class _MdListFrame:
    orig_indent: int
    min_child_col: int
    content_col: int
    kind: str  # "ul" or "ol"
    target_indent: int


@dataclass
class _MdFenceState:
    bq_depth: int
    orig_indent: int
    shift: int
    close_re: re.Pattern[str]


@dataclass
class _MdChildBlockState:
    min_indent: int
    shift: int
    is_para: bool


def _normalize_md_list_indents(lines: list[str], tab_length: int = 4) -> list[str]:
    """Normalize CommonMark/GFM list indentation (e.g. 2/3 spaces) to tab_length multiples.

    Python-Markdown requires `tab_length` (4) spaces per nesting level. Rewriting
    list items and their indented child blocks before fence/block parsing keeps
    2-space and 3-space nested lists compatible while leaving 4-space documents,
    fenced code blocks, and raw HTML blocks intact.
    """
    out: list[str] = []
    stack: list[_MdListFrame] = []
    fence: _MdFenceState | None = None
    child_block: _MdChildBlockState | None = None
    raw_html_end_re: re.Pattern[str] | None = None
    bq_depth = 0
    seen_blank = False
    prev_is_para = False
    block_start_indent: int | None = None

    def reset_list() -> None:
        nonlocal stack, seen_blank, child_block
        stack = []
        seen_blank = False
        child_block = None

    def split_bq(
        line: str, current_depth: int, has_list: bool, list_min_col: int
    ) -> tuple[str, int, str]:
        pos = 0
        depth = 0
        while depth < current_depth:
            match = _MD_SINGLE_BQ_RE.match(line, pos)
            if not match:
                break
            pos = match.end()
            depth += 1
        while True:
            rem = line[pos:]
            if has_list and depth == current_depth:
                rem_indent = len(rem) - len(rem.lstrip(" "))
                if rem.strip() != "" and rem_indent >= list_min_col:
                    break
            match = _MD_SINGLE_BQ_RE.match(line, pos)
            if not match:
                break
            pos = match.end()
            depth += 1
        return line[:pos], depth, line[pos:]

    def find_owner(indent: int) -> int:
        for i in range(len(stack) - 1, -1, -1):
            if indent >= stack[i].min_child_col:
                return i
        return -1

    def emit_blank(bq_prefix: str) -> None:
        nonlocal block_start_indent
        out.append(bq_prefix.rstrip() if bq_prefix else "")
        block_start_indent = None

    def emit_line(bq_prefix: str, new_body: str) -> None:
        nonlocal block_start_indent
        if block_start_indent is None and new_body.strip() != "":
            block_start_indent = len(new_body) - len(new_body.lstrip(" "))
        out.append(bq_prefix + new_body)

    def can_interrupt_para(kind: str, marker: str, rest: str) -> bool:
        # CommonMark §5.2: only non-empty unordered items or `1.` may interrupt a paragraph.
        return bool(rest.strip()) and (kind == "ul" or marker == "1.")

    def open_protected_block(
        bq_prefix: str,
        line_bq_depth: int,
        body: str,
        indent: int,
        close_re: re.Pattern[str],
    ) -> bool:
        nonlocal fence, child_block, seen_blank, prev_is_para
        if not stack:
            if indent <= 3:
                fence = _MdFenceState(line_bq_depth, indent, 0, close_re)
                prev_is_para = False
                emit_line(bq_prefix, body)
                return True
            return False
        owner = find_owner(indent)
        if owner == -1 and indent <= 3:
            if block_start_indent is not None and indent < block_start_indent:
                emit_blank(bq_prefix)
            reset_list()
            fence = _MdFenceState(line_bq_depth, indent, 0, close_re)
            prev_is_para = False
            emit_line(bq_prefix, body)
            return True
        if owner >= 0 and indent <= stack[owner].content_col + 3:
            del stack[owner + 1:]
            child_block = None
            target_col = (owner + 1) * tab_length
            shift = max(0, target_col - indent)
            fence = _MdFenceState(line_bq_depth, indent, shift, close_re)
            seen_blank = False
            prev_is_para = False
            emit_line(bq_prefix, (" " * shift) + body)
            return True
        return False

    for line in lines:
        if raw_html_end_re is not None:
            out.append(line)
            if raw_html_end_re.search(line):
                raw_html_end_re = None
                block_start_indent = None
            continue

        if fence is not None:
            bq_prefix, line_bq_depth, body = split_bq(line, fence.bq_depth, False, 0)
            if line_bq_depth < fence.bq_depth:
                fence = None
                reset_list()
                bq_depth = line_bq_depth
                block_start_indent = None
            else:
                if line_bq_depth > fence.bq_depth:
                    bq_prefix, line_bq_depth, body = split_bq(line, fence.bq_depth, True, 0)
                if body.strip() == "":
                    out.append(bq_prefix.rstrip() if bq_prefix else "")
                    continue
                body_indent = len(body) - len(body.lstrip(" "))
                is_close = (
                    fence.close_re.match(body) is not None
                    and body_indent <= fence.orig_indent + 3
                )
                if fence.shift > 0:
                    out.append(bq_prefix + (" " * fence.shift) + body)
                else:
                    out.append(line)
                if is_close:
                    fence = None
                continue

        bq_prefix, line_bq_depth, body = split_bq(
            line,
            bq_depth,
            bool(stack),
            stack[0].min_child_col if stack else 0,
        )

        if line_bq_depth != bq_depth:
            reset_list()
            prev_is_para = False
            block_start_indent = None
            bq_depth = line_bq_depth

        if body.strip() == "":
            if stack:
                seen_blank = True
            child_block = None
            prev_is_para = False
            block_start_indent = None
            out.append(line)
            continue

        body_indent = len(body) - len(body.lstrip(" "))

        if not stack and line_bq_depth == 0:
            if _MD_HTML_COMMENT_OPEN_RE.match(body):
                out.append(line)
                prev_is_para = False
                block_start_indent = None
                if "-->" not in body:
                    raw_html_end_re = _MD_HTML_COMMENT_CLOSE_RE
                continue
            html_match = _MD_RAW_HTML_OPEN_RE.match(body)
            if html_match:
                tag = html_match.group(1)
                end_re = re.compile(rf"</{tag}\s*>", re.IGNORECASE)
                out.append(line)
                prev_is_para = False
                block_start_indent = None
                if not end_re.search(body):
                    raw_html_end_re = end_re
                continue

        math_match = _MD_MATH_DELIM_RE.match(body)
        if math_match and open_protected_block(
            bq_prefix, line_bq_depth, body, len(math_match.group(1)), _MD_MATH_DELIM_RE
        ):
            continue

        fence_match = _MD_FENCE_OPEN_RE.match(body)
        if fence_match and not (
            fence_match.group(2).startswith("`") and "`" in fence_match.group(3)
        ):
            fence_indent = len(fence_match.group(1))
            fence_char = fence_match.group(2)[0]
            fence_len = len(fence_match.group(2))
            close_re = re.compile(
                r"^( *)" + re.escape(fence_char) + "{" + str(fence_len) + r",}[ ]*$"
            )
            if open_protected_block(bq_prefix, line_bq_depth, body, fence_indent, close_re):
                continue

        if _MD_HR_BODY_RE.match(body):
            if block_start_indent is not None and body_indent < block_start_indent:
                emit_blank(bq_prefix)
            reset_list()
            prev_is_para = False
            emit_line(bq_prefix, body)
            continue

        list_match = _MD_LIST_ITEM_RE.match(body)
        if list_match:
            orig_indent = len(list_match.group(1))
            marker = list_match.group(2)
            sep = list_match.group(3)
            rest = list_match.group(4)
            kind = "ol" if marker.endswith(".") else "ul"
            sep_width = 1 if (rest == "" or len(sep) >= 5) else len(sep)
            content_col = orig_indent + len(marker) + sep_width
            min_child_col = min(content_col, orig_indent + tab_length)

            if not stack:
                if orig_indent <= 3:
                    if not prev_is_para:
                        stack.append(_MdListFrame(orig_indent, min_child_col, content_col, kind, 0))
                        seen_blank = False
                        prev_is_para = False
                        emit_line(bq_prefix, body)
                        continue
                    if can_interrupt_para(kind, marker, rest):
                        emit_blank(bq_prefix)
                        stack.append(_MdListFrame(orig_indent, min_child_col, content_col, kind, 0))
                        seen_blank = False
                        prev_is_para = False
                        emit_line(bq_prefix, body)
                        continue
                prev_is_para = orig_indent <= 3
                emit_line(bq_prefix, body)
                continue

            owner = find_owner(orig_indent)
            if owner >= 0 and orig_indent >= stack[owner].content_col + tab_length:
                # Indented code inside stack[owner], not a nested list item.
                pass
            else:
                in_child_para = (
                    child_block is not None
                    and child_block.is_para
                    and not seen_blank
                    and orig_indent >= child_block.min_indent
                )
                if in_child_para and not can_interrupt_para(kind, marker, rest):
                    # Stay in the child paragraph (e.g. "2026. ..." cannot interrupt).
                    pass
                else:
                    child_block = None
                    popped: list[_MdListFrame] = []
                    while stack and orig_indent < stack[-1].min_child_col:
                        popped.append(stack.pop())

                    if not stack:
                        if orig_indent <= 3:
                            same_level_switched = bool(popped) and popped[-1].kind != kind
                            dedented_from_block = (
                                block_start_indent is not None and 0 < block_start_indent
                            )
                            if (
                                same_level_switched or dedented_from_block or in_child_para
                            ) and not seen_blank:
                                emit_blank(bq_prefix)
                            stack.append(
                                _MdListFrame(orig_indent, min_child_col, content_col, kind, 0)
                            )
                            seen_blank = False
                            prev_is_para = False
                            emit_line(bq_prefix, body)
                            continue
                        reset_list()
                        emit_line(bq_prefix, body)
                        continue

                    depth = len(stack)
                    target_indent = depth * tab_length
                    same_level_switched = bool(popped) and popped[-1].kind != kind
                    dedented_from_block = (
                        block_start_indent is not None and target_indent < block_start_indent
                    )
                    if (
                        same_level_switched or dedented_from_block or in_child_para
                    ) and not seen_blank:
                        emit_blank(bq_prefix)
                    stack.append(
                        _MdListFrame(
                            orig_indent, min_child_col, content_col, kind, target_indent
                        )
                    )
                    seen_blank = False
                    prev_is_para = False
                    emit_line(bq_prefix, (" " * target_indent) + marker + sep + rest)
                    continue

        if stack:
            if child_block is not None and not seen_blank:
                if body_indent >= child_block.min_indent:
                    new_indent = body_indent + child_block.shift
                    emit_line(bq_prefix, (" " * new_indent) + body.lstrip(" "))
                    continue
                if _MD_HEADING_RE.match(body):
                    if block_start_indent is not None and body_indent < block_start_indent:
                        emit_blank(bq_prefix)
                    reset_list()
                    prev_is_para = False
                    emit_line(bq_prefix, body)
                    continue
                emit_line(bq_prefix, body)
                continue

            if not seen_blank:
                if _MD_HEADING_RE.match(body) and body_indent <= 3:
                    if block_start_indent is not None and body_indent < block_start_indent:
                        emit_blank(bq_prefix)
                    reset_list()
                    prev_is_para = False
                    emit_line(bq_prefix, body)
                    continue
                top = stack[-1]
                if top.target_indent > 0 and body_indent >= top.min_child_col:
                    emit_line(bq_prefix, (" " * top.target_indent) + body.lstrip(" "))
                else:
                    emit_line(bq_prefix, body)
                continue

            owner = find_owner(body_indent)
            if owner == -1:
                reset_list()
                prev_is_para = not _MD_HEADING_RE.match(body)
                emit_line(bq_prefix, body)
                continue

            del stack[owner + 1:]
            frame = stack[owner]
            target_child = (owner + 1) * tab_length
            is_indented_code = body_indent >= frame.content_col + tab_length
            if is_indented_code:
                parent_shift = target_child - (frame.orig_indent + tab_length)
                if body_indent < target_child + tab_length:
                    new_indent = (
                        target_child
                        + tab_length
                        + max(0, body_indent - (frame.content_col + tab_length))
                    )
                else:
                    new_indent = body_indent + max(0, parent_shift)
            else:
                new_indent = max(target_child, body_indent)

            shift = new_indent - body_indent
            stripped = body.lstrip(" ")
            is_child_para = (
                not is_indented_code
                and not _MD_HEADING_RE.match(stripped)
                and not stripped.startswith(">")
            )
            child_block = _MdChildBlockState(frame.min_child_col, shift, is_child_para)
            seen_blank = False
            emit_line(bq_prefix, (" " * new_indent) + stripped)
            continue

        prev_is_para = not _MD_HEADING_RE.match(body)
        emit_line(bq_prefix, body)

    return out


class _CompatListIndentPreprocessor(MdPreprocessor):
    def run(self, lines: list[str]) -> list[str]:
        return _normalize_md_list_indents(lines, tab_length=self.md.tab_length)


class _CompatListIndentExtension(MdExtension):
    def extendMarkdown(self, md: md_lib.Markdown) -> None:
        # Run after normalize_whitespace (30) and before superfences (25) / html_block (20).
        md.preprocessors.register(_CompatListIndentPreprocessor(md), "compat_list_indent", 28)


def _new_md_converter() -> md_lib.Markdown:
    """Markdown converter: math, mermaid and code are separated at parse time."""
    return md_lib.Markdown(
        extensions=[
            "tables",
            "pymdownx.highlight",
            "toc",
            "nl2br",
            "pymdownx.superfences",
            "pymdownx.arithmatex",
            "sane_lists",
            _CompatListIndentExtension(),
        ],
        extension_configs={
            "toc": {"title": "目录"},
            # Same markup/CSS hook as the previous codehilite extension.
            "pymdownx.highlight": {"css_class": "codehilite"},
            "pymdownx.superfences": {
                "custom_fences": [
                    {"name": "mermaid", "class": "mermaid", "format": _mermaid_fence},
                ],
            },
            "pymdownx.arithmatex": {"generic": True},
        },
    )


@app.get("/md/{file_path:path}", name="render_md")
async def render_md(request: Request, file_path: str) -> Response:
    """Render a Markdown file as HTML."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    async with aiofiles.open(path, encoding="utf-8") as f:
        content = await f.read()

    converter = _new_md_converter()
    html_body = converter.convert(content)

    # Relative image paths would resolve to /md/<dir>/img/x.jpg and hit this
    # route; serve them through /view instead. Exported HTML keeps them as-is.
    is_live_view = "path" in request.scope and request.query_params.get("download") != "1"
    if is_live_view:
        html_body = _rewrite_relative_img_src(html_body, path.resolve().parent)
        html_body = _rewrite_file_hrefs(html_body)
    html_body = _wrap_markdown_tables(html_body)

    toc = getattr(converter, "toc", "")  # "" when no headings found

    markdown_breadcrumbs_html = render_breadcrumbs_html(path.parent, path.name)
    markdown_download_url = f"{_route_url('/md', path)}?download=1"
    markdown_raw_download_url = _route_url("/download", path)
    markdown_code_action = (
        f'<a href="{html_mod.escape(_route_url("/code", path), quote=True)}">源码</a>'
        if is_live_view
        else ""
    )
    markdown_copy_path = html_mod.escape(str(path.resolve()), quote=True)
    toc_sidebar = (
        '<aside class="toc-sidebar" id="toc-sidebar">'
        '<div class="toc-header">'
        '<div class="toc-title">目录</div>'
        '<button class="toc-sidebar-toggle" type="button" aria-label="折叠目录" title="折叠目录">收起</button>'
        "</div>"
        f"{toc}"
        "</aside>"
        '<div class="toc-resizer" id="toc-resizer" role="separator" aria-label="调整目录宽度" '
        'aria-orientation="vertical" aria-valuemin="180" aria-valuemax="420" aria-valuenow="220" '
        'tabindex="0" title="拖拽调整目录宽度"></div>'
    ) if toc.strip() and "<li>" in toc else ""
    has_toc = bool(toc_sidebar)

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{path.name}</title>
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/github-markdown-css/5.5.1/github-markdown.min.css">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github.min.css">
  <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
  <style>
    body {{ background: #f6f8fa; margin: 0; padding: 0; }}
    .topbar {{
      position: sticky; top: 0; z-index: 100;
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 9px 20px; font-size: 13px;
      background: rgba(255,255,255,.97); border-bottom: 1px solid #dde0e4;
      box-shadow: 0 2px 8px rgba(0,0,0,.06); backdrop-filter: blur(8px);
    }}
    .topbar-actions {{ display:flex; flex:0 0 auto; align-items:center; gap:8px; }}
    .topbar-actions a, .topbar-actions button {{
      padding: 4px 8px; color: #1a56a0; background: #fff; border: 1px solid #c9d1d9;
      border-radius: 4px; text-decoration: none; white-space: nowrap;
      font: inherit; cursor: pointer;
    }}
    .topbar-actions a:hover, .topbar-actions button:hover {{ border-color:#1a56a0; text-decoration:none; }}
    .breadcrumbs {{
      display:flex; flex:1 1 auto; align-items:center; min-width:0;
      margin:0; padding:0; overflow-x:auto; overflow-y:hidden;
      list-style:none; white-space:nowrap; scrollbar-width:thin;
    }}
    .breadcrumbs li {{ display:flex; flex:0 0 auto; align-items:center; min-width:0; }}
    .breadcrumbs li + li::before {{ content:"/"; margin:0 7px; color:#a0a7b1; }}
    .breadcrumbs a, .breadcrumbs .current {{
      overflow:hidden; max-width:220px; text-overflow:ellipsis; white-space:nowrap;
    }}
    .breadcrumbs a {{ color:#1a56a0; text-decoration:none; }}
    .breadcrumbs a:hover {{ text-decoration:underline; }}
    .breadcrumbs .current {{ color:#344054; font-weight:600; }}
    .home-link {{
      display:inline-flex; align-items:center; justify-content:center;
      width:28px; height:28px; border-radius:5px; background:#f1f5f9; text-decoration:none;
    }}
    .toc-toggle {{
      border: 1px solid #c9d1d9; border-radius: 4px; background: #fff;
      color: #1a56a0; cursor: pointer; font-size: 12px; padding: 3px 8px;
      margin-left: 0;
    }}
    .toc-toggle:hover {{ background: #f3f6f8; }}
    .page-layout {{
      display: flex;
      max-width: {'1200px' if has_toc else '960px'};
      margin: 24px auto;
      gap: 24px;
      padding: 0 20px;
      align-items: flex-start;
    }}
    .markdown-body {{
      background: #fff;
      flex: 1;
      min-width: 0;
      padding: 32px 40px;
      border: 1px solid #dde0e4;
      border-radius: 6px;
      box-shadow: 0 1px 3px rgba(0,0,0,.06);
    }}
    /* Markdown tables get a dedicated two-axis scroll viewport and sticky header. */
    .markdown-table-wrapper {{ margin: 16px 0; }}
    .markdown-table-toolbar {{
      display: flex;
      justify-content: flex-end;
      margin-bottom: 6px;
    }}
    .copy-table-button {{
      padding: 4px 10px;
      border: 1px solid #d0d7de;
      border-radius: 4px;
      background: #f6f8fa;
      color: #57606a;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }}
    .copy-table-button:hover {{ background: #eef1f4; border-color: #8c959f; }}
    .copy-table-button:focus-visible {{ outline: 2px solid #0969da; outline-offset: 2px; }}
    .copy-table-button[aria-busy="true"] {{ cursor: wait; }}
    .copy-table-button.copied {{ background: #dafbe1; border-color: #aceebb; color: #1a7f37; }}
    .copy-table-button.copy-failed {{ color: #cf222e; }}
    .mermaid-figure {{ margin: 16px 0; }}
    .mermaid-toolbar {{
      display: flex;
      justify-content: flex-end;
      gap: 6px;
      margin-bottom: 6px;
    }}
    .mermaid-copy-button {{
      padding: 4px 10px;
      border: 1px solid #d0d7de;
      border-radius: 4px;
      background: #f6f8fa;
      color: #57606a;
      font: inherit;
      font-size: 12px;
      cursor: pointer;
    }}
    .mermaid-copy-button:hover:not(:disabled) {{ background: #eef1f4; border-color: #8c959f; }}
    .mermaid-copy-button:focus-visible {{ outline: 2px solid #0969da; outline-offset: 2px; }}
    .mermaid-copy-button:disabled {{ cursor: not-allowed; opacity: .55; }}
    .mermaid-copy-button[aria-busy="true"] {{ cursor: wait; }}
    .mermaid-copy-button.copied {{ background: #dafbe1; border-color: #aceebb; color: #1a7f37; }}
    .mermaid-copy-button.copy-failed {{ color: #cf222e; }}
    .markdown-table-scroll {{
      position: relative;
      display: block;
      width: 100%;
      max-width: 100%;
      max-height: 80vh;
      margin: 0;
      overflow: auto;
      /* Vertical wheel scrolling chains to the page at the table's top/bottom;
         horizontal overscroll stays contained to avoid back-swipe navigation. */
      overscroll-behavior-x: contain;
      overscroll-behavior-y: auto;
      background: #fff;
      border: 1px solid #d0d7de;
      border-radius: 6px;
    }}
    .markdown-table-scroll:focus {{
      outline: 2px solid #0969da;
      outline-offset: 2px;
    }}
    .markdown-table-scroll > table {{
      display: table;
      width: max-content;
      min-width: 100%;
      max-width: none;
      max-height: none;
      margin: 0;
      overflow: visible;
      border-collapse: collapse;
      border-spacing: 0;
    }}
    .markdown-table-scroll > table.grip-flex:not([style]) {{
      width: max-content !important;
      min-width: 100% !important;
    }}
    .markdown-table-scroll th,
    .markdown-table-scroll td {{
      min-width: 6.5rem;
      overflow-wrap: break-word;
      white-space: normal;
    }}
    .markdown-table-scroll thead th {{
      position: sticky;
      top: 0;
      z-index: 3;
      background: #f6f8fa;
      box-shadow: inset 0 -1px 0 #d0d7de;
    }}
    .markdown-table-scroll .grip-container {{
      z-index: 4;
    }}
    .markdown-table-scroll .grip-handle:hover .markdown-column-grip,
    .markdown-table-scroll .grip-drag .markdown-column-grip {{
      background: #0969da;
    }}
    .markdown-column-grip {{
      width: 2px;
      height: 100%;
      margin: 0 auto;
      background: transparent;
    }}
    /* TOC sidebar */
    .toc-sidebar {{
      width: var(--toc-width, 220px);
      flex-shrink: 0;
      background: #fff;
      border: 1px solid #dde0e4;
      border-radius: 6px;
      padding: 14px 16px;
      position: sticky;
      top: 48px;
      max-height: calc(100vh - 72px);
      overflow-y: auto;
      font-size: 13px;
    }}
    .toc-header {{
      display: flex; align-items: center; justify-content: space-between;
      gap: 8px; margin-bottom: 8px;
    }}
    .toc-title {{ font-weight: 600; color: #333; }}
    .toc-sidebar-toggle {{
      border: 0; border-radius: 4px; background: transparent; color: #57606a;
      cursor: pointer; font-size: 11px; padding: 3px 5px;
    }}
    .toc-sidebar-toggle:hover {{ background: #f3f6f8; color: #1a56a0; }}
    .toc-resizer {{
      align-self: stretch; flex: 0 0 8px; cursor: col-resize; position: relative;
      margin: 0 -12px 0 -12px; z-index: 2; touch-action: none;
    }}
    .toc-resizer::after {{
      content: ""; position: absolute; top: 0; bottom: 0; left: 3px; width: 2px;
      background: transparent; transition: background .15s;
    }}
    .toc-resizer:hover::after, .toc-resizer:focus::after, body.toc-resizing .toc-resizer::after {{
      background: #8c959f;
    }}
    body.toc-resizing {{ cursor: col-resize; user-select: none; }}
    .toc-collapsed .toc-sidebar, .toc-collapsed .toc-resizer {{ display: none; }}
    .toc-sidebar .toc ul {{ list-style: none; padding-left: 12px; margin: 0; }}
    .toc-sidebar .toc > ul {{ padding-left: 0; }}
    .toc-sidebar .toc li {{ margin: 4px 0; }}
    .toc-sidebar .toc a {{ color: #1a56a0; text-decoration: none; }}
    .toc-sidebar .toc a:hover {{ text-decoration: underline; }}
    /* Code block copy button */
    .code-wrapper {{ position: relative; }}
    .copy-btn {{
      position: absolute; top: 6px; right: 8px;
      background: #f0f0f0; border: 1px solid #ccc; border-radius: 4px;
      padding: 2px 8px; font-size: 11px; cursor: pointer; opacity: 0;
      transition: opacity 0.15s;
    }}
    .code-wrapper:hover .copy-btn {{ opacity: 1; }}
    .copy-btn.copied {{ background: #d4edda; border-color: #97c8a0; color: #2d6a4f; }}
    .markdown-body .mermaid svg {{ cursor: zoom-in; }}
    .mm-modal {{
      position: fixed; inset: 0; z-index: 1000; display: none;
      background: rgba(0,0,0,0.55);
    }}
    .mm-modal.open {{ display: block; }}
    .mm-stage {{
      position: absolute; inset: 40px; background: #fff; border-radius: 8px;
      overflow: hidden; cursor: grab; touch-action: none;
    }}
    .mm-stage.dragging {{ cursor: grabbing; }}
    .mm-canvas {{ position: absolute; left: 0; top: 0; transform-origin: 0 0; }}
    .mm-canvas svg {{ max-width: none !important; display: block; }}
    .mm-tools {{
      position: absolute; top: 48px; right: 52px; z-index: 1; display: flex; gap: 6px;
    }}
    .mm-tools button {{
      min-width: 34px; height: 30px; border: 1px solid #ccc; border-radius: 4px;
      background: #fff; cursor: pointer; font-size: 14px;
    }}
    .mm-tools .mm-scale {{ align-self: center; min-width: 48px; text-align: center; font-size: 12px; color: #555; }}
  </style>
</head>
<body>
  <div class="topbar">
    {markdown_breadcrumbs_html}
    <div class="topbar-actions">
      {'<button class="toc-toggle" type="button" aria-expanded="true">隐藏目录</button>' if has_toc else ''}
      <button class="copy-path-button" type="button" data-copy-path="{markdown_copy_path}" title="{markdown_copy_path}">复制路径</button>
      {markdown_code_action}
      <a href="{markdown_download_url}">下载 HTML</a>
      <a href="{markdown_raw_download_url}">下载</a>
    </div>
  </div>
  <script>
    (function() {{
      var breadcrumbs = document.querySelector('.breadcrumbs');
      window.requestAnimationFrame(function() {{
        breadcrumbs.scrollLeft = breadcrumbs.scrollWidth;
      }});
      var copyButton = document.querySelector('.copy-path-button');
      copyButton.addEventListener('click', function() {{
        var value = copyButton.getAttribute('data-copy-path');
        var done = function() {{
          copyButton.textContent = '已复制';
          window.setTimeout(function() {{ copyButton.textContent = '复制路径'; }}, 1400);
        }};
        var fallback = function() {{
          var textarea = document.createElement('textarea');
          textarea.value = value;
          textarea.style.cssText = 'position:fixed;left:-9999px;top:0';
          document.body.appendChild(textarea);
          textarea.select();
          document.execCommand('copy');
          textarea.remove();
          done();
        }};
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          navigator.clipboard.writeText(value).then(done, fallback);
        }} else {{
          fallback();
        }}
      }});
    }})();
  </script>
  <div class="page-layout" id="page-layout">
    {toc_sidebar}
    <article class="markdown-body">
{html_body}
    </article>
  </div>
  <script id="markdown-table-copy-script">
    (function() {{
      function tableClipboardData(table) {{
        var cleanTable = document.createElement('table');
        var rows = Array.from(table.rows).map(function(row) {{
          var cleanRow = document.createElement('tr');
          cleanTable.appendChild(cleanRow);
          return Array.from(row.cells).map(function(cell) {{
            var text = cell.innerText.replace(/\\r\\n?/g, '\\n').trim();
            var cleanCell = document.createElement(cell.tagName.toLowerCase());
            cleanCell.textContent = text;
            cleanCell.colSpan = cell.colSpan;
            cleanCell.rowSpan = cell.rowSpan;
            cleanCell.style.whiteSpace = 'pre-wrap';
            cleanRow.appendChild(cleanCell);
            // Quote embedded separators/newlines so spreadsheet paste keeps cells intact.
            return /[\\t\\n"]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
          }}).join('\\t');
        }});
        return {{ text: rows.join('\\n'), html: cleanTable.outerHTML }};
      }}

      function fallbackCopy(data) {{
        var activeElement = document.activeElement;
        var selection = window.getSelection();
        var ranges = [];
        for (var i = 0; selection && i < selection.rangeCount; i++) {{
          ranges.push(selection.getRangeAt(i).cloneRange());
        }}
        var textarea = document.createElement('textarea');
        textarea.value = data.text;
        textarea.style.cssText = 'position:fixed;left:-9999px;top:0';
        function onCopy(event) {{
          if (!event.clipboardData) return;
          event.clipboardData.setData('text/plain', data.text);
          event.clipboardData.setData('text/html', data.html);
          event.preventDefault();
        }}
        document.body.appendChild(textarea);
        document.addEventListener('copy', onCopy);
        try {{
          textarea.focus();
          textarea.select();
          if (!document.execCommand('copy')) throw new Error('Copy was denied');
        }} finally {{
          document.removeEventListener('copy', onCopy);
          textarea.remove();
          if (activeElement) activeElement.focus({{ preventScroll: true }});
          if (selection) {{
            selection.removeAllRanges();
            ranges.forEach(function(range) {{ selection.addRange(range); }});
          }}
        }}
      }}

      async function copyTable(table) {{
        var data = tableClipboardData(table);
        if (navigator.clipboard && navigator.clipboard.write && window.ClipboardItem) {{
          try {{
            await navigator.clipboard.write([new ClipboardItem({{
              'text/plain': new Blob([data.text], {{ type: 'text/plain' }}),
              'text/html': new Blob([data.html], {{ type: 'text/html' }})
            }})]);
            return;
          }} catch (_error) {{ /* Try plain text or the HTTP/file-compatible fallback. */ }}
        }}
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          try {{
            await navigator.clipboard.writeText(data.text);
            return;
          }} catch (_error) {{ /* Clipboard permissions may be unavailable. */ }}
        }}
        fallbackCopy(data);
      }}

      document.querySelectorAll('.markdown-table-wrapper').forEach(function(wrapper) {{
        var table = wrapper.querySelector('.markdown-table-scroll > table');
        var button = wrapper.querySelector('.copy-table-button');
        var resetTimer;
        var copying = false;
        button.addEventListener('click', async function() {{
          if (copying) return;
          copying = true;
          window.clearTimeout(resetTimer);
          button.setAttribute('aria-busy', 'true');
          button.textContent = '复制中…';
          button.classList.remove('copied', 'copy-failed');
          try {{
            await copyTable(table);
            button.textContent = '已复制';
            button.classList.add('copied');
          }} catch (_error) {{
            button.textContent = '复制失败，请重试';
            button.classList.add('copy-failed');
          }} finally {{
            copying = false;
            button.removeAttribute('aria-busy');
            resetTimer = window.setTimeout(function() {{
              button.textContent = '复制表格';
              button.classList.remove('copied', 'copy-failed');
            }}, 2000);
          }}
        }});
      }});
    }})();
  </script>
  <script src="https://cdn.jsdelivr.net/npm/column-resizer@1.4.0/dist/column-resizer.min.js"></script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/mermaid/11.4.0/mermaid.min.js"></script>
  <script>
    mermaid.initialize({{ startOnLoad: true, theme: 'default' }});
  </script>
  <script>
    (function() {{
      var ColumnResizerClass = window.ColumnResizer && window.ColumnResizer.default;
      if (!ColumnResizerClass) return;
      var measureContext = document.createElement('canvas').getContext('2d');
      function measureText(value, bold) {{
        measureContext.font = (bold ? '600 ' : '') + '14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
        return measureContext.measureText(value || '').width;
      }}
      function initialWidths(table) {{
        var headers = table.tHead ? Array.from(table.tHead.rows[0].cells) : [];
        var rows = table.tBodies.length ? Array.from(table.tBodies[0].rows).slice(0, 100) : [];
        return headers.map(function(header, index) {{
          var values = [header.innerText.replace(/\\s+/g, ' ').trim()];
          rows.forEach(function(row) {{
            var cell = row.cells[index];
            if (cell) values.push(cell.innerText.replace(/\\s+/g, ' ').trim());
          }});
          var naturalWidth = Math.max.apply(null, values.map(function(value) {{
            return measureText(value, value === values[0]);
          }}));
          var compact = values.slice(1).filter(Boolean).every(function(value) {{
            return /^[\\d\\s.,:+\\-%/]+$/.test(value) || /^\\d{{4}}-\\d{{2}}-\\d{{2}}/.test(value);
          }});
          var cap = compact ? 170 : 420;
          return Math.round(Math.max(96, Math.min(cap, naturalWidth + 30)));
        }});
      }}
      document.querySelectorAll('.markdown-table-scroll > table').forEach(function(table, index) {{
        table.id = 'markdown-table-' + (index + 1);
        table.classList.add('markdown-table');
        var options = {{
          resizeMode: 'overflow',
          liveDrag: true,
          minWidth: 80,
          headerOnly: true,
          removePadding: false,
          gripInnerHtml: '<div class="markdown-column-grip"></div>',
          serialize: true
        }};
        try {{
          if (!sessionStorage.getItem(table.id)) options.widths = initialWidths(table);
        }} catch (_error) {{
          options.widths = initialWidths(table);
        }}
        new ColumnResizerClass(table, options);
      }});
    }})();
  </script>
  <div class="mm-modal" id="mm-modal" aria-hidden="true">
    <div class="mm-tools">
      <button type="button" data-mm="out" title="缩小">−</button>
      <span class="mm-scale" id="mm-scale">100%</span>
      <button type="button" data-mm="in" title="放大">+</button>
      <button type="button" data-mm="fit" title="适应窗口">适应</button>
      <button type="button" data-mm="close" title="关闭 (Esc)">✕</button>
    </div>
    <div class="mm-stage" id="mm-stage"><div class="mm-canvas" id="mm-canvas"></div></div>
  </div>
  <script>
    // Click a rendered mermaid diagram to open it in a zoom/pan viewer.
    (function() {{
      var modal = document.getElementById('mm-modal');
      var stage = document.getElementById('mm-stage');
      var canvas = document.getElementById('mm-canvas');
      var scaleLabel = document.getElementById('mm-scale');
      var s = 1, x = 0, y = 0, baseW = 0, baseH = 0;

      function apply() {{
        canvas.style.transform = 'translate(' + x + 'px,' + y + 'px) scale(' + s + ')';
        scaleLabel.textContent = Math.round(s * 100) + '%';
      }}
      function zoomAt(factor, cx, cy) {{
        var ns = Math.min(20, Math.max(0.1, s * factor));
        x = cx - (cx - x) * ns / s;
        y = cy - (cy - y) * ns / s;
        s = ns;
        apply();
      }}
      function fit() {{
        var w = stage.clientWidth, h = stage.clientHeight;
        s = Math.min(w / baseW, h / baseH) * 0.95;
        x = (w - baseW * s) / 2;
        y = (h - baseH * s) / 2;
        apply();
      }}
      function open(svg) {{
        // Use the diagram's natural size (viewBox) so 100% means 1:1.
        var vb = svg.viewBox && svg.viewBox.baseVal;
        var box = (vb && vb.width) ? vb : svg.getBoundingClientRect();
        var clone = svg.cloneNode(true);
        clone.removeAttribute('style');
        baseW = box.width || 800;
        baseH = box.height || 600;
        clone.setAttribute('width', baseW);
        clone.setAttribute('height', baseH);
        canvas.innerHTML = '';
        canvas.appendChild(clone);
        modal.classList.add('open');
        modal.setAttribute('aria-hidden', 'false');
        document.body.style.overflow = 'hidden';
        fit();
      }}
      function close() {{
        modal.classList.remove('open');
        modal.setAttribute('aria-hidden', 'true');
        document.body.style.overflow = '';
        canvas.innerHTML = '';
      }}

      document.addEventListener('click', function(e) {{
        var svg = e.target.closest && e.target.closest('.markdown-body .mermaid svg');
        if (svg) open(svg);
      }});
      modal.addEventListener('click', function(e) {{
        var btn = e.target.closest('button[data-mm]');
        if (btn) {{
          var act = btn.getAttribute('data-mm');
          var cx = stage.clientWidth / 2, cy = stage.clientHeight / 2;
          if (act === 'in') zoomAt(1.25, cx, cy);
          else if (act === 'out') zoomAt(0.8, cx, cy);
          else if (act === 'fit') fit();
          else close();
        }} else if (e.target === modal) {{
          close();
        }}
      }});
      document.addEventListener('keydown', function(e) {{
        if (!modal.classList.contains('open')) return;
        if (e.key === 'Escape') close();
        else if (e.key === '+' || e.key === '=') zoomAt(1.25, stage.clientWidth / 2, stage.clientHeight / 2);
        else if (e.key === '-') zoomAt(0.8, stage.clientWidth / 2, stage.clientHeight / 2);
        else if (e.key === '0') fit();
      }});
      stage.addEventListener('wheel', function(e) {{
        e.preventDefault();
        var r = stage.getBoundingClientRect();
        zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX - r.left, e.clientY - r.top);
      }}, {{ passive: false }});

      var dragId = null, lastX = 0, lastY = 0;
      stage.addEventListener('pointerdown', function(e) {{
        dragId = e.pointerId; lastX = e.clientX; lastY = e.clientY;
        stage.setPointerCapture(dragId);
        stage.classList.add('dragging');
      }});
      stage.addEventListener('pointermove', function(e) {{
        if (e.pointerId !== dragId) return;
        x += e.clientX - lastX; y += e.clientY - lastY;
        lastX = e.clientX; lastY = e.clientY;
        apply();
      }});
      function endDrag(e) {{
        if (e.pointerId !== dragId) return;
        dragId = null;
        stage.classList.remove('dragging');
      }}
      stage.addEventListener('pointerup', endDrag);
      stage.addEventListener('pointercancel', endDrag);
      stage.addEventListener('dblclick', fit);
    }})();
  </script>
  <script id="mermaid-copy-script">
    (function() {{
      var CONTENT_TYPE = 'image/png';
      var OUTPUT_SCALE = 2;
      var MAX_CANVAS_EDGE = 4096;

      function fallbackCopyText(text, button) {{
        var activeElement = document.activeElement;
        var selection = window.getSelection();
        var ranges = [];
        for (var i = 0; selection && i < selection.rangeCount; i++) {{
          ranges.push(selection.getRangeAt(i).cloneRange());
        }}
        var textarea = document.createElement('textarea');
        textarea.value = text;
        textarea.style.cssText = 'position:fixed;left:-9999px;top:0';
        document.body.appendChild(textarea);
        try {{
          textarea.focus();
          textarea.select();
          if (!document.execCommand('copy')) throw new Error('Copy was denied');
        }} finally {{
          textarea.remove();
          if (activeElement) activeElement.focus({{ preventScroll: true }});
          if (selection) {{
            selection.removeAllRanges();
            ranges.forEach(function(range) {{ selection.addRange(range); }});
          }}
        }}
      }}

      async function copyText(text, button) {{
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          try {{
            await navigator.clipboard.writeText(text);
            return;
          }} catch (_error) {{ /* HTTP pages and denied permissions use execCommand. */ }}
        }}
        fallbackCopyText(text, button);
      }}

      function svgSize(svg) {{
        var viewBox = svg.viewBox && svg.viewBox.baseVal;
        var rect = svg.getBoundingClientRect();
        return {{
          x: viewBox && viewBox.width ? viewBox.x : 0,
          y: viewBox && viewBox.height ? viewBox.y : 0,
          width: viewBox && viewBox.width ? viewBox.width : (rect.width || 800),
          height: viewBox && viewBox.height ? viewBox.height : (rect.height || 600)
        }};
      }}

      function svgToPng(svg) {{
        return new Promise(function(resolve, reject) {{
          var size = svgSize(svg);
          if (!size.width || !size.height) {{
            reject(new Error('The diagram has no drawable size'));
            return;
          }}
          var scale = Math.min(
            OUTPUT_SCALE,
            MAX_CANVAS_EDGE / Math.max(size.width, size.height)
          );
          var canvas = document.createElement('canvas');
          canvas.width = Math.max(1, Math.ceil(size.width * scale));
          canvas.height = Math.max(1, Math.ceil(size.height * scale));

          var clone = svg.cloneNode(true);
          clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
          clone.setAttribute('width', String(size.width));
          clone.setAttribute('height', String(size.height));
          if (size.x || size.y) {{
            clone.setAttribute(
              'viewBox',
              [size.x, size.y, size.width, size.height].join(' ')
            );
          }}
          var source = new XMLSerializer().serializeToString(clone);
          var image = new Image();
          image.onload = function() {{
            try {{
              var context = canvas.getContext('2d');
              context.fillStyle = '#fff';
              context.fillRect(0, 0, canvas.width, canvas.height);
              context.drawImage(image, 0, 0, canvas.width, canvas.height);
              canvas.toBlob(function(blob) {{
                if (blob) resolve(blob);
                else reject(new Error('Could not encode the diagram as PNG'));
              }}, CONTENT_TYPE);
            }} catch (error) {{
              reject(error);
            }}
          }};
          image.onerror = function() {{
            reject(new Error('Could not render the diagram as an image'));
          }};
          // Chromium only allows canvas export of SVG foreignObject labels
          // when the SVG image is loaded from a self-contained data URL.
          image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(source);
        }});
      }}

      function blobToDataUrl(blob) {{
        return new Promise(function(resolve, reject) {{
          var reader = new FileReader();
          reader.onload = function() {{ resolve(reader.result); }};
          reader.onerror = function() {{ reject(reader.error || new Error('Could not read image')); }};
          reader.readAsDataURL(blob);
        }});
      }}

      async function fallbackCopyImage(blob) {{
        var dataUrl = await blobToDataUrl(blob);
        var activeElement = document.activeElement;
        var selection = window.getSelection();
        var ranges = [];
        for (var i = 0; selection && i < selection.rangeCount; i++) {{
          ranges.push(selection.getRangeAt(i).cloneRange());
        }}
        var holder = document.createElement('div');
        holder.contentEditable = 'true';
        holder.style.cssText = 'position:fixed;left:-99999px;top:0';
        var image = document.createElement('img');
        image.src = dataUrl;
        image.alt = 'Mermaid 图表';
        holder.appendChild(image);
        document.body.appendChild(holder);
        try {{
          var range = document.createRange();
          range.selectNodeContents(holder);
          var selection = window.getSelection();
          selection.removeAllRanges();
          selection.addRange(range);
          if (!document.execCommand('copy')) throw new Error('Image copy was denied');
        }} finally {{
          holder.remove();
          if (activeElement) activeElement.focus({{ preventScroll: true }});
          if (selection) {{
            selection.removeAllRanges();
            ranges.forEach(function(range) {{ selection.addRange(range); }});
          }}
        }}
      }}

      async function copyImage(button, figure) {{
        var svg = figure.querySelector('.mermaid svg');
        if (!svg) throw new Error('The diagram has not finished rendering');
        var blob = svgToPng(svg);
        if (navigator.clipboard && navigator.clipboard.write && window.ClipboardItem) {{
          try {{
            // Start the write while the click still grants clipboard access.
            var item = new ClipboardItem({{ [CONTENT_TYPE]: Promise.resolve(blob) }});
            await navigator.clipboard.write([item]);
            return;
          }} catch (_error) {{ /* Fall back to rich HTML for plain HTTP pages. */ }}
        }}
        await fallbackCopyImage(await blob);
      }}

      function syncImageButton(figure) {{
        var button = figure.querySelector('[data-mermaid-copy="image"]');
        var ready = Boolean(figure.querySelector('.mermaid svg'));
        button.disabled = !ready;
        button.title = ready
          ? '复制图表为 PNG 图片'
          : '图表渲染后可复制图片';
        return ready;
      }}

      document.querySelectorAll('.mermaid-figure').forEach(function(figure) {{
        var observer = new MutationObserver(function() {{
          if (syncImageButton(figure)) observer.disconnect();
        }});
        var diagram = figure.querySelector('.mermaid');
        if (diagram && !syncImageButton(figure)) {{
          observer.observe(diagram, {{ childList: true, subtree: true }});
        }}
      }});

      document.addEventListener('click', async function(event) {{
        var button = event.target.closest && event.target.closest('.mermaid-copy-button');
        if (!button || button.disabled || button.getAttribute('aria-busy') === 'true') return;
        var figure = button.closest('.mermaid-figure');
        var label = button.getAttribute('data-label') || '复制';
        var resetTimer;
        window.clearTimeout(button._resetTimer);
        button.setAttribute('aria-busy', 'true');
        button.textContent = '复制中…';
        button.classList.remove('copied', 'copy-failed');
        try {{
          if (button.getAttribute('data-mermaid-copy') === 'source') {{
            await copyText(figure.getAttribute('data-mermaid-source') || '', button);
          }} else {{
            await copyImage(button, figure);
          }}
          button.textContent = '已复制';
          button.classList.add('copied');
        }} catch (_error) {{
          button.textContent = '复制失败，请重试';
          button.classList.add('copy-failed');
        }} finally {{
          button.removeAttribute('aria-busy');
          resetTimer = window.setTimeout(function() {{
            button.textContent = label;
            button.classList.remove('copied', 'copy-failed');
          }}, 2000);
          button._resetTimer = resetTimer;
        }}
      }});
    }})();
  </script>
  <script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
  <script>
    // Math was identified by the Markdown parser (pymdownx.arithmatex); only
    // render those elements so mermaid and code blocks are never touched.
    document.querySelectorAll('.arithmatex').forEach(function(el) {{
      var tex = el.textContent.trim();
      var display = el.tagName === 'DIV';
      tex = tex.replace(/^\\\\[\\[(]/, '').replace(/\\\\[\\])]$/, '');
      try {{
        katex.render(tex, el, {{ displayMode: display, throwOnError: false }});
      }} catch (_) {{}}
    }});
  </script>
  <script>
    // Keep the directory panel comfortable across sessions and viewport sizes.
    (function() {{
      var layout = document.getElementById('page-layout');
      var sidebar = document.getElementById('toc-sidebar');
      var resizer = document.getElementById('toc-resizer');
      var toggle = document.querySelector('.toc-toggle');
      var sidebarToggle = document.querySelector('.toc-sidebar-toggle');
      if (!layout || !sidebar || !resizer || !toggle || !sidebarToggle) return;

      var minWidth = 180;
      var maxWidth = 420;
      var storageKey = 'fserver-md-toc';
      var saved = null;
      try {{ saved = JSON.parse(localStorage.getItem(storageKey) || 'null'); }} catch (_) {{}}

      function clamp(width) {{
        return Math.max(minWidth, Math.min(maxWidth, width));
      }}
      function setWidth(width) {{
        width = clamp(width);
        layout.style.setProperty('--toc-width', width + 'px');
        resizer.setAttribute('aria-valuenow', String(width));
        if (saved) saved.width = width;
        try {{ localStorage.setItem(storageKey, JSON.stringify({{ width: width, collapsed: layout.classList.contains('toc-collapsed') }})); }} catch (_) {{}}
      }}
      function setCollapsed(collapsed) {{
        layout.classList.toggle('toc-collapsed', collapsed);
        toggle.textContent = collapsed ? '显示目录' : '隐藏目录';
        toggle.setAttribute('aria-expanded', String(!collapsed));
        toggle.setAttribute('aria-label', collapsed ? '显示目录' : '隐藏目录');
        sidebarToggle.textContent = collapsed ? '展开' : '收起';
        sidebarToggle.setAttribute('aria-label', collapsed ? '展开目录' : '折叠目录');
        try {{ localStorage.setItem(storageKey, JSON.stringify({{ width: parseInt(getComputedStyle(layout).getPropertyValue('--toc-width')) || 220, collapsed: collapsed }})); }} catch (_) {{}}
      }}

      setWidth(saved && Number.isFinite(saved.width) ? saved.width : 220);
      setCollapsed(Boolean(saved && saved.collapsed));
      toggle.addEventListener('click', function() {{ setCollapsed(!layout.classList.contains('toc-collapsed')); }});
      sidebarToggle.addEventListener('click', function() {{ setCollapsed(!layout.classList.contains('toc-collapsed')); }});

      var startX = 0;
      var startWidth = 0;
      function stopResize() {{
        if (!document.body.classList.contains('toc-resizing')) return;
        document.body.classList.remove('toc-resizing');
        document.removeEventListener('pointermove', resize);
        document.removeEventListener('pointerup', stopResize);
        document.removeEventListener('pointercancel', stopResize);
      }}
      function resize(event) {{
        setWidth(startWidth + event.clientX - startX);
      }}
      resizer.addEventListener('pointerdown', function(event) {{
        if (layout.classList.contains('toc-collapsed')) return;
        startX = event.clientX;
        startWidth = sidebar.getBoundingClientRect().width;
        document.body.classList.add('toc-resizing');
        document.addEventListener('pointermove', resize);
        document.addEventListener('pointerup', stopResize);
        document.addEventListener('pointercancel', stopResize);
        event.preventDefault();
      }});
      resizer.addEventListener('keydown', function(event) {{
        var width = sidebar.getBoundingClientRect().width;
        if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {{
          setWidth(width + (event.key === 'ArrowRight' ? 10 : -10));
          event.preventDefault();
        }} else if (event.key === 'Enter' || event.key === ' ') {{
          setCollapsed(!layout.classList.contains('toc-collapsed'));
          event.preventDefault();
        }}
      }});
      window.addEventListener('resize', function() {{
        if (window.innerWidth <= 760) setCollapsed(false);
      }});
    }})();
  </script>
  <style>
    @media (max-width: 760px) {{
      .topbar {{ align-items: flex-start; flex-wrap: wrap; padding: 8px; }}
      .breadcrumbs {{ width: 100%; }}
      .breadcrumbs a, .breadcrumbs .current {{ max-width: 130px; }}
      .topbar-actions {{ width: 100%; justify-content: flex-end; }}
      .page-layout {{ display: block; margin: 12px auto; padding: 0 10px; }}
      .toc-sidebar {{ width: auto; position: static; max-height: none; margin-bottom: 12px; }}
      .toc-resizer {{ display: none; }}
      .markdown-body {{ padding: 22px 18px; }}
      .markdown-table-scroll {{ max-height: 65vh; }}
      .toc-toggle {{ margin-left: 6px; }}
    }}
    /* Images: keep thumbnails readable in narrow table cells; click to enlarge */
    .markdown-body img {{ cursor: zoom-in; }}
    .img-lightbox {{
      position: fixed; inset: 0; z-index: 1000; display: none;
      align-items: center; justify-content: center;
      background: rgba(0, 0, 0, 0.82); cursor: zoom-out;
    }}
    .img-lightbox.open {{ display: flex; }}
    .img-lightbox img {{
      max-width: 94vw; max-height: 94vh; background: #fff;
      box-shadow: 0 4px 24px rgba(0, 0, 0, 0.5); cursor: zoom-out;
    }}
  </style>
  <script>
    // Inject copy buttons into every <pre><code> block
    document.querySelectorAll('pre').forEach(function(pre) {{
      var wrapper = document.createElement('div');
      wrapper.className = 'code-wrapper';
      pre.parentNode.insertBefore(wrapper, pre);
      wrapper.appendChild(pre);
      var btn = document.createElement('button');
      btn.className = 'copy-btn';
      btn.textContent = '复制';
      wrapper.appendChild(btn);
      btn.addEventListener('click', function() {{
        var code = pre.querySelector('code') || pre;
        var text = code.innerText;
        function onSuccess() {{
          btn.textContent = '已复制';
          btn.classList.add('copied');
          setTimeout(function() {{ btn.textContent = '复制'; btn.classList.remove('copied'); }}, 1500);
        }}
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          navigator.clipboard.writeText(text).then(onSuccess);
        }} else {{
          var ta = document.createElement('textarea');
          ta.value = text;
          ta.style.cssText = 'position:fixed;top:0;left:0;opacity:0';
          document.body.appendChild(ta);
          ta.focus(); ta.select();
          document.execCommand('copy');
          document.body.removeChild(ta);
          onSuccess();
        }}
      }});
    }});
  </script>
  <script>
    // Images: enforce a minimum display size (never above natural size) and
    // open a lightbox on click. A following "原图" link is used as the large
    // version when it loads; otherwise the local image is shown.
    (function() {{
      var MIN_W = 140;
      var imgs = document.querySelectorAll('.markdown-body img');
      function applyMin(img) {{
        if (img.naturalWidth > 48) img.style.minWidth = Math.min(img.naturalWidth, MIN_W) + 'px';
      }}
      var box = document.createElement('div');
      box.className = 'img-lightbox';
      var big = document.createElement('img');
      box.appendChild(big);
      document.body.appendChild(box);
      function close() {{ box.classList.remove('open'); big.removeAttribute('src'); }}
      box.addEventListener('click', close);
      document.addEventListener('keydown', function(e) {{ if (e.key === 'Escape') close(); }});
      imgs.forEach(function(img) {{
        if (img.complete) applyMin(img); else img.addEventListener('load', function() {{ applyMin(img); }});
        img.addEventListener('click', function(e) {{
          e.preventDefault();
          big.src = img.currentSrc || img.src;
          box.classList.add('open');
          var a = img.nextElementSibling;
          if (a && a.tagName === 'A' && a.textContent.indexOf('原图') !== -1) {{
            var hi = new Image();
            hi.onload = function() {{ if (box.classList.contains('open')) big.src = hi.src; }};
            hi.src = a.href;
          }}
        }});
      }});
    }})();
  </script>
</body>
</html>"""
    response = Response(content=html, media_type="text/html")
    if request.query_params.get("download") == "1":
        from urllib.parse import quote

        response.headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(path.stem + '.html')}"
    return response


async def render_markdown_file(path: Path) -> str:
    """Render a local Markdown file using the same document as the /md route."""
    request = Request({"type": "http", "query_string": b""})
    response = await render_md(request, str(path))
    return bytes(response.body).decode("utf-8")


@app.get("/api/tsv/key/{file_path:path}")
async def api_tsv_key(
    request: Request,
    file_path: str,
    key: str,
    reload: Optional[bool] = False,
    names: Optional[str] = None,
    header: Optional[bool] = True,
    delim: str = "\t",
    sheet: Optional[str] = None,
    limit: int = 300,
):
    """Return top unique non-empty values for a column (capped to avoid UI freeze)."""
    path = Path(file_path)
    if not path.is_file():
        return {"error": f"File not found: {file_path}"}

    names_list = tuple(names.split(",")) if names else None
    df = read_file(
        file_path,
        names_list,
        header=header if header is not None else True,
        delim=delim,
        sheet=sheet,
        reload=bool(reload),
    )
    if df is None or str(key) not in df.columns:
        return JSONResponse([])

    series = df[str(key)].dropna().astype(str)
    series = series[series != ""]
    top_n = max(1, min(limit, 2000))
    keys = series.value_counts().head(top_n).index.tolist()
    return JSONResponse(keys)


@app.get("/api/tsv/stats/{file_path:path}")
async def api_tsv_stats(
    file_path: str,
    col: str,
    reload: Optional[bool] = False,
    names: Optional[str] = None,
    header: Optional[bool] = True,
    delim: str = "\t",
    sheet: Optional[str] = None,
    top_n: int = 10,
) -> JSONResponse:
    """Return distribution summary and numeric quantiles for a single column."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")

    names_list = tuple(names.split(",")) if names else None
    df = read_file(
        file_path,
        names_list,
        header=header if header is not None else True,
        delim=delim,
        sheet=sheet,
        reload=bool(reload),
    )
    if df is None:
        raise HTTPException(status_code=404, detail="File not found or empty.")
    if col not in df.columns:
        raise HTTPException(status_code=404, detail=f"Column not found: {col}")

    total_rows = len(df)
    raw_series = df[col].fillna("").astype(str)
    non_empty = raw_series[raw_series.str.strip() != ""]
    non_empty_count = int(len(non_empty))
    empty_count = total_rows - non_empty_count
    unique_count = int(non_empty.nunique())

    vc = non_empty.value_counts().head(max(1, min(top_n, 50)))
    top_values = [
        {
            "value": str(val),
            "count": int(cnt),
            "ratio": round(int(cnt) / non_empty_count, 4) if non_empty_count else 0.0,
        }
        for val, cnt in vc.items()
    ]

    numeric_stats: dict[str, Any] | None = None
    if non_empty_count > 0:
        nums = pd.to_numeric(non_empty, errors="coerce")
        finite = nums[nums.notna() & nums.map(lambda v: v == v and abs(v) != float("inf"))]
        if len(finite) / non_empty_count >= 0.8 and len(finite) > 0:
            numeric_stats = {
                "count": int(len(finite)),
                "min": round(float(finite.min()), 6),
                "p50": round(float(finite.quantile(0.5)), 6),
                "mean": round(float(finite.mean()), 6),
                "p95": round(float(finite.quantile(0.95)), 6),
                "max": round(float(finite.max()), 6),
            }

    return JSONResponse(
        {
            "column": col,
            "totalRows": total_rows,
            "nonEmptyCount": non_empty_count,
            "emptyCount": empty_count,
            "nonEmptyRate": round(non_empty_count / total_rows, 4) if total_rows else 0.0,
            "uniqueCount": unique_count,
            "topValues": top_values,
            "numeric": numeric_stats,
        }
    )


@app.get("/api/tsv/{file_path:path}")
async def api_tsv(
    request: Request,
    file_path: str,
    start: Optional[int] = 0,
    length: Optional[int] = 500,
    reload: Optional[bool] = False,
    key: Optional[str] = None,
    value: Optional[str] = None,
    q: Optional[str] = None,
    draw: Optional[int] = -1,
    names: Optional[str] = None,
    header: Optional[bool] = True,
    json_link_cols: Optional[str] = None,
    json_cols: Optional[str] = None,
    delim: str = "\t",
    sheet: Optional[str] = None,
):
    """return table data as json for tabulator ajax call"""
    path = Path(file_path)
    if not path.is_file():
        return {"error": f"File not found: {file_path}"}

    names_list = tuple(names.split(",")) if names else None
    df = read_file(
        file_path,
        names_list,
        header=header if header is not None else True,
        delim=delim,
        sheet=sheet,
        reload=bool(reload),
    )

    if df is None:
        return {"error": "File not found."}

    records_total = len(df)

    if key and value is not None and value != "" and key in df.columns:
        df_filtered = df[df[key].fillna("").astype(str) == str(value)]
    else:
        df_filtered = df

    search_value = (q if q is not None else request.query_params.get("search[value]", "")).strip()
    if search_value and len(df_filtered) > 0:
        mask = pd.Series(False, index=df_filtered.index)
        for col in df_filtered.columns:
            mask |= (
                df_filtered[col]
                .fillna("")
                .astype(str)
                .str.contains(search_value, case=False, regex=False, na=False)
            )
        filtered_df = df_filtered[mask]
    else:
        filtered_df = df_filtered

    safe_start = max(0, start or 0)
    safe_length = length if length is not None else 500
    sliced = filtered_df[safe_start : safe_start + safe_length] if safe_length > 0 else filtered_df[safe_start:]

    return JSONResponse(
        {
            "data": sliced.fillna("").to_dict(orient="records"),
            "recordsTotal": records_total,
            "recordsFiltered": len(filtered_df),
            "start": safe_start,
            "length": safe_length,
            "draw": draw,
        },
    )


@app.get("/api/tsv/cell/{file_path:path}")
async def get_tsv_cell_content(
    file_path: str,
    row_index: int,
    col_index: int,
    names: Optional[str] = None,
    header: Optional[bool] = True,
    delim: str = "\t",
    sheet: Optional[str] = None,
) -> JSONResponse:
    """Retrieve raw content of a specific cell in a TSV file."""
    path = Path(file_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")

    names_list = tuple(names.split(",")) if names else None

    # Read the file with no json_cols processed to get raw content
    df = read_file(file_path, names_list, header=header, delim=delim, sheet=sheet)  # Ensure raw content

    if df is None:
        raise HTTPException(status_code=404, detail="File not found or empty.")

    try:
        cell_value = df.iloc[row_index, col_index]
        return JSONResponse({"content": str(cell_value)})
    except IndexError as e:
        raise HTTPException(status_code=400, detail="Row or column index out of bounds.") from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error retrieving cell content: {e}") from e


def get_db_connection(db_path: str):
    if not os.path.exists(db_path):
        raise HTTPException(status_code=404, detail=f"Database path '{db_path}' does not exist.")
    try:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row  # 以字典形式返回行
        return conn
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/db/{db_path:path}")
def read_db(
    db_path: Path,
    table: Optional[str] = Query(None, description="Name of the table to query."),
    col: Optional[str] = Query(None, description="Column name for filtering."),
    value: Optional[str] = Query(None, description="Value for filtering."),
    limit: int = Query(10, ge=1, description="Limit the number of returned records."),
):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()
    if table:
        # 查询指定表的数据
        # try:
        #     cursor.execute(f"SELECT * FROM {table}")
        #     rows = cursor.fetchmany(size=10)
        #     # 获取列名
        #     columns = rows[0].keys() if rows else []
        #     data = [dict(row) for row in rows]
        #     return {"table": table, "columns": columns, "data": data}
        # except sqlite3.Error as e:
        #     raise HTTPException(status_code=400, detail=f"Error querying table '{table}': {str(e)}")
        # finally:
        #     conn.close()
        # 验证表名是否存在，防止 SQL 注入
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?;", (table,))
        if not cursor.fetchone():
            conn.close()
            raise HTTPException(
                status_code=400,
                detail=f"Table '{table}' does not exist in the database.",
            )

        # 构建查询语句
        base_query = f"SELECT * FROM {table}"
        parameters = []

        if col and value:
            # 验证列名是否存在
            cursor.execute(f"PRAGMA table_info({table});")
            columns = [row["name"] for row in cursor.fetchall()]
            if col not in columns:
                conn.close()
                raise HTTPException(
                    status_code=400,
                    detail=f"Column '{col}' does not exist in table '{table}'.",
                )
            base_query += f" WHERE {col} = ?"
            parameters.append(value)

        base_query += " LIMIT ?"
        parameters.append(limit)

        try:
            cursor.execute(base_query, parameters)
            rows = cursor.fetchall()
            # 获取列名
            columns = rows[0].keys() if rows else []
            data = [dict(row) for row in rows]
            return {"table": table, "columns": columns, "data": data}
        except sqlite3.Error as e:
            raise HTTPException(status_code=400, detail=f"Error querying table '{table}': {e!s}") from e
        finally:
            conn.close()
    else:
        # 获取数据库中所有表及其模式
        try:
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = [row["name"] for row in cursor.fetchall()]
            db_info = {}
            for tbl in tables:
                cursor.execute(f"PRAGMA table_info({tbl});")
                columns = [dict(col) for col in cursor.fetchall()]
                db_info[tbl] = columns
            return {"tables": db_info}
        except sqlite3.Error as e:
            raise HTTPException(status_code=500, detail=str(e)) from e
        finally:
            conn.close()


@app.get("/json_viewer")
async def json_viewer(content: str = Query(..., description="JSON content to display")):
    """Displays JSON content in a readable format."""
    try:
        parsed_json = json.loads(content)
        pretty_json = json.dumps(parsed_json, indent=4, ensure_ascii=False)
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <title>JSON Viewer</title>
    <style>
        body {{ background-color: #f0f0f0; margin: 20px; }}
        pre {{ background-color: #ffffff; padding: 15px; border-radius: 5px; overflow-x: auto; }}
    </style>
</head>
<body>
    <pre><code>{pretty_json}</code></pre>
</body>
</html>"""
        return Response(content=html_content, media_type="text/html")
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail="Invalid JSON content") from e


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint that selects a port (or validates explicit port) and starts uvicorn."""
    parser = argparse.ArgumentParser(description="Run fserver.")
    parser.add_argument("--host", default=os.environ.get("FSERVER_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--reload", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    explicit_port = args.port if args.port is not None else _parse_valid_port(os.environ.get("FSERVER_PORT"))
    start, end = _parse_port_range(os.environ.get("FSERVER_PORT_RANGE"))
    port = select_available_port(host=args.host, preferred_port=explicit_port, start=start, end=end)
    os.environ["FSERVER_PORT"] = str(port)

    import uvicorn
    from uvicorn.config import LOGGING_CONFIG

    LOGGING_CONFIG["formatters"]["access"]["fmt"] = "%(asctime)s " + LOGGING_CONFIG["formatters"]["access"]["fmt"]
    uvicorn.run("fserver:app", host=args.host, port=port, reload=args.reload)


if __name__ == "__main__":
    main()
