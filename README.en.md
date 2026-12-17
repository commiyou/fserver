# fserver

[中文](README.md) | English

A lightweight file server and data viewer for engineers. It provides directory browsing, file uploads, tabular data inspection, exports, and Markdown rendering.

## Features

### File management

- Browse local directories and files with URL paths that map directly to the filesystem.
- Load directory listings through `GET /api/list/{path}` and render them with Tabulator.
- Copy the current absolute directory, Markdown, or table path with one click.
- Filename clicks open Markdown for `.md`/`.markdown`, the spreadsheet viewer (`/xlsx`) for `.xlsx`, the table viewer (`/tsv`) for `.tsv`/`.csv`, inline browser rendering (`/view`) for `.html`/`.htm`/`.svg`/images/PDF/media, the code viewer (`/code`) for source/text files, and attachment downloads (`/download`) for other binaries.
- The list and Markdown pages share the same breadcrumb component, with horizontal scrolling for long paths.
- Upload files to a target directory through the UI or API.
- Download original files.
- Convert TSV, CSV, and JSON Lines data into Excel workbooks.

### Spreadsheet viewer (`/xlsx`)

- Dedicated viewer for `.xlsx` workbooks; clicking `.xlsx` in `/list` or opening `.xlsx` via `/tsv/{path}` redirects to `/xlsx/{path}` by default (pass `?mode=tsv` to switch to Tabulator).
- Supports bottom sheet tabs (with chart/image badges and URL `?sheet=` sync), merged cells, frozen header rows, draggable column widths, cell styles (fonts, colors, fills, alignment, wrapping), and hyperlinks.
- Extracts and renders native Excel charts (bar, horizontal bar, line, pie, etc.) via Chart.js.
- Supports both floating images (with show/dim/hide toggle) and WPS/Excel `DISPIMG` embedded cell images, with click-to-zoom lightbox preview.
- Includes in-page search highlighting (Enter to jump), a top formula/cell preview bar with one-click copy, row pagination, and automatic cache invalidation keyed by `(mtime, size)`.

### Tabular viewer (`/tsv`)

- Supports TSV, CSV, JSON Lines, and XLSX (`?mode=tsv&sheet=...`).
- Cache keys include `(mtime, size)` so disk updates take effect automatically; TSV/CSV columns are read as strings to preserve long numeric IDs and leading zeros, with smart numeric/text sorting.
- Supports local filtering and **full-file server-side search** (`q`), column value filtering (capped to top 300 frequent values), multi-column header filters, and batch pagination (previous/next batch).
- Automatically detects and renders `http(s)://` links, image URLs (with lightbox preview), and formatted JSON inside cells (toggleable).
- Includes a top cell preview bar (one-click copy, JSON expand/format, direct link open) and wrap/compact row toggles.
- Includes **column distribution & numeric stats** (non-empty rate, unique count, top-10 frequency bars, and `min/p50/mean/p95/max` quantiles; click any top value to filter).
- Column picker supports column search and quick select-all / none / first-10 actions; supports copying filtered rows as TSV or exporting filtered rows as CSV.
- Load ragged TSV/CSV files in compatibility mode and show a warning.
- Built on Tabulator with column resizing, a frozen first column, visibility controls, and persisted layout.

### Markdown viewer

- Render GitHub-style Markdown with code highlighting and Mermaid diagrams.
- Copy a Mermaid diagram's source code or a high-resolution PNG image independently. Plain HTTP pages fall back to a rich-text image that can still be pasted into documents, while the existing click-to-zoom viewer remains available.
- Give Markdown tables a dedicated scroll viewport with a sticky header, horizontal scrolling, draggable column widths, and column-width persistence within the browser session.
- Generate a table-of-contents sidebar automatically.
- Resize the sidebar by dragging, or collapse and expand it.
- Persist sidebar width and collapsed state in browser `localStorage`.
- Add copy buttons to code blocks.
- Copy any Markdown table, including its headers and all rows, with the “复制表格” button above it. The clipboard provides an HTML table and tab-separated text for pasting into documents or spreadsheets, with a plain-text fallback.
- Use the same breadcrumbs as the directory page and provide a button to copy the current Markdown file's absolute path.
- Download a rendered HTML document that keeps these interactions.

## Quick start

The project uses `uv` for dependency management and requires Python 3.12 or newer.

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone the project
git clone <repo_url>
cd fserver

# Create .venv, install dependencies, and install fp in ~/.local/bin
make install
```

### 1. Start the server

Development mode (reload enabled, port `8000`):

```bash
uv run uvicorn fserver:app --host 0.0.0.0 --port 8000 --reload
```

Open `http://localhost:8000/list/`.

Simple or production-style mode (port `8113`):

```bash
uv run python fserver.py
```

You can also use the Makefile:

```bash
make install                     # Install the project and dependencies
make run                         # Development server with reload, port 8000
make serve                       # Run fserver.py directly, port 8113
```

Override the `make run` address or port with environment variables:

```bash
make run HOST=127.0.0.1 PORT=8113
```

### 2. Install and invoke `fp`

`make install` creates the project environment with `uv sync`, then links `.venv/bin/fp` to
`~/.local/bin/fp`. If that directory is on `PATH`, the command works from any directory:

```bash
fp README.md
```

Choose another installation prefix with:

```bash
make install PREFIX="$HOME/.local"
```

The installed entry point targets this checkout's virtual environment, so source changes take
effect immediately. Re-run `make install` if the checkout moves.

An existing zsh `fp()` shell function shadows `~/.local/bin/fp`. Remove the old function and open
a new terminal, or run `unfunction fp` in the current session.

The project-local `.venv/bin/fp` executable remains available:

```bash
.venv/bin/fp README.md
```

After activating the virtual environment, omit the path:

```bash
source .venv/bin/activate       # Linux/macOS
fp README.md
fp data.tsv some-directory
```

Without activating the environment, use `uv run`:

```bash
uv run fp README.md
```

You can also use the Makefile wrapper:

```bash
make fp ARGS="README.md data.tsv"
```

Files print `open` (dispatched by `/open` to the right viewer or inline renderer) and `download` (attachment download) URLs; directories print only the `list` URL.

```bash
fp --host bddwd-acg-tge43qlalf9.bddwd.baidu.com --port 8113 README.md
fp --format json README.md
fp --html README.md              # Write README.html next to README.md
fp review                        # Fuzzy path search with fzf when not found directly (auto-selects unique match)
fp b3/review                     # Fuzzy search with path fragments
fp -f                            # Launch fzf interactively (Tab for multi-select)
fp -f b3 review                  # Multi-token fuzzy query (fzf --query "b3 review")
fp -d templates                  # Match directories only
fp -a -f config                  # Include normally excluded dirs (.git/.venv/node_modules)
```

`--html` (also available as `--export-html`) uses the same renderer as the `/md/` page to convert each Markdown input directly to a same-name `.html` file in the source directory. An existing target is overwritten.

Lookup rules:
- Existing local paths (relative paths, `~`, `.`, `..`) resolve **directly** with no tree scan. Use `fp -f <query>` to force recursive search even when a local match exists.
- Non-existent relative queries in an interactive terminal with `fzf` stream candidates into `fzf` (`--query <query> --select-1 --exit-0 --multi`): a unique match is selected automatically, multiple matches open the picker (with multi-select), and zero matches exit immediately.
- Candidate discovery ignores `.gitignore` so generated artifacts/data (`runs/`, `data/`, `*.xlsx`, `*.csv`) remain searchable, while excluding noisy directories (`.git`, `.venv`, `node_modules`, `__pycache__`, etc.) unless `-a/--all` is set.
- Without `fzf`, in non-TTY environments, or with `--no-fzf`, arguments are treated strictly as direct paths. `fd` is used for streaming when installed, falling back to a pruned directory walk. Repeat `--fzf-arg` to pass extra arguments to `fzf`.

Override the server address with `--host`, `--port`, and `--scheme`. Defaults are the local hostname, `8113`, and `http`. On macOS, the hostname comes from `socket.gethostname()` so a loopback reverse lookup cannot produce `1.0.0.127.in-addr.arpa`.

## API

### Browse and view

- `GET /open/{path}`: Smart path dispatcher (supports `~` expansion and `:line[:col]` / `:start-end` line specs, routing text files with line specs directly to `/code`; optional `?view=code|view|raw|download|md|tsv|xlsx` override).
- `GET /list/{path}`: Browse a directory; file paths redirect to their default viewer or download.
- `GET /api/list/{path}`: Return absolute path, directory entries, metadata, breadcrumbs, and default-open/preview/code/download URLs as JSON.
- `GET /view/{path}`: Serve a file inline with its detected MIME type for browser rendering (HTML, SVG, images, PDF, audio/video).
- `GET /code/{path}`: Line-numbered, syntax-highlighted code/text viewer with pagination for large files.
- `GET /xlsx/{path}`: Open the dedicated `.xlsx` spreadsheet viewer.
  - `sheet`: Sheet name or index.
  - `row_start` / `row_limit`: Pagination offset and page size (defaults `0` / `500`, `-1` for all rows).
  - `reload`: Set `true` to bypass cache.
- `GET /tsv/{path}`: Open the Tabulator tabular viewer (redirects `.xlsx` to `/xlsx/{path}` with `307` unless `mode=tsv` is passed).
  - `start` / `length`: Batch starting row and batch size, defaults `0` / `1000`.
  - `key` / `value`: Filter by column name and exact value.
  - `q`: Full-file server-side keyword search (case-insensitive).
  - `sheet`: Target sheet name when viewing `.xlsx`.
  - `mode`: Pass `tsv` to open `.xlsx` directly in Tabulator without redirecting.
  - `names`: Comma-separated custom column names.
  - `header`: Whether the first row is a header.
  - `delim`: Field delimiter, defaulting to `\t`; pass `delim=,` for CSV.
  - `json_cols` / `json_link_cols` / `image_cols` / `hide_cols`: Explicitly specify JSON, image, or hidden columns.
- `GET /md/{path}`: Render a Markdown file.
- `GET /md/{path}?download=1`: Download the rendered interactive HTML.
- `GET /txt/{path}`: View a file as plain text.

### Download and export

- `GET /download/{path}`: Download the original file as an attachment (`Content-Disposition: attachment`).
- `GET /excel/{path}`: Convert tabular data to an Excel download.

### Utility endpoints

- `GET /api/tsv/key/{path}`: Return top frequent unique values for a column (capped at 300 by default).
- `GET /api/tsv/stats/{path}`: Return column non-empty rate, unique count, top-N frequency distribution, and numeric quantiles.
- `GET /api/xlsx/meta/{path}`: Return `.xlsx` workbook metadata and sheet list.
- `GET /api/xlsx/sheet/{path}`: Return paginated cells, styles, charts, and floating image metadata for one `.xlsx` sheet.
- `GET /api/xlsx/image/{path}`: Return extracted floating or `DISPIMG` cell image bytes by ID.
- `GET /json_viewer`: Open the standalone JSON formatter.

## Architecture

- Backend: Python, FastAPI, Pandas, OpenPyXL, and Aiofiles.
- Templates: Jinja2 and native HTML.
- Table and chart interactions: Tabulator and Chart.js.
- Markdown: Python-Markdown, code highlighting, Mermaid, and column-resizer.
- Caching: `cachetools` caches loaded data keyed by path and `(mtime, size)` for automatic invalidation on file changes.

## Notes

- File paths are relative to the service process's current working directory.
- Markdown HTML and the tabular viewer load Mermaid, column-resizer, Tabulator, syntax highlighting, and styles from CDNs. Those resources may not load in an offline environment.
- Large files are currently loaded into memory as DataFrames. Monitor process memory for very large inputs.

## Roadmap

- [ ] Stream very large files to reduce memory usage.
- [ ] Add simple in-browser text editing.
- [ ] Provide a Docker image.
