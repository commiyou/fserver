# fserver

[中文](README.md) | English

A lightweight file server and data viewer for engineers. It provides directory browsing, file uploads, tabular data inspection, exports, and Markdown rendering.

## Features

### File management

- Browse local directories and files with URL paths that map directly to the filesystem.
- Load directory listings through `GET /api/list/{path}` and render them with Tabulator.
- Copy the current absolute directory, Markdown, or table path with one click.
- Filename clicks open Markdown for `.md`, the table viewer for `.tsv`/`.csv`/`.xlsx`, and download all other files.
- The list and Markdown pages share the same breadcrumb component, with horizontal scrolling for long paths.
- Upload files to a target directory through the UI or API.
- Download original files.
- Convert TSV, CSV, and JSON Lines data into Excel workbooks.

### Tabular viewer

- Supports TSV, CSV, JSON Lines, and XLSX.
- Server-side pagination for large files.
- Search and filter by column and value.
- Hide and show columns.
- Automatically format JSON values inside cells.
- Render image URL previews.
- Load ragged TSV/CSV files in compatibility mode and show a warning.
- The tabular viewer uses Tabulator with column resizing, a frozen first column, visibility controls, and persisted layout.
- The page header can copy the absolute path of the current table file.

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

Markdown files print preview and interactive HTML download URLs. Tabular files print table-view and Excel URLs. Directories print only the directory listing URL.

```bash
fp --host bddwd-acg-tge43qlalf9.bddwd.baidu.com --port 8113 README.md
fp --format json README.md
fp --html README.md              # Write README.html next to README.md
fp -d templates                  # Find a directory by name
```

`--html` (also available as `--export-html`) uses the same renderer as the `/md/` page to convert each Markdown input directly to a same-name `.html` file in the source directory. An existing target is overwritten.

With `fzf` installed, a bare filename without directory separators is searched recursively by exact
basename, including an identically named file in the current directory. A unique result is used
directly; multiple results open the selector:

```bash
fp data.tsv
```

Without `fzf`, arguments retain their original behavior as direct paths. Use `--no-fzf` to force
that behavior when `fzf` is installed. `fd` optionally accelerates lookup and falls back to
filesystem traversal. Repeat `--fzf-arg` to pass arguments to `fzf`.

Override the server address with `--host`, `--port`, and `--scheme`. Defaults are the local hostname, `8113`, and `http`. On macOS, the hostname comes from `socket.gethostname()` so a loopback reverse lookup cannot produce `1.0.0.127.in-addr.arpa`.

## API

### Browse and view

- `GET /list/{path}`: Browse a directory. `.md`, `.tsv`, `.csv`, and `.xlsx` files open a viewer; other files download.
- `GET /api/list/{path}`: Return absolute path, directory entries, metadata, breadcrumbs, and default-open/preview/download URLs as JSON.
- `GET /tsv/{path}`: Open the Tabulator tabular viewer.
  - `start`: Starting row, default `0`.
  - `length`: Number of rows, default `1000`.
  - `key` / `value`: Filter by column name and value.
  - `names`: Comma-separated custom column names.
  - `header`: Whether the first row is a header.
  - `delim`: Field delimiter, defaulting to `\t`; pass `delim=,` for CSV.
  - `json_cols`: Columns to format as JSON.
  - `json_link_cols`: Columns to render as JSON links.
  - `image_cols`: Columns to render as image previews.
  - `hide_cols`: Columns hidden by default.
- `GET /md/{path}`: Render a Markdown file.
- `GET /md/{path}?download=1`: Download the rendered interactive HTML.
- `GET /txt/{path}`: View a file as plain text.

### Download and export

- `GET /download/{path}`: Download the original file.
- `GET /excel/{path}`: Convert tabular data to an Excel download.

### Utility endpoints

- `GET /api/tsv/key/{path}`: Return unique values for a column.
- `GET /json_viewer`: Open the standalone JSON formatter.

## Architecture

- Backend: Python, FastAPI, Pandas, and Aiofiles.
- Templates: Jinja2 and native HTML.
- Table interactions: Tabulator.
- Markdown: Python-Markdown, code highlighting, Mermaid, and column-resizer.
- Caching: `cachetools` caches loaded DataFrames for 48 hours by default.

## Notes

- File paths are relative to the service process's current working directory.
- Markdown HTML and the tabular viewer load Mermaid, column-resizer, Tabulator, syntax highlighting, and styles from CDNs. Those resources may not load in an offline environment.
- Large files are currently loaded into memory as DataFrames. Monitor process memory for very large inputs.

## Roadmap

- [ ] Stream very large files to reduce memory usage.
- [ ] Add simple in-browser text editing.
- [ ] Provide a Docker image.
