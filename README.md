# fserver

[English](README.en.md) | 中文

面向工程师的轻量级文件服务器与数据查看器，提供目录浏览、文件上传、表格查看、数据导出和 Markdown 渲染。

## 功能

### 文件管理

- 浏览本地目录和文件，目录路径与 URL 直接对应。
- 目录列表通过 `GET /api/list/{path}` JSON API 加载，前端使用 Tabulator。
- 目录页、Markdown 页和表格页均可一键复制当前绝对路径。
- 文件名点击规则：`.md` 打开 Markdown，`.tsv`/`.csv`/`.xlsx` 打开表格，其他文件直接下载。
- list 与 Markdown 页面共用同一套面包屑组件，长路径可横向滚动。
- 将文件拖拽或通过 API 上传到指定目录。
- 下载原始文件。
- 将 TSV、CSV、JSON Lines 等表格文件转换为 Excel。

### 表格查看器

- 支持 TSV、CSV、JSON Lines 和 XLSX。
- 服务端分页，适合查看大型文件。
- 按列和值搜索和筛选。
- 隐藏或显示列。
- 自动识别并格式化单元格中的 JSON。
- 自动识别图片 URL 并渲染预览。
- 对列数不规则的 TSV/CSV 启用兼容模式，并显示提示。
- 表格查看器基于 Tabulator，内置列宽拖拽、冻结首列、列显示和布局持久化。
- 页面顶部提供当前表格文件绝对路径的一键复制按钮。

### Markdown 查看器

- 支持 GitHub 风格 Markdown、代码高亮和 Mermaid 图表。
- 每个 Mermaid 图表可单独复制源码或高清 PNG 图片；普通 HTTP 环境会回退为可粘贴的富文本图片，同时保留点击放大和缩放交互。
- Markdown 表格使用独立滚动视口：表头固定，宽表横向滚动，支持拖动列边界调整列宽，并在当前浏览器会话内保留列宽。
- 每个 Markdown 表格右上方提供“复制表格”按钮，复制表头和全部数据；剪贴板同时提供 HTML 表格和制表符分隔文本，便于粘贴到文档或 Excel，不支持时回退到纯文本复制。
- 自动生成目录侧边栏。
- 目录侧边栏支持拖拽调整宽度、折叠和展开。
- 侧边栏宽度和折叠状态会保存在浏览器 `localStorage` 中。
- 代码块提供复制按钮。
- 顶部面包屑与目录页保持一致，并提供当前 Markdown 文件绝对路径的复制按钮。
- 支持下载包含上述交互能力的 HTML 文件。

## 快速开始

项目使用 `uv` 管理 Python 依赖，需要 Python 3.12 或更高版本。

```bash
# 安装 uv（如果尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 克隆项目
git clone <repo_url>
cd fserver

# 创建 .venv、安装依赖，并把 fp 安装到 ~/.local/bin
make install
```

### 1. 启动服务

开发模式（热重载，端口 `8000`）：

```bash
uv run uvicorn fserver:app --host 0.0.0.0 --port 8000 --reload
```

打开 `http://localhost:8000/list/`。

生产或简单运行模式（端口 `8113`）：

```bash
uv run python fserver.py
```

也可以使用 Makefile：

```bash
make install                     # 安装项目及依赖
make run                         # 热重载开发服务，默认端口 8000
make serve                       # 直接运行 fserver.py，默认端口 8113
```

`make run` 的参数可以通过环境变量覆盖，例如：

```bash
make run HOST=127.0.0.1 PORT=8113
```

### 2. 安装并调用 `fp`

`make install` 会先通过 `uv sync` 创建项目环境，再链接 `.venv/bin/fp` 到
`~/.local/bin/fp`。如果该目录已经在 `PATH` 中，可以直接在任意目录运行：

```bash
fp README.md
```

可以指定其他安装前缀：

```bash
make install PREFIX="$HOME/.local"
```

安装入口指向当前仓库的虚拟环境，因此修改代码后会立即生效；如果移动或删除仓库，需要在新位置重新执行 `make install`。

如果 zsh 配置里已经有旧的 `fp()` shell 函数，它会遮蔽 `~/.local/bin/fp`。删除旧函数后重新打开
终端，或在当前会话执行 `unfunction fp`。

项目内生成的 `.venv/bin/fp` 仍然可用：

```bash
.venv/bin/fp README.md
```

激活虚拟环境后，可以省略路径：

```bash
source .venv/bin/activate       # Linux/macOS
fp README.md
fp data.tsv some-directory
```

不激活环境时，使用 `uv run`：

```bash
uv run fp README.md
```

也可以通过 Makefile 调用：

```bash
make fp ARGS="README.md data.tsv"
```

Markdown 文件会输出预览和交互式 HTML 下载地址；表格文件会输出表格查看和 Excel 地址；目录只输出目录浏览地址。

```bash
fp --host bddwd-acg-tge43qlalf9.bddwd.baidu.com --port 8113 README.md
fp --format json README.md
fp --html README.md              # 在 README.md 旁生成 README.html
fp -d templates                  # 按名称查找目录
```

`--html`（别名 `--export-html`）会使用与 `/md/` 页面相同的渲染器，将每个 Markdown 输入直接转换成同目录、同名的 `.html` 文件；若目标已存在则覆盖。

安装了 `fzf` 时，不带目录分隔符的裸文件名会按完整 basename 递归查找，当前目录里的同名文件也计入候选；
只有唯一结果时直接使用，有多个结果时进入选择器。例如当前目录和子目录都有 `data.tsv`：

```bash
fp data.tsv
```

没有 `fzf` 时行为保持原样：只把参数当作直接路径。也可以显式使用 `--no-fzf` 恢复这一行为。
`fd` 是可选加速项，存在时用于查找，否则回退到文件系统遍历。可通过可重复的
`--fzf-arg` 向 `fzf` 透传参数。

可通过 `--host`、`--port` 和 `--scheme` 覆盖服务器地址，默认值为本机主机名、`8113` 和 `http`。macOS 默认使用 `socket.gethostname()`，避免 `socket.getfqdn()` 将回环地址反向解析为 `1.0.0.127.in-addr.arpa`。

## API

### 浏览和查看

- `GET /list/{path}`：浏览目录；如果是 `.md`、`.tsv`、`.csv` 或 `.xlsx` 文件则跳转预览，其他文件跳转下载。
- `GET /api/list/{path}`：返回绝对路径、目录项、元数据、面包屑和文件默认打开/预览/下载 URL。
- `GET /tsv/{path}`：Tabulator 表格查看器。
  - `start`：起始行，默认 `0`。
  - `length`：返回行数，默认 `1000`。
  - `key` / `value`：按列名和值筛选。
  - `names`：以逗号分隔的自定义列名。
  - `header`：是否将首行作为表头。
  - `delim`：字段分隔符，默认 `\t`；CSV 可传 `delim=,`。
  - `json_cols`：需要格式化 JSON 的列。
  - `json_link_cols`：需要渲染 JSON 链接的列。
  - `image_cols`：需要渲染图片预览的列。
  - `hide_cols`：默认隐藏的列。
- `GET /md/{path}`：渲染 Markdown 文件。
- `GET /md/{path}?download=1`：下载包含交互能力的 HTML。
- `GET /txt/{path}`：以纯文本查看文件。

### 下载和导出

- `GET /download/{path}`：下载原始文件。
- `GET /excel/{path}`：将表格文件转换为 Excel 后下载。

### 工具接口

- `GET /api/tsv/key/{path}`：获取指定列的唯一值。
- `GET /json_viewer`：打开独立的 JSON 格式化查看页面。

## 架构

- 后端：Python、FastAPI、Pandas、Aiofiles。
- 模板：Jinja2 和原生 HTML。
- 表格交互：Tabulator。
- Markdown：Python-Markdown、代码高亮、Mermaid、column-resizer。
- 缓存：使用 `cachetools` 缓存已读取的 DataFrame，默认缓存 48 小时。

## 注意事项

- 文件路径相对于服务进程的当前工作目录。
- Markdown HTML 和表格查看器使用 CDN 加载 Mermaid、column-resizer、Tabulator、代码高亮和样式；离线环境下这些外部资源可能无法加载。
- 当前大文件读取仍会将 DataFrame 加载到内存，超大文件建议关注进程内存使用。

## 待办事项

- [ ] 流式读取超大文件，降低内存占用。
- [ ] 支持简单的文本文件在线编辑。
- [ ] 提供 Docker 镜像。
