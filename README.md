# fserver

[English](README.en.md) | 中文

面向工程师的轻量级文件服务器与数据查看器，提供目录浏览、文件上传、表格查看、数据导出和 Markdown 渲染。

## 功能

### 文件管理

- 浏览本地目录和文件，目录路径与 URL 直接对应。
- 目录列表通过 `GET /api/list/{path}` JSON API 加载，前端使用 Tabulator。
- 目录页、Markdown 页和表格页均可一键复制当前绝对路径。
- 文件名点击规则：`.md`/`.markdown` 打开 Markdown，`.xlsx` 打开电子表格查看器（`/xlsx`），`.tsv`/`.csv` 打开表格查看器（`/tsv`），`.html`/`.htm`/`.svg`/图片/PDF/音视频通过 `/view` 浏览器内联渲染，代码/文本文件打开 `/code`，其余二进制文件通过 `/download` 附件下载。
- list 与 Markdown 页面共用同一套面包屑组件，长路径可横向滚动。
- 将文件拖拽或通过 API 上传到指定目录。
- 下载原始文件。
- 将 TSV、CSV、JSON Lines 等表格文件转换为 Excel。

### 电子表格查看器（`/xlsx`）

- 专为 `.xlsx` 工作簿设计；目录页点击 `.xlsx` 或通过 `/tsv/{path}` 打开 `.xlsx` 默认跳转到 `/xlsx/{path}`（带 `?mode=tsv` 可切换回 Tabulator 表格视图）。
- 支持底部多 Sheet 标签切换（带图表/图片数徽章，同步 URL `?sheet=` 参数）、合并单元格、冻结首行、列宽拖拽调整、基础样式（字体/颜色/背景/对齐/换行/超链接）。
- 支持提取并渲染 Excel 原生图表（柱状图、水平条形图、折线图、饼图等，基于 Chart.js）。
- 同时支持标准浮动图片（可切换显示/半透明/隐藏）与 WPS/Excel `DISPIMG` 单元格内嵌图片，点击任意图片可弹灯箱看大图。
- 支持页内搜索高亮（Enter 跳转下一处）、顶部单元格完整内容预览与一键复制、按行分页加载及按文件 `(mtime, size)` 自动失效缓存。

### 表格查看器（`/tsv`）

- 支持 TSV、CSV、JSON Lines 和 XLSX（`?mode=tsv&sheet=...`）。
- 缓存按 `(mtime, size)` 自动失效；TSV/CSV 默认以字符串保真读取，避免长整数 ID 丢精度或前导零被吞，排序时自动按数值/文本智能比较。
- 支持当前页快速过滤与**全文件服务端搜索**（`q` 参数）、按列唯一值筛选（高频 Top 300 保护）、多列表头筛选以及分批加载翻页（上一批/下一批）。
- 自动识别并渲染单元格中的 `http(s)://` 链接、图片 URL（带点击灯箱放大）和 JSON（可折叠美化），可一键开关。
- 顶部提供单元格完整内容预览栏（支持一键复制、展开/格式化 JSON、直达链接），以及换行/紧凑行高切换。
- 支持**列分布与数值统计**（非空率、唯一值、Top 10 高频值与占比、数值列 `min/p50/mean/p95/max`，点击高频值可直接筛选）。
- 列选择器支持搜索列名及全选/全不选/前 10 列快捷操作；支持一键复制筛选结果（TSV）或导出筛选结果（CSV）。
- 对列数不规则的 TSV/CSV 启用兼容模式，并显示提示。
- 基于 Tabulator，内置列宽拖拽、冻结首列、列显隐和布局持久化。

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

文件统一输出 `open`（由服务端 `/open` 自动分流到对应查看器或内联渲染）和 `download`（附件下载）地址；目录只输出 `list` 目录浏览地址。

```bash
fp --host bddwd-acg-tge43qlalf9.bddwd.baidu.com --port 8113 README.md
fp --format json README.md
fp --html README.md              # 在 README.md 旁生成 README.html
fp review                        # 本地不存在时，用 fzf 按路径模糊查找（唯一命中直接输出）
fp b3/review                     # 支持带路径片段的模糊查找
fp -f                            # 直接拉起 fzf 交互选文件（支持 Tab 多选）
fp -f b3 review                  # 多词模糊搜索（等价于 fzf --query "b3 review"）
fp -d templates                  # 仅搜索目录
fp -a -f config                  # 包含默认排除的噪音目录（.git/.venv/node_modules 等）
```

`--html`（别名 `--export-html`）会使用与 `/md/` 页面相同的渲染器，将每个 Markdown 输入直接转换成同目录、同名的 `.html` 文件；若目标已存在则覆盖。

查找规则：
- 本地直接存在的路径（含相对路径、`~`、`.`/`..`）会**直接命中**，不扫描目录树；需要强制跨目录搜同名文件时用 `fp -f <词>`。
- 本地不存在的相对词/路径片段在交互终端且安装了 `fzf` 时，会流式喂给 `fzf`（`--query <词> --select-1 --exit-0 --multi`）：唯一命中自动选中，多命中弹出选择器（可 Tab 多选），0 命中直接退出报错。
- 扫描默认不按 `.gitignore` 屏蔽产物/数据目录（如 `runs/`、`data/`、`*.xlsx`、`*.csv`），仅排除 `.git`/`.venv`/`node_modules`/`__pycache__` 等噪音目录；加 `-a/--all` 可放开全部目录。
- 没有 `fzf`、非交互终端或传入 `--no-fzf` 时，只把参数当作直接路径。`fd` 存在时用于流式加速，否则回退到剪枝后的文件系统遍历。可通过可重复的 `--fzf-arg` 向 `fzf` 透传参数。

可通过 `--host`、`--port` 和 `--scheme` 覆盖服务器地址，默认值为本机主机名、`8113` 和 `http`。macOS 默认使用 `socket.gethostname()`，避免 `socket.getfqdn()` 将回环地址反向解析为 `1.0.0.127.in-addr.arpa`。

## API

### 浏览和查看

- `GET /open/{path}`：智能打开路径（支持 `~` 展开和 `:line[:col]` / `:start-end` 行号定位，带行号的文本文件直达 `/code`；可选 `?view=code|view|raw|download|md|tsv|xlsx` 覆盖默认视图）。
- `GET /list/{path}`：浏览目录；若为文件则按默认规则跳转到对应查看器或下载。
- `GET /api/list/{path}`：返回绝对路径、目录项、元数据、面包屑和文件默认打开/预览/源码/下载 URL。
- `GET /view/{path}`：按文件 MIME 类型内联返回，供浏览器直接渲染 HTML、SVG、图片、PDF、音视频等。
- `GET /code/{path}`：带行号、语法高亮和大文件分页的代码/文本查看器。
- `GET /xlsx/{path}`：电子表格查看器（专用于 `.xlsx`）。
  - `sheet`：指定 Sheet 名称或索引。
  - `row_start` / `row_limit`：分页起始行与每页行数（默认 `0` / `500`，`-1` 为全部）。
  - `reload`：设为 `true` 强制刷新缓存。
- `GET /tsv/{path}`：Tabulator 表格查看器（访问 `.xlsx` 默认 307 重定向至 `/xlsx/{path}`，传 `mode=tsv` 可显式打开 Tabulator 视图）。
  - `start` / `length`：批次起始行与加载行数，默认 `0` / `1000`。
  - `key` / `value`：按列名和精确值筛选。
  - `q`：全文件服务端关键词搜索（大小写不敏感）。
  - `sheet`：查看 `.xlsx` 时指定 Sheet 名称。
  - `mode`：传 `tsv` 时对 `.xlsx` 跳过重定向直接进入 Tabulator 视图。
  - `names`：以逗号分隔的自定义列名。
  - `header`：是否将首行作为表头。
  - `delim`：字段分隔符，默认 `\t`；CSV 可传 `delim=,`。
  - `json_cols` / `json_link_cols` / `image_cols` / `hide_cols`：显式指定 JSON、图片或默认隐藏列。
- `GET /md/{path}`：渲染 Markdown 文件。
- `GET /md/{path}?download=1`：下载包含交互能力的 HTML。
- `GET /txt/{path}`：以纯文本查看文件。

### 下载和导出

- `GET /download/{path}`：以附件形式（`Content-Disposition: attachment`）下载原始文件。
- `GET /excel/{path}`：将表格文件转换为 Excel 后下载。

### 工具接口

- `GET /api/tsv/key/{path}`：获取指定列的高频唯一值（默认最多返回 300 条）。
- `GET /api/tsv/stats/{path}`：获取指定列的非空率、唯一值、Top N 频次分布与数值分位数统计。
- `GET /api/xlsx/meta/{path}`：获取 `.xlsx` 工作簿元信息与 Sheet 列表。
- `GET /api/xlsx/sheet/{path}`：获取 `.xlsx` 指定 Sheet 的分页单元格、样式、图表与浮动图元数据。
- `GET /api/xlsx/image/{path}`：按图片 ID 读取提取出的浮动图或 `DISPIMG` 单元格图。
- `GET /json_viewer`：打开独立的 JSON 格式化查看页面。

## 架构

- 后端：Python、FastAPI、Pandas、OpenPyXL、Aiofiles。
- 模板：Jinja2 和原生 HTML。
- 表格与图表交互：Tabulator、Chart.js。
- Markdown：Python-Markdown、代码高亮、Mermaid、column-resizer。
- 缓存：使用 `cachetools` 按文件路径及 `(mtime, size)` 缓存已读取的数据，文件更新自动失效。

## 注意事项

- 文件路径相对于服务进程的当前工作目录。
- Markdown HTML 和表格查看器使用 CDN 加载 Mermaid、column-resizer、Tabulator、代码高亮和样式；离线环境下这些外部资源可能无法加载。
- 当前大文件读取仍会将 DataFrame 加载到内存，超大文件建议关注进程内存使用。

## 待办事项

- [ ] 流式读取超大文件，降低内存占用。
- [ ] 支持简单的文本文件在线编辑。
- [ ] 提供 Docker 镜像。
