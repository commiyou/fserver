"""XLSX workbook parser, cache, and slice helpers for the /xlsx viewer."""

from __future__ import annotations

import datetime
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import openpyxl
from cachetools import TTLCache
from openpyxl.utils import get_column_letter, range_boundaries

_WORKBOOK_CACHE: TTLCache[tuple[str, int, int], dict[str, Any]] = TTLCache(
    maxsize=20,
    ttl=3600 * 12,
)

_EMU_PER_PIXEL = 9525.0


def _color_to_hex(color_obj: Any) -> str | None:
    if not color_obj:
        return None
    ctype = getattr(color_obj, "type", None)
    if ctype == "rgb":
        rgb = getattr(color_obj, "rgb", None)
        if isinstance(rgb, str):
            if len(rgb) == 8 and rgb != "00000000":
                return "#" + rgb[2:]
            if len(rgb) == 6:
                return "#" + rgb
    return None


def _format_cell_value(val: Any, number_format: str | None) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "TRUE" if val else "FALSE"
    if isinstance(val, datetime.datetime):
        if val.hour == 0 and val.minute == 0 and val.second == 0:
            return val.strftime("%Y-%m-%d")
        return val.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(val, datetime.date):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, (int, float)):
        nf = number_format or ""
        if "%" in nf:
            decimals = 1
            m = re.search(r"0\.(0+)%", nf)
            if m:
                decimals = len(m.group(1))
            elif "0%" in nf:
                decimals = 0
            return f"{val * 100:.{decimals}f}%"
        if isinstance(val, float):
            if val.is_integer():
                return str(int(val))
            m = re.search(r"0\.(0+)", nf)
            if m:
                return f"{val:.{len(m.group(1))}f}"
            return f"{val:.4f}".rstrip("0").rstrip(".")
        return str(val)
    return str(val)


def _resolve_ref(wb: openpyxl.Workbook, ref: str | None) -> list[Any]:
    if not ref:
        return []
    m = re.match(r"^(?:'([^']+)'|([^'!]+))!(.+)$", ref.strip())
    if not m:
        return []
    sheet_name = m.group(1) or m.group(2)
    cell_range = m.group(3).replace("$", "")
    if sheet_name not in wb.sheetnames:
        return []
    ws = wb[sheet_name]
    if ":" in cell_range:
        min_col, min_row, max_col, max_row = range_boundaries(cell_range)
        out: list[Any] = []
        for r in range(min_row, max_row + 1):
            for c in range(min_col, max_col + 1):
                out.append(ws.cell(r, c).value)
        return out
    return [ws[cell_range].value]


def _extract_chart_title(wb: openpyxl.Workbook, ch: Any) -> str:
    title_obj = getattr(ch, "title", None)
    tx = getattr(title_obj, "tx", None) if title_obj else None
    if not tx:
        return ""
    rich = getattr(tx, "rich", None)
    if rich and getattr(rich, "p", None):
        parts = [
            r.t
            for p in rich.p
            for r in getattr(p, "r", [])
            if getattr(r, "t", None)
        ]
        if parts:
            return "".join(parts)
    str_ref = getattr(tx, "strRef", None)
    if str_ref and getattr(str_ref, "f", None):
        vals = _resolve_ref(wb, str_ref.f)
        if vals and vals[0] is not None:
            return str(vals[0])
    return ""


def _extract_axis_values(wb: openpyxl.Workbook, ax: Any) -> list[str]:
    if not ax:
        return []
    for attr in ("strRef", "numRef"):
        ref_obj = getattr(ax, attr, None)
        if ref_obj and getattr(ref_obj, "f", None):
            return [str(x) if x is not None else "" for x in _resolve_ref(wb, ref_obj.f)]
    for attr in ("strLit", "numLit"):
        lit = getattr(ax, attr, None)
        if lit and getattr(lit, "pt", None):
            return [str(pt.v) if pt.v is not None else "" for pt in lit.pt]
    return []


def _extract_series_values(wb: openpyxl.Workbook, val_obj: Any) -> list[float]:
    if not val_obj:
        return []
    num_ref = getattr(val_obj, "numRef", None)
    if num_ref and getattr(num_ref, "f", None):
        raw_vals = _resolve_ref(wb, num_ref.f)
        return [float(v) if isinstance(v, (int, float)) else 0.0 for v in raw_vals]
    num_lit = getattr(val_obj, "numLit", None)
    if num_lit and getattr(num_lit, "pt", None):
        out: list[float] = []
        for pt in num_lit.pt:
            try:
                out.append(float(pt.v))
            except (TypeError, ValueError):
                out.append(0.0)
        return out
    return []


def _extract_charts(wb: openpyxl.Workbook, ws: Any) -> list[dict[str, Any]]:
    charts_out: list[dict[str, Any]] = []
    for idx, ch in enumerate(getattr(ws, "_charts", [])):
        cls_name = type(ch).__name__
        chart_kind = "bar"
        horizontal = False
        if "Line" in cls_name:
            chart_kind = "line"
        elif "Pie" in cls_name or "Doughnut" in cls_name:
            chart_kind = "pie"
        elif "Area" in cls_name:
            chart_kind = "line"
        elif "Bar" in cls_name:
            chart_kind = "bar"
            horizontal = getattr(ch, "barDir", "col") == "bar"

        title = _extract_chart_title(wb, ch) or f"图表 {idx + 1}"
        categories: list[str] = []
        series_list: list[dict[str, Any]] = []
        is_percent = False

        for s_idx, s in enumerate(getattr(ch, "series", [])):
            if not categories:
                categories = _extract_axis_values(wb, getattr(s, "cat", None))
            tx_label = f"Series {s_idx + 1}"
            tx = getattr(s, "tx", None)
            if tx:
                if getattr(tx, "v", None):
                    tx_label = str(tx.v)
                elif getattr(tx, "strRef", None) and getattr(tx.strRef, "f", None):
                    vals = _resolve_ref(wb, tx.strRef.f)
                    if vals and vals[0] is not None:
                        tx_label = str(vals[0])
            num_vals = _extract_series_values(wb, getattr(s, "val", None))
            if num_vals and max(num_vals) <= 1.05 and min(num_vals) >= 0 and any(0 < v < 1 for v in num_vals):
                is_percent = True
            series_list.append({"name": tx_label, "values": num_vals})

        if not categories and series_list:
            categories = [f"项 {i + 1}" for i in range(len(series_list[0]["values"]))]

        charts_out.append(
            {
                "id": f"chart_{idx}",
                "type": chart_kind,
                "horizontal": horizontal,
                "sourceType": cls_name,
                "title": title,
                "categories": categories,
                "series": series_list,
                "isPercent": is_percent,
            }
        )
    return charts_out


def _extract_dispimg_map(xlsx_path: Path) -> dict[str, tuple[str, bytes]]:
    """Extract WPS / Excel DISPIMG embedded cell images from xl/cellimages.xml."""
    mapping: dict[str, tuple[str, bytes]] = {}
    try:
        with zipfile.ZipFile(xlsx_path) as zf:
            names = set(zf.namelist())
            if "xl/cellimages.xml" not in names or "xl/_rels/cellimages.xml.rels" not in names:
                return mapping

            rels_root = ET.fromstring(zf.read("xl/_rels/cellimages.xml.rels"))
            rid_to_target: dict[str, str] = {}
            for rel in rels_root:
                rid = rel.attrib.get("Id")
                target = rel.attrib.get("Target", "")
                if rid and target:
                    norm = target if target.startswith("xl/") else f"xl/{target.lstrip('/')}"
                    rid_to_target[rid] = norm

            ci_root = ET.fromstring(zf.read("xl/cellimages.xml"))
            for elem in ci_root.iter():
                if not elem.tag.endswith("cellImage"):
                    continue
                img_id = None
                rid = None
                for sub in elem.iter():
                    if sub.tag.endswith("cNvPr") and sub.attrib.get("name"):
                        img_id = sub.attrib.get("name")
                    for attr_k, attr_v in sub.attrib.items():
                        if attr_k.endswith("embed"):
                            rid = attr_v
                if img_id and rid and rid in rid_to_target and rid_to_target[rid] in names:
                    target = rid_to_target[rid]
                    ext = Path(target).suffix.lower().lstrip(".")
                    mime = f"image/{'jpeg' if ext == 'jpg' else (ext or 'png')}"
                    mapping[img_id] = (mime, zf.read(target))
    except Exception:
        return mapping
    return mapping


def _extract_floating_images(
    ws: Any,
    sheet_idx: int,
    images_store: dict[str, tuple[str, bytes]],
) -> list[dict[str, Any]]:
    floating_imgs: list[dict[str, Any]] = []
    for img_idx, img in enumerate(getattr(ws, "_images", [])):
        img_id = f"float_{sheet_idx}_{img_idx}"
        try:
            raw = img._data()
            fmt = (getattr(img, "format", None) or "png").lower()
            mime = f"image/{'jpeg' if fmt == 'jpg' else fmt}"
            images_store[img_id] = (mime, raw)

            anchor = getattr(img, "anchor", None)
            from_marker = getattr(anchor, "_from", None)
            row_a = int(getattr(from_marker, "row", 0) or 0) if from_marker else 0
            col_a = int(getattr(from_marker, "col", 0) or 0) if from_marker else 0
            row_off_px = round(int(getattr(from_marker, "rowOff", 0) or 0) / _EMU_PER_PIXEL) if from_marker else 0
            col_off_px = round(int(getattr(from_marker, "colOff", 0) or 0) / _EMU_PER_PIXEL) if from_marker else 0

            width = getattr(img, "width", None)
            height = getattr(img, "height", None)
            ext = getattr(anchor, "ext", None)
            if not width and ext and getattr(ext, "cx", None):
                width = round(ext.cx / _EMU_PER_PIXEL)
            if not height and ext and getattr(ext, "cy", None):
                height = round(ext.cy / _EMU_PER_PIXEL)

            floating_imgs.append(
                {
                    "id": img_id,
                    "row": row_a,
                    "col": col_a,
                    "rowOff": row_off_px,
                    "colOff": col_off_px,
                    "width": int(width) if width else 220,
                    "height": int(height) if height else 160,
                }
            )
        except Exception:
            continue
    return floating_imgs


def _cache_key(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    return (str(path.resolve()), stat.st_mtime_ns, stat.st_size)


def load_xlsx_workbook(file_path: str | Path, *, reload: bool = False) -> dict[str, Any]:
    """Load and parse an .xlsx workbook with caching."""
    path = Path(file_path)
    key = _cache_key(path)
    if reload and key in _WORKBOOK_CACHE:
        del _WORKBOOK_CACHE[key]
    if key in _WORKBOOK_CACHE:
        return _WORKBOOK_CACHE[key]

    wb = openpyxl.load_workbook(path, data_only=True)
    dispimg_map = _extract_dispimg_map(path)
    wb_formulas = openpyxl.load_workbook(path, data_only=False) if dispimg_map else None
    images_store: dict[str, tuple[str, bytes]] = dict(dispimg_map)

    sheets: list[dict[str, Any]] = []
    for s_idx, name in enumerate(wb.sheetnames):
        ws = wb[name]
        ws_formula = wb_formulas[name] if wb_formulas is not None else None
        max_row = ws.max_row or 0
        max_col = ws.max_column or 0

        merges: list[dict[str, int]] = []
        skip_cells: set[tuple[int, int]] = set()
        merge_spans: dict[tuple[int, int], tuple[int, int]] = {}
        for mrange in ws.merged_cells.ranges:
            r1, c1, r2, c2 = mrange.min_row, mrange.min_col, mrange.max_row, mrange.max_col
            merges.append(
                {
                    "startRow": r1 - 1,
                    "startCol": c1 - 1,
                    "endRow": r2 - 1,
                    "endCol": c2 - 1,
                }
            )
            merge_spans[(r1, c1)] = (r2 - r1 + 1, c2 - c1 + 1)
            for rr in range(r1, r2 + 1):
                for cc in range(c1, c2 + 1):
                    if (rr, cc) != (r1, c1):
                        skip_cells.add((rr, cc))

        col_widths: dict[int, int] = {}
        for c in range(1, max_col + 1):
            letter = get_column_letter(c)
            dim = ws.column_dimensions.get(letter)
            w = getattr(dim, "width", None)
            col_widths[c - 1] = round(max(64, min(420, (w * 7.8) if w else 110)))

        row_heights: dict[int, int] = {}
        for r in range(1, max_row + 1):
            dim = ws.row_dimensions.get(r)
            h = getattr(dim, "height", None)
            if h:
                row_heights[r - 1] = round(max(22, min(260, h * 1.33)))

        freeze_row, freeze_col = 0, 0
        if ws.freeze_panes:
            try:
                cell_ref = ws[ws.freeze_panes]
                freeze_row = cell_ref.row - 1
                freeze_col = cell_ref.column - 1
            except Exception:
                pass

        floating_imgs = _extract_floating_images(ws, s_idx, images_store)
        charts = _extract_charts(wb, ws)
        cell_img_count = 0

        rows_cells: list[list[dict[str, Any] | None]] = []
        for r in range(1, max_row + 1):
            row_items: list[dict[str, Any] | None] = []
            for c in range(1, max_col + 1):
                if (r, c) in skip_cells:
                    row_items.append(None)
                    continue
                cell = ws.cell(r, c)
                raw_val = cell.value
                disp_id = None
                if dispimg_map:
                    formula_val = ws_formula.cell(r, c).value if ws_formula is not None else raw_val
                    for candidate in (formula_val, raw_val):
                        if isinstance(candidate, str):
                            dm = re.search(r'DISPIMG\("([^"]+)"', candidate)
                            if dm and dm.group(1) in images_store:
                                disp_id = dm.group(1)
                                cell_img_count += 1
                                break

                text = _format_cell_value(raw_val, cell.number_format)
                bg = None
                if cell.fill and getattr(cell.fill, "fill_type", None) == "solid":
                    bg = _color_to_hex(cell.fill.fgColor) or _color_to_hex(cell.fill.start_color)
                fg = _color_to_hex(cell.font.color) if cell.font else None
                bold = bool(cell.font and cell.font.bold)
                italic = bool(cell.font and cell.font.italic)
                font_size = cell.font.size if (cell.font and cell.font.size) else None
                h_align = cell.alignment.horizontal if cell.alignment else None
                v_align = cell.alignment.vertical if cell.alignment else None
                wrap = bool(cell.alignment and cell.alignment.wrap_text)
                link = cell.hyperlink.target if (cell.hyperlink and cell.hyperlink.target) else None
                rs, cs = merge_spans.get((r, c), (1, 1))

                item: dict[str, Any] = {"v": text}
                if rs > 1:
                    item["rs"] = rs
                if cs > 1:
                    item["cs"] = cs
                if bg:
                    item["bg"] = bg
                if fg:
                    item["fg"] = fg
                if bold:
                    item["b"] = 1
                if italic:
                    item["i"] = 1
                if font_size and font_size != 11:
                    item["fs"] = font_size
                if h_align:
                    item["ha"] = h_align
                if v_align:
                    item["va"] = v_align
                if wrap:
                    item["w"] = 1
                if link:
                    item["hl"] = link
                if disp_id:
                    item["img"] = disp_id
                row_items.append(item)
            rows_cells.append(row_items)

        sheets.append(
            {
                "index": s_idx,
                "name": name,
                "hidden": getattr(ws, "sheet_state", "visible") != "visible",
                "maxRow": max_row,
                "maxCol": max_col,
                "freezeRow": freeze_row,
                "freezeCol": freeze_col,
                "merges": merges,
                "colWidths": col_widths,
                "rowHeights": row_heights,
                "rows": rows_cells,
                "charts": charts,
                "floatingImages": floating_imgs,
                "imageCount": len(floating_imgs) + cell_img_count,
                "chartCount": len(charts),
            }
        )

    wb.close()
    if wb_formulas is not None:
        wb_formulas.close()
    parsed = {
        "fileName": path.name,
        "filePath": str(path),
        "sheets": sheets,
        "images": images_store,
    }
    _WORKBOOK_CACHE[key] = parsed
    return parsed


def get_workbook_meta(parsed: dict[str, Any]) -> dict[str, Any]:
    return {
        "fileName": parsed["fileName"],
        "sheets": [
            {
                "index": s["index"],
                "name": s["name"],
                "hidden": s["hidden"],
                "maxRow": s["maxRow"],
                "maxCol": s["maxCol"],
                "chartCount": s["chartCount"],
                "imageCount": s["imageCount"],
            }
            for s in parsed["sheets"]
        ],
    }


def resolve_sheet(parsed: dict[str, Any], sheet: str | None) -> dict[str, Any]:
    sheets = parsed["sheets"]
    if not sheets:
        raise ValueError("Workbook has no sheets")
    if not sheet:
        return sheets[0]
    for s in sheets:
        if s["name"] == sheet:
            return s
    try:
        idx = int(sheet)
        if 0 <= idx < len(sheets):
            return sheets[idx]
    except ValueError:
        pass
    raise KeyError(f"Sheet not found: {sheet}")


def slice_sheet_data(
    sheet_data: dict[str, Any],
    *,
    row_start: int = 0,
    row_limit: int = 500,
) -> dict[str, Any]:
    """Return a page slice of a parsed sheet, clipping cross-page merged cells cleanly."""
    total_rows = sheet_data["maxRow"]
    start = max(0, min(row_start, total_rows))
    if row_limit <= 0:
        end = total_rows
    else:
        end = min(total_rows, start + row_limit)

    raw_rows = sheet_data["rows"]
    page_rows: list[list[dict[str, Any] | None]] = [
        [dict(cell) if cell is not None else None for cell in raw_rows[r]]
        for r in range(start, end)
    ]

    # Fix merged cells crossing the top or bottom page boundary.
    for m in sheet_data["merges"]:
        r1, c1, r2, c2 = m["startRow"], m["startCol"], m["endRow"], m["endCol"]
        if r2 < start or r1 >= end:
            continue
        clipped_r1 = max(r1, start)
        clipped_r2 = min(r2, end - 1)
        new_rs = clipped_r2 - clipped_r1 + 1
        new_cs = c2 - c1 + 1
        origin_cell = raw_rows[r1][c1]
        if origin_cell is None:
            continue
        local_r = clipped_r1 - start
        clipped_cell = dict(origin_cell)
        if new_rs > 1:
            clipped_cell["rs"] = new_rs
        else:
            clipped_cell.pop("rs", None)
        if new_cs > 1:
            clipped_cell["cs"] = new_cs
        else:
            clipped_cell.pop("cs", None)
        page_rows[local_r][c1] = clipped_cell

    page_row_heights = {
        str(r): sheet_data["rowHeights"][r]
        for r in range(start, end)
        if r in sheet_data["rowHeights"]
    }
    page_floating = [
        img
        for img in sheet_data["floatingImages"]
        if start <= img["row"] < end
    ]

    return {
        "index": sheet_data["index"],
        "name": sheet_data["name"],
        "maxRow": total_rows,
        "maxCol": sheet_data["maxCol"],
        "rowStart": start,
        "rowEnd": end,
        "rowLimit": row_limit,
        "freezeRow": sheet_data["freezeRow"] if start == 0 else 0,
        "freezeCol": sheet_data["freezeCol"],
        "colWidths": {str(k): v for k, v in sheet_data["colWidths"].items()},
        "rowHeights": page_row_heights,
        "rows": page_rows,
        "charts": sheet_data["charts"],
        "floatingImages": page_floating,
        "allFloatingCount": len(sheet_data["floatingImages"]),
    }
