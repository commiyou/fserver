import asyncio
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Font, PatternFill
from starlette.requests import Request

import fserver
import xlsx_viewer

_TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_request(path: str, query: str = "") -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "path": path,
            "raw_path": path.encode(),
            "headers": [],
            "query_string": query.encode(),
            "scheme": "http",
            "server": ("testserver", 80),
            "client": ("testclient", 1),
        }
    )


def _create_rich_workbook(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws1 = wb.active
    ws1.title = "Overview"
    ws1["A1"] = "Report Title"
    ws1["A1"].font = Font(bold=True, color="FFFFFF", size=14)
    ws1["A1"].fill = PatternFill(fill_type="solid", fgColor="1F4E79")
    ws1.merge_cells("A1:C1")

    ws1["A2"] = "Metric"
    ws1["B2"] = "V1"
    ws1["C2"] = "V2"
    ws1["A3"] = "Coverage"
    ws1["B3"] = 0.75
    ws1["B3"].number_format = "0.0%"
    ws1["C3"] = 0.90
    ws1["C3"].number_format = "0.0%"
    ws1["A4"] = "Precision"
    ws1["B4"] = 0.60
    ws1["C4"] = 0.85

    chart = BarChart()
    chart.title = "Quality Comparison"
    data = Reference(ws1, min_col=2, max_col=3, min_row=2, max_row=4)
    cats = Reference(ws1, min_col=1, min_row=3, max_row=4)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(cats)
    ws1.add_chart(chart, "A6")

    ws2 = wb.create_sheet("Details")
    ws2.freeze_panes = "B2"
    ws2["A1"] = "ID"
    ws2["B1"] = "Link"
    ws2["C1"] = "Group"
    ws2["A2"] = 1
    ws2["B2"] = "Open"
    ws2["B2"].hyperlink = "https://example.com/item/1"
    ws2["C2"] = "MergedBlock"
    ws2["A3"] = 2
    ws2["B3"] = "Second"
    ws2["A4"] = 3
    ws2["B4"] = "Third"
    ws2.merge_cells("C2:C4")

    wb.save(path)


def _inject_dispimg(xlsx_path: Path, cell_img_id: str) -> None:
    """Append minimal WPS cellimages XML + media entry into an existing xlsx."""
    with zipfile.ZipFile(xlsx_path, "a") as zf:
        zf.writestr("xl/media/disp_test.png", _TINY_PNG)
        zf.writestr(
            "xl/_rels/cellimages.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/disp_test.png"/>'
            "</Relationships>",
        )
        zf.writestr(
            "xl/cellimages.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<etc:cellImages xmlns:etc="http://www.wps.cn/officeDocument/2017/etCustomData" '
            'xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
            'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            "<etc:cellImage><xdr:pic><xdr:nvPicPr>"
            f'<xdr:cNvPr id="1" name="{cell_img_id}"/>'
            '</xdr:nvPicPr><xdr:blipFill><a:blip r:embed="rId1"/></xdr:blipFill>'
            "</xdr:pic></etc:cellImage></etc:cellImages>",
        )


class XlsxViewerTests(unittest.TestCase):
    def test_xlsx_routes_metadata_charts_and_pagination(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            wb_path = Path(temp_dir) / "report.xlsx"
            _create_rich_workbook(wb_path)

            xlsx_url = fserver._route_url("/xlsx", wb_path)
            page_resp = asyncio.run(
                fserver.read_xlsx(_make_request(xlsx_url), str(wb_path))
            )
            self.assertEqual(page_resp.template.name, "xlsx.html")

            meta_resp = asyncio.run(fserver.api_xlsx_meta(str(wb_path)))
            meta = json.loads(meta_resp.body)
            self.assertEqual([s["name"] for s in meta["sheets"]], ["Overview", "Details"])
            self.assertEqual(meta["sheets"][0]["chartCount"], 1)

            sheet1_resp = asyncio.run(
                fserver.api_xlsx_sheet(str(wb_path), sheet="Overview")
            )
            sheet1 = json.loads(sheet1_resp.body)
            self.assertEqual(sheet1["rows"][0][0]["v"], "Report Title")
            self.assertEqual(sheet1["rows"][0][0]["cs"], 3)
            self.assertEqual(sheet1["rows"][0][0]["bg"], "#1F4E79")
            self.assertEqual(sheet1["rows"][2][1]["v"], "75.0%")
            self.assertEqual(len(sheet1["charts"]), 1)
            self.assertEqual(sheet1["charts"][0]["title"], "Quality Comparison")
            self.assertEqual(sheet1["charts"][0]["categories"], ["Coverage", "Precision"])
            self.assertTrue(sheet1["charts"][0]["isPercent"])

            # Pagination clips cross-page merged cell C2:C4 cleanly.
            page2_resp = asyncio.run(
                fserver.api_xlsx_sheet(
                    str(wb_path), sheet="Details", row_start=2, row_limit=2
                )
            )
            page2 = json.loads(page2_resp.body)
            self.assertEqual(page2["rowStart"], 2)
            self.assertEqual(page2["rowEnd"], 4)
            self.assertEqual(page2["rows"][0][2]["v"], "MergedBlock")
            self.assertEqual(page2["rows"][0][2]["rs"], 2)

            # Hyperlink preserved on Details row 2 col 2 (index 1, 1).
            details_resp = asyncio.run(
                fserver.api_xlsx_sheet(str(wb_path), sheet="Details")
            )
            details = json.loads(details_resp.body)
            self.assertEqual(details["freezeRow"], 1)
            self.assertEqual(details["freezeCol"], 1)
            self.assertEqual(
                details["rows"][1][1]["hl"], "https://example.com/item/1"
            )

    def test_dispimg_cell_image_extraction_and_image_endpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            wb_path = Path(temp_dir) / "images.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Pics"
            ws["A1"] = "Item"
            ws["B1"] = "Photo"
            ws["A2"] = "Phone"
            ws["B2"] = '=_xlfn.DISPIMG("ID_TEST_IMG_1",1)'
            wb.save(wb_path)
            _inject_dispimg(wb_path, "ID_TEST_IMG_1")

            sheet_resp = asyncio.run(
                fserver.api_xlsx_sheet(str(wb_path), sheet="Pics", reload=True)
            )
            sheet = json.loads(sheet_resp.body)
            self.assertEqual(sheet["rows"][1][1]["img"], "ID_TEST_IMG_1")

            img_resp = asyncio.run(
                fserver.api_xlsx_image(str(wb_path), id="ID_TEST_IMG_1")
            )
            self.assertEqual(img_resp.media_type, "image/png")
            self.assertEqual(img_resp.body, _TINY_PNG)

    def test_tsv_route_redirects_xlsx_to_xlsx_viewer_by_default(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            wb_path = Path(temp_dir) / "multi.xlsx"
            _create_rich_workbook(wb_path)

            tsv_url = fserver._route_url("/tsv", wb_path)
            redirect_resp = asyncio.run(
                fserver.read_tsv(
                    _make_request(tsv_url, "sheet=Details&reload=true"),
                    str(wb_path),
                    sheet="Details",
                    reload=True,
                )
            )
            self.assertEqual(redirect_resp.status_code, 307)
            self.assertEqual(
                redirect_resp.headers["location"],
                f"{fserver._route_url('/xlsx', wb_path)}?sheet=Details&reload=true",
            )

    def test_tsv_route_supports_mode_tsv_and_sheet_parameter_for_xlsx(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            wb_path = Path(temp_dir) / "multi.xlsx"
            _create_rich_workbook(wb_path)

            tsv_url = fserver._route_url("/tsv", wb_path)
            tsv_resp = asyncio.run(
                fserver.read_tsv(
                    _make_request(tsv_url, "mode=tsv&sheet=Details"),
                    str(wb_path),
                    sheet="Details",
                    mode="tsv",
                )
            )
            self.assertEqual(tsv_resp.template.name, "tsv.html")
            self.assertEqual(tsv_resp.context["columns"], ["ID", "Link", "Group"])
            self.assertTrue(tsv_resp.context["is_xlsx"])
            self.assertIn("sheet=Details", tsv_resp.context["xlsx_url"])

            api_resp = asyncio.run(
                fserver.api_tsv(
                    _make_request("/api/tsv/" + str(wb_path), "sheet=Details"),
                    str(wb_path),
                    sheet="Details",
                )
            )
            payload = json.loads(api_resp.body)
            self.assertEqual(payload["recordsTotal"], 3)
            self.assertEqual(payload["data"][0]["Link"], "Open")


if __name__ == "__main__":
    unittest.main()
