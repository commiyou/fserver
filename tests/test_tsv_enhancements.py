import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path

from starlette.requests import Request

import fserver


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


class TsvEnhancementTests(unittest.TestCase):
    def test_cache_invalidates_when_file_changes_on_disk(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tsv_path = Path(temp_dir) / "data.tsv"
            tsv_path.write_text("id\tname\n1\talpha\n", encoding="utf-8")

            resp1 = asyncio.run(
                fserver.api_tsv(_make_request(f"/api/tsv/{tsv_path}"), str(tsv_path))
            )
            data1 = json.loads(resp1.body)
            self.assertEqual(data1["data"][0]["name"], "alpha")

            # Overwrite with different content and advance mtime to guarantee cache key change.
            tsv_path.write_text("id\tname\n1\tbeta\n2\tgamma\n", encoding="utf-8")
            st = tsv_path.stat()
            os.utime(tsv_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

            resp2 = asyncio.run(
                fserver.api_tsv(_make_request(f"/api/tsv/{tsv_path}"), str(tsv_path))
            )
            data2 = json.loads(resp2.body)
            self.assertEqual(data2["recordsTotal"], 2)
            self.assertEqual(data2["data"][0]["name"], "beta")

    def test_long_ids_and_leading_zeros_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tsv_path = Path(temp_dir) / "ids.tsv"
            tsv_path.write_text(
                "bmid\tcode\tscore\n1234567890123456789\t00123\t0.95\n9876543210987654321\t00007\t\n",
                encoding="utf-8",
            )

            resp = asyncio.run(
                fserver.api_tsv(_make_request(f"/api/tsv/{tsv_path}"), str(tsv_path))
            )
            rows = json.loads(resp.body)["data"]
            self.assertEqual(rows[0]["bmid"], "1234567890123456789")
            self.assertEqual(rows[0]["code"], "00123")
            self.assertEqual(rows[1]["bmid"], "9876543210987654321")
            self.assertEqual(rows[1]["code"], "00007")
            self.assertEqual(rows[1]["score"], "")

    def test_api_tsv_key_caps_high_cardinality_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tsv_path = Path(temp_dir) / "many.tsv"
            lines = ["k\tv"] + [f"val_{i}\t{i}" for i in range(450)]
            tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            resp = asyncio.run(
                fserver.api_tsv_key(
                    _make_request(f"/api/tsv/key/{tsv_path}", "key=k"),
                    str(tsv_path),
                    key="k",
                )
            )
            keys = json.loads(resp.body)
            self.assertEqual(len(keys), 300)

    def test_server_side_search_and_batch_pagination(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tsv_path = Path(temp_dir) / "search.tsv"
            tsv_path.write_text(
                "id\ttitle\n"
                "1\tApple [Pro]\n"
                "2\tHuawei Mate\n"
                "3\tapple [pro] max\n"
                "4\tXiaomi\n",
                encoding="utf-8",
            )

            resp = asyncio.run(
                fserver.api_tsv(
                    _make_request(f"/api/tsv/{tsv_path}", "q=[pro]&start=1&length=1"),
                    str(tsv_path),
                    start=1,
                    length=1,
                    q="[pro]",
                )
            )
            payload = json.loads(resp.body)
            self.assertEqual(payload["recordsTotal"], 4)
            self.assertEqual(payload["recordsFiltered"], 2)
            self.assertEqual(len(payload["data"]), 1)
            self.assertEqual(payload["data"][0]["id"], "3")

    def test_api_tsv_stats_for_categorical_and_numeric_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            tsv_path = Path(temp_dir) / "stats.tsv"
            tsv_path.write_text(
                "platform\tprice\n"
                "jd\t100\n"
                "jd\t200\n"
                "tb\t300\n"
                "\t400\n"
                "pdd\t500\n",
                encoding="utf-8",
            )

            cat_resp = asyncio.run(fserver.api_tsv_stats(str(tsv_path), col="platform"))
            cat = json.loads(cat_resp.body)
            self.assertEqual(cat["totalRows"], 5)
            self.assertEqual(cat["nonEmptyCount"], 4)
            self.assertEqual(cat["emptyCount"], 1)
            self.assertEqual(cat["uniqueCount"], 3)
            self.assertEqual(cat["topValues"][0]["value"], "jd")
            self.assertEqual(cat["topValues"][0]["count"], 2)
            self.assertIsNone(cat["numeric"])

            num_resp = asyncio.run(fserver.api_tsv_stats(str(tsv_path), col="price"))
            num = json.loads(num_resp.body)
            self.assertIsNotNone(num["numeric"])
            self.assertEqual(num["numeric"]["min"], 100.0)
            self.assertEqual(num["numeric"]["p50"], 300.0)
            self.assertEqual(num["numeric"]["mean"], 300.0)
            self.assertEqual(num["numeric"]["max"], 500.0)

    def test_jsonl_and_json_array_files_load_via_api_tsv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            jsonl_path = root / "records.JSONL"
            jsonl_path.write_text(
                '{"user.id": "101", "name": "alice"}\n{"user.id": "102", "name": "bob"}\n',
                encoding="utf-8",
            )
            json_array_path = root / "records.json"
            json_array_path.write_text(
                '[{"user.id": "201", "name": "carol"}, {"user.id": "202", "name": "dave"}]\n',
                encoding="utf-8",
            )

            resp_jsonl = asyncio.run(
                fserver.api_tsv(_make_request(f"/api/tsv/{jsonl_path}"), str(jsonl_path))
            )
            payload_jsonl = json.loads(resp_jsonl.body)
            self.assertEqual(payload_jsonl["recordsTotal"], 2)
            self.assertEqual(payload_jsonl["data"][0]["user-id"], "101")
            self.assertEqual(payload_jsonl["data"][1]["name"], "bob")

            resp_json = asyncio.run(
                fserver.api_tsv(_make_request(f"/api/tsv/{json_array_path}"), str(json_array_path))
            )
            payload_json = json.loads(resp_json.body)
            self.assertEqual(payload_json["recordsTotal"], 2)
            self.assertEqual(payload_json["data"][0]["user-id"], "201")
            self.assertEqual(payload_json["data"][1]["name"], "dave")


if __name__ == "__main__":
    unittest.main()
