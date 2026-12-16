from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fserver


class RuntimePortTests(unittest.TestCase):
    def test_select_available_port_skips_occupied_ports(self):
        with patch.object(fserver, "_is_port_available", side_effect=lambda _h, p: p >= 8115):
            self.assertEqual(fserver.select_available_port(start=8113, end=8120), 8115)

    def test_select_available_port_raises_when_preferred_occupied(self):
        with patch.object(fserver, "_is_port_available", return_value=False):
            with self.assertRaises(RuntimeError):
                fserver.select_available_port(preferred_port=8115)

    def test_parse_port_from_argv_variants(self):
        self.assertEqual(fserver._parse_port_from_argv(["fserver.py", "--port", "8115"]), 8115)
        self.assertEqual(fserver._parse_port_from_argv(["uvicorn", "--port=8116"]), 8116)
        self.assertEqual(fserver._parse_port_from_argv(["prog", "-p", "8117"]), 8117)
        self.assertEqual(fserver._parse_port_from_argv(["prog", "-p=8118"]), 8118)
        self.assertIsNone(fserver._parse_port_from_argv(["prog", "--port", "0"]))

    def test_write_and_cleanup_runtime_state_respects_owner_pid(self):
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"XDG_STATE_HOME": td}, clear=False):
                path = fserver._write_runtime_state(8114, pid=12345)
                self.assertEqual(path.read_text(encoding="utf-8"), "port=8114\npid=12345\n")

                # Different PID must NOT unlink the state file
                fserver._cleanup_runtime_state(pid=99999)
                self.assertTrue(path.exists())

                # Matching PID unlinks it
                fserver._cleanup_runtime_state(pid=12345)
                self.assertFalse(path.exists())

    def test_lifespan_writes_and_cleans_runtime_state(self):
        async def run_lifespan():
            async with fserver._lifespan(fserver.app):
                state_file = fserver.runtime_state_path()
                self.assertTrue(state_file.is_file())
                self.assertEqual(
                    state_file.read_text(encoding="utf-8"),
                    f"port=8116\npid={os.getpid()}\n",
                )
            self.assertFalse(fserver.runtime_state_path().exists())

        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"XDG_STATE_HOME": td, "FSERVER_PORT": "8116"}, clear=False):
                asyncio.run(run_lifespan())


if __name__ == "__main__":
    unittest.main()
