"""Tests for weightreckon claim 4 — repo hygiene (directory audit)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from weightreckon.hygiene import audit_directory  # noqa: E402
from weightreckon.cli import main as cli_main  # noqa: E402


class HygieneTests(unittest.TestCase):
    def test_clean_directory_no_findings(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "model.safetensors").write_bytes(b"\x00" * 64)
            Path(td, "config.json").write_text("{}")
            rep = audit_directory(td)
            self.assertEqual(rep["hygiene_findings"], [])
            self.assertFalse(rep["structural_anomalies_present"])
            self.assertEqual(cli_main([td]), 0)

    def test_unexpected_and_pickle_and_executable(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "model.safetensors").write_bytes(b"\x00" * 64)
            Path(td, "notes.exe").write_bytes(b"MZ")
            Path(td, "weights.pt").write_bytes(b"\x80\x04x")
            data = Path(td, "data.safetensors")
            data.write_bytes(b"\x00" * 16)
            os.chmod(data, 0o755)
            rep = audit_directory(td)
            kinds = {(f["kind"], f["path"]) for f in rep["hygiene_findings"]}
            self.assertIn(("unexpected_file", "notes.exe"), kinds)
            self.assertIn(("pickle_format_file", "weights.pt"), kinds)
            self.assertIn(("executable_data_file", "data.safetensors"), kinds)
            self.assertTrue(rep["structural_anomalies_present"])
            self.assertEqual(cli_main([td]), 1)

    def test_lfs_pointer_unresolved(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "model.safetensors").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
                "oid sha256:abc123\nsize 988097824\n")
            rep = audit_directory(td)
            hit = next(f for f in rep["hygiene_findings"]
                       if f["kind"] == "lfs_pointer_unresolved")
            self.assertEqual(hit["declared_size"], 988097824)
            self.assertEqual(hit["oid"], "sha256:abc123")

    def test_oversized_nonweight_blob(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "model.safetensors").write_bytes(b"\x00" * 64)
            big = Path(td, "dump.bin.bak")
            with big.open("wb") as fh:
                fh.truncate(10 * 1024 * 1024 + 1)
            rep = audit_directory(td)
            self.assertTrue(any(f["kind"] == "oversized_nonweight_blob"
                                for f in rep["hygiene_findings"]))


if __name__ == "__main__":
    unittest.main()
