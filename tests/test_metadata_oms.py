"""Tests for weightreckon claim 6 — metadata sanity + OMS presence."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from weightreckon.audit import audit_bytes  # noqa: E402
from weightreckon.hygiene import audit_directory  # noqa: E402
from weightreckon.cli import main as cli_main  # noqa: E402


def build(metadata) -> bytes:
    header = {"a": {"dtype": "F32", "shape": [1],
                    "data_offsets": [0, 4]},
              "__metadata__": metadata}
    hj = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hj)) + hj + b"\x00" * 4


class MetadataTests(unittest.TestCase):
    def test_clean_metadata_no_findings(self):
        rep = audit_bytes(build({"format": "pt"}))
        self.assertEqual(rep["metadata_findings"], [])
        self.assertFalse(rep["structural_anomalies_present"])

    def test_oversized_value_and_total(self):
        rep = audit_bytes(build({"notes": "x" * 5000}))
        kinds = [f["kind"] for f in rep["metadata_findings"]]
        self.assertIn("oversized_metadata_value", kinds)
        rep2 = audit_bytes(build({f"k{i}": "y" * 3000 for i in range(6)}))
        kinds2 = [f["kind"] for f in rep2["metadata_findings"]]
        self.assertIn("oversized_metadata_total", kinds2)
        self.assertTrue(rep2["structural_anomalies_present"])

    def test_non_string_value(self):
        rep = audit_bytes(build({"count": 42}))
        hit = next(f for f in rep["metadata_findings"]
                   if f["kind"] == "non_string_metadata_value")
        self.assertEqual(hit["value_type"], "int")

    def test_control_characters(self):
        rep = audit_bytes(build({"bad": "a\x01b"}))
        self.assertTrue(any(f["kind"] == "metadata_value_control_characters"
                            for f in rep["metadata_findings"]))


class OmsTests(unittest.TestCase):
    def test_absent_recorded_not_a_finding(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "model.safetensors").write_bytes(b"\x00" * 16)
            rep = audit_directory(td)
            self.assertFalse(rep["oms"]["present"])
            self.assertEqual(rep["hygiene_findings"], [])
            self.assertEqual(cli_main([td]), 0)

    def test_well_formed_bundle_present_no_finding(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "model.safetensors").write_bytes(b"\x00" * 16)
            Path(td, "model.safetensors.sigstore").write_text(json.dumps(
                {"mediaType": "application/vnd.dev.sigstore.bundle.v0.3+json",
                 "verificationMaterial": {}}))
            rep = audit_directory(td)
            self.assertTrue(rep["oms"]["present"])
            self.assertEqual(rep["hygiene_findings"], [])
            self.assertEqual(cli_main([td]), 0)

    def test_malformed_and_empty_bundles_are_findings(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "model.safetensors").write_bytes(b"\x00" * 16)
            Path(td, "a.sigstore").write_text("not json")
            Path(td, "b.sig").write_bytes(b"")
            rep = audit_directory(td)
            kinds = {f["kind"] for f in rep["hygiene_findings"]}
            self.assertIn("oms_signature_bundle_malformed", kinds)
            self.assertIn("oms_signature_bundle_empty", kinds)
            self.assertEqual(cli_main([td]), 1)


if __name__ == "__main__":
    unittest.main()
