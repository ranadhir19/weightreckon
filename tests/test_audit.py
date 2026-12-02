"""Tests for the weightreckon header + unindexed-bytes audits.

Fixtures are synthetic safetensors files built in-test (stdlib only):
a clean two-tensor file, the same file with gap bytes inserted
between tensors and trailing bytes appended, and non-safetensors
inputs that must be refused.
"""
from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from weightreckon.audit import NotSafetensors, audit_bytes  # noqa: E402
from weightreckon.cli import main as cli_main  # noqa: E402


def build_safetensors(tensors: dict[str, bytes], gap: int = 0,
                      trailing: int = 0) -> bytes:
    header: dict = {}
    data = bytearray()
    for name, blob in tensors.items():
        begin = len(data)
        data += blob
        header[name] = {"dtype": "F32", "shape": [len(blob) // 4],
                        "data_offsets": [begin, len(data)]}
        if gap:
            data += b"\x00" * gap
    header["__metadata__"] = {"format": "pt"}
    header_json = json.dumps(header).encode("utf-8")
    out = struct.pack("<Q", len(header_json)) + header_json + bytes(data)
    return out + b"\xff" * trailing


def build_with_unindexed(gap_payload: bytes = b"",
                         trailing_payload: bytes = b"") -> bytes:
    header: dict = {}
    data = bytearray()
    begin = len(data)
    data += b"\x00" * 16
    header["a"] = {"dtype": "F32", "shape": [4],
                   "data_offsets": [begin, len(data)]}
    data += gap_payload
    begin = len(data)
    data += b"\x01" * 8
    header["b"] = {"dtype": "F32", "shape": [2],
                   "data_offsets": [begin, len(data)]}
    header["__metadata__"] = {"format": "pt"}
    hj = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hj)) + hj + bytes(data) + trailing_payload


class AuditTests(unittest.TestCase):
    def test_clean_file_no_unindexed(self):
        raw = build_safetensors({"a": b"\x00" * 16, "b": b"\x01" * 8})
        rep = audit_bytes(raw)
        self.assertEqual(rep["header"]["tensor_count"], 2)
        self.assertEqual(rep["unindexed_regions"], [])
        self.assertFalse(rep["structural_anomalies_present"])
        self.assertEqual(rep["header"]["metadata"], {"format": "pt"})

    def test_gap_and_trailing_reported_with_offsets(self):
        raw = build_safetensors({"a": b"\x00" * 16, "b": b"\x01" * 8},
                                gap=5, trailing=7)
        rep = audit_bytes(raw)
        regions = rep["unindexed_regions"]
        # gap after tensor a (5), then gap after tensor b (5) is
        # contiguous with the trailing bytes (7) -> one 12-byte region
        self.assertEqual([r["length"] for r in regions], [5, 12])
        self.assertTrue(rep["structural_anomalies_present"])
        data_start = rep["header"]["data_start"]
        self.assertEqual(regions[0]["offset"], data_start + 16)
        self.assertEqual(regions[-1]["end"], rep["file_size"])

    def test_not_safetensors_refused(self):
        with self.assertRaises(NotSafetensors):
            audit_bytes(b"this is not a checkpoint at all")
        with self.assertRaises(NotSafetensors):
            audit_bytes(b"\x05\x00")

    def test_tensor_past_eof_is_anomaly(self):
        raw = bytearray(build_safetensors({"a": b"\x00" * 16}))
        header_len = struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:8 + header_len])
        header["a"]["data_offsets"][1] += 100
        hj = json.dumps(header).encode("utf-8")
        raw = struct.pack("<Q", len(hj)) + hj + bytes(raw[8 + header_len:])
        rep = audit_bytes(bytes(raw))
        kinds = [a["kind"] for a in rep["anomalies"]]
        self.assertIn("tensor_extends_past_eof", kinds)

    def test_carving_finds_zip_in_gap_and_gzip_in_trailing(self):
        raw = build_with_unindexed(
            gap_payload=b"xxPK\x03\x04yy",
            trailing_payload=b"\x1f\x8b\x08zz")
        rep = audit_bytes(raw)
        formats = [h["format"] for h in rep["carving_hits"]]
        self.assertIn("ZIP local file header", formats)
        self.assertIn("gzip", formats)
        data_start = rep["header"]["data_start"]
        zip_hit = next(h for h in rep["carving_hits"]
                       if h["format"] == "ZIP local file header")
        self.assertEqual(zip_hit["offset"], data_start + 16 + 2)
        # every hit must lie inside an unindexed region
        for hit in rep["carving_hits"]:
            self.assertTrue(any(r["offset"] <= hit["offset"] < r["end"]
                                  for r in rep["unindexed_regions"]))

    def test_carving_no_hits_on_clean_or_zero_gap(self):
        rep = audit_bytes(build_safetensors({"a": b"\x00" * 16}, gap=5))
        self.assertEqual(rep["carving_hits"], [])

    def test_carving_ignores_signatures_inside_tensor_data(self):
        # A signature inside a tensor's declared range is tensor data,
        # not an unindexed-region hit, and must not be carved.
        raw = build_safetensors({"a": b"PK\x03\x04" + b"\x00" * 12})
        rep = audit_bytes(raw)
        self.assertEqual(rep["carving_hits"], [])

    def test_carving_pickle_marker_at_region_start(self):
        raw = build_with_unindexed(trailing_payload=b"\x80\x04rest")
        rep = audit_bytes(raw)
        self.assertTrue(any("pickle" in h["format"]
                            for h in rep["carving_hits"]))

    def test_cli_exit_codes(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            clean = Path(td) / "clean.safetensors"
            clean.write_bytes(build_safetensors({"a": b"\x00" * 16}))
            self.assertEqual(cli_main([str(clean)]), 0)
            gappy = Path(td) / "gappy.safetensors"
            gappy.write_bytes(build_safetensors({"a": b"\x00" * 16},
                                                trailing=3))
            self.assertEqual(cli_main([str(gappy)]), 1)
            bogus = Path(td) / "bogus.safetensors"
            bogus.write_bytes(b"nope, not safetensors")
            self.assertEqual(cli_main([str(bogus)]), 2)


if __name__ == "__main__":
    unittest.main()
