"""Tests for weightreckon claim 5 — optional reference diff."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from weightreckon.diff import diff_bytes, diff_files  # noqa: E402
from weightreckon.cli import main as cli_main  # noqa: E402


def build(tensors: dict[str, bytes]) -> bytes:
    header: dict = {}
    data = bytearray()
    for name, blob in tensors.items():
        begin = len(data)
        data += blob
        header[name] = {"dtype": "F32", "shape": [len(blob) // 4],
                        "data_offsets": [begin, len(data)]}
    header["__metadata__"] = {"format": "pt"}
    hj = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hj)) + hj + bytes(data)


def f32(*vals: float) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


class DiffTests(unittest.TestCase):
    def test_identical_files_no_differences(self):
        raw = build({"a": f32(1.0, 2.0), "b": f32(3.0)})
        rep = diff_bytes(raw, raw)
        self.assertFalse(rep["differences_present"])
        self.assertEqual(rep["identical_tensor_count"], 2)
        self.assertTrue(all(e["status"] == "identical"
                            for e in rep["tensors"]))

    def test_bytes_differ_exact_facts(self):
        cand = build({"a": f32(1.0, 2.5)})
        ref = build({"a": f32(1.0, 2.0)})
        rep = diff_bytes(cand, ref)
        self.assertTrue(rep["differences_present"])
        entry = rep["tensors"][0]
        self.assertEqual(entry["status"], "bytes_differ")
        self.assertGreater(entry["differing_bytes"], 0)
        self.assertAlmostEqual(entry["max_abs_numeric_diff"], 0.5)
        self.assertEqual(
            entry["first_differing_byte_offset_in_tensor"],
            next(i for i, (x, y) in enumerate(
                zip(f32(1.0, 2.5), f32(1.0, 2.0))) if x != y))

    def test_only_in_one_side_and_shape_mismatch(self):
        cand = build({"a": f32(1.0), "extra": f32(9.0)})
        ref = build({"a": f32(1.0, 2.0)})
        rep = diff_bytes(cand, ref)
        by_name = {e["tensor"]: e["status"] for e in rep["tensors"]}
        self.assertEqual(by_name["extra"], "only_in_candidate")
        self.assertEqual(by_name["a"], "dtype_or_shape_mismatch")

    def test_cli_reference_exit_codes(self):
        with tempfile.TemporaryDirectory() as td:
            a = Path(td, "a.safetensors"); a.write_bytes(build({"x": f32(1.0)}))
            b = Path(td, "b.safetensors"); b.write_bytes(build({"x": f32(1.0)}))
            c = Path(td, "c.safetensors"); c.write_bytes(build({"x": f32(2.0)}))
            self.assertEqual(cli_main([str(a), "--reference", str(b)]), 0)
            self.assertEqual(cli_main([str(a), "--reference", str(c)]), 1)
            self.assertEqual(
                cli_main([str(a), "--reference", str(Path(td, "nope"))]), 2)


if __name__ == "__main__":
    unittest.main()
