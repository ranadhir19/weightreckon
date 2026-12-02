"""Header audit (claim 1), unindexed-bytes audit (claim 2) and
magic-byte carving over unindexed regions (claim 3).

Pure stdlib safetensors parsing. The safetensors layout is:
  bytes [0, 8)            little-endian uint64: header length N
  bytes [8, 8+N)          UTF-8 JSON header
  bytes [8+N, file size)  tensor data; each tensor's data_offsets in
                          the header are relative to this data start

A tensor entry is {"dtype": str, "shape": [int, ...],
"data_offsets": [begin, end]}; the reserved "__metadata__" key holds
string metadata and declares no bytes.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path


class NotSafetensors(Exception):
    """Raised when a file cannot be parsed as safetensors."""


# Claim 3 signatures: (magic bytes, format name). A hit is reported
# only as "bytes matching signature X at offset Y" — never as a
# verdict about what the bytes are or do.
_SIGNATURES: list[tuple[bytes, str]] = [
    (b"PK\x03\x04", "ZIP local file header"),
    (b"PK\x05\x06", "ZIP end of central directory"),
    (b"PK\x07\x08", "ZIP spanned archive"),
    (b"\x1f\x8b\x08", "gzip"),
    (b"\x7fELF", "ELF executable"),
    (b"%PDF-", "PDF document"),
    (b"\x89PNG\r\n\x1a\n", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"7z\xbc\xaf\x27\x1c", "7-Zip archive"),
    (b"Rar!\x1a\x07", "RAR archive"),
    (b"\xfd7zXZ\x00", "XZ archive"),
    (b"BZh", "bzip2 archive"),
    (b"MZ", "PE/COFF executable (MZ header)"),
    (b"ustar", "tar archive (ustar marker at region offset +257 only)"),
]

_PICKLE_OPCODES = {0x02, 0x03, 0x04, 0x05}

# Claim 6 (metadata sanity): reporting thresholds, not safety limits.
# The safetensors spec requires __metadata__ values to be strings.
METADATA_VALUE_MAX_CHARS = 4096
METADATA_TOTAL_MAX_CHARS = 16384


def _metadata_findings(metadata: object) -> list[dict]:
    """Report metadata facts that depart from the format's norms."""
    findings: list[dict] = []
    if not isinstance(metadata, dict):
        return [{"kind": "metadata_not_an_object",
                 "value_type": type(metadata).__name__}]
    total = 0
    for key in sorted(metadata, key=str):
        value = metadata[key]
        if not isinstance(key, str) or key == "":
            findings.append({"kind": "empty_or_nonstring_metadata_key",
                             "key": repr(key)})
        if not isinstance(value, str):
            findings.append({"kind": "non_string_metadata_value",
                             "key": str(key),
                             "value_type": type(value).__name__})
            continue
        total += len(value)
        if len(value) > METADATA_VALUE_MAX_CHARS:
            findings.append({"kind": "oversized_metadata_value",
                             "key": str(key), "length": len(value),
                             "threshold_chars": METADATA_VALUE_MAX_CHARS})
        if any(ord(c) < 32 and c not in "\t" for c in value):
            findings.append({"kind": "metadata_value_control_characters",
                             "key": str(key), "length": len(value)})
    if total > METADATA_TOTAL_MAX_CHARS:
        findings.append({"kind": "oversized_metadata_total",
                         "total_chars": total,
                         "threshold_chars": METADATA_TOTAL_MAX_CHARS})
    return findings


def _carve(raw: bytes, regions: list[dict]) -> list[dict]:
    """Scan unindexed regions for known file-format magic signatures."""
    hits: list[dict] = []
    for region in regions:
        start, end = region["offset"], region["end"]
        blob = raw[start:end]
        for magic, fmt in _SIGNATURES:
            if fmt.startswith("tar "):
                # tar's ustar marker sits 257 bytes into a header block.
                pos = 257
                if len(blob) >= pos + len(magic) and blob[pos:pos + len(magic)] == magic:
                    hits.append({"offset": start + pos,
                                 "signature": magic.decode("ascii"),
                                 "format": "tar archive"})
                continue
            idx = blob.find(magic)
            while idx != -1:
                hits.append({"offset": start + idx,
                             "signature": magic.hex(),
                             "format": fmt})
                idx = blob.find(magic, idx + 1)
        # Pickle streams begin 0x80 <protocol 2..5>; check region start only.
        if len(blob) >= 2 and blob[0] == 0x80 and blob[1] in _PICKLE_OPCODES:
            hits.append({"offset": start, "signature": blob[:2].hex(),
                         "format": "pickle stream (protocol marker at region start)"})
    hits.sort(key=lambda h: h["offset"])
    return hits


def _parse_header(raw: bytes) -> tuple[dict, int]:
    if len(raw) < 8:
        raise NotSafetensors("file shorter than the 8-byte header length")
    (header_len,) = struct.unpack("<Q", raw[:8])
    data_start = 8 + header_len
    if header_len == 0 or data_start > len(raw):
        raise NotSafetensors(
            f"declared header length {header_len} exceeds file size {len(raw)}")
    try:
        header = json.loads(raw[8:data_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NotSafetensors(f"header is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(header, dict) or not header:
        raise NotSafetensors("header JSON is not a non-empty object")
    return header, data_start


def audit_bytes(raw: bytes, name: str = "<bytes>") -> dict:
    """Audit one safetensors byte string; return the report dict."""
    header, data_start = _parse_header(raw)
    file_size = len(raw)
    metadata = header.get("__metadata__") or {}

    tensors = []
    anomalies = []
    covered: list[tuple[int, int]] = []
    for tname in sorted(k for k in header if k != "__metadata__"):
        entry = header[tname]
        try:
            begin, end = entry["data_offsets"]
        except (KeyError, TypeError, ValueError) as exc:
            raise NotSafetensors(
                f"tensor {tname!r} lacks a valid data_offsets pair") from exc
        abs_begin, abs_end = data_start + begin, data_start + end
        if begin < 0 or end < begin:
            anomalies.append({
                "kind": "invalid_offset_range", "tensor": tname,
                "data_offsets": [begin, end]})
        if abs_end > file_size:
            anomalies.append({
                "kind": "tensor_extends_past_eof", "tensor": tname,
                "declared_end": abs_end, "file_size": file_size})
        covered.append((abs_begin, min(abs_end, file_size)))
        tensors.append({
            "name": tname,
            "dtype": entry.get("dtype"),
            "shape": entry.get("shape"),
            "data_offsets": [begin, end],
            "absolute_range": [abs_begin, abs_end],
            "nbytes": end - begin,
        })

    # Claim 2: bytes in [data_start, file_size) covered by no tensor.
    unindexed = []
    cursor = data_start
    for begin, end in sorted(covered):
        if begin > cursor:
            unindexed.append({"offset": cursor, "length": begin - cursor,
                              "end": begin})
        cursor = max(cursor, end)
    if cursor < file_size:
        unindexed.append({"offset": cursor, "length": file_size - cursor,
                          "end": file_size})

    carving_hits = _carve(raw, unindexed)
    metadata_findings = _metadata_findings(metadata)

    # Overlapping tensor ranges are a structural fact worth reporting.
    ordered = sorted(covered)
    for (b1, e1), (b2, e2) in zip(ordered, ordered[1:]):
        if b2 < e1:
            anomalies.append({"kind": "overlapping_tensor_ranges",
                              "ranges": [[b1, e1], [b2, e2]]})

    return {
        "file": name,
        "file_size": file_size,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "header": {
            "header_length": data_start - 8,
            "data_start": data_start,
            "tensor_count": len(tensors),
            "metadata": metadata,
            "tensors": tensors,
        },
        "unindexed_regions": unindexed,
        "carving_hits": carving_hits,
        "metadata_findings": metadata_findings,
        "anomalies": anomalies,
        "structural_anomalies_present": bool(
            unindexed or anomalies or carving_hits or metadata_findings),
    }


def audit_file(path: str | Path) -> dict:
    p = Path(path)
    return audit_bytes(p.read_bytes(), name=str(p))
