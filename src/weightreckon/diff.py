"""Reference diff (claim 5).

Optional, user-supplied trusted reference: compare a candidate
safetensors file against a reference safetensors file, tensor by
tensor. Every result is an exact byte/structure fact — identical or
not, how many bytes differ, where the first difference is, and (for
float32/float64 tensors of matching shape) the largest absolute
numeric difference. No verdict about why bytes differ, and no claim
about either file beyond the comparison itself.

Pure stdlib; both files are local files the user supplies.
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path

from .audit import audit_bytes

_FMT = {"F32": ("f", 4), "F64": ("d", 8)}


def _tensor_bytes(raw: bytes, report: dict, tensor: dict) -> bytes:
    begin, end = tensor["absolute_range"]
    return raw[begin:end]


def _max_abs_numeric_diff(a: bytes, b: bytes, dtype: str | None) -> float | None:
    if dtype not in _FMT or len(a) != len(b):
        return None
    code, size = _FMT[dtype]
    n = len(a) // size
    if n == 0:
        return None
    av = struct.unpack(f"<{n}{code}", a[: n * size])
    bv = struct.unpack(f"<{n}{code}", b[: n * size])
    return max(abs(x - y) for x, y in zip(av, bv))


def diff_bytes(candidate_raw: bytes, reference_raw: bytes,
               candidate_name: str = "<candidate>",
               reference_name: str = "<reference>") -> dict:
    """Compare two safetensors byte strings; return the diff dict."""
    cand = audit_bytes(candidate_raw, name=candidate_name)
    ref = audit_bytes(reference_raw, name=reference_name)
    cand_t = {t["name"]: t for t in cand["header"]["tensors"]}
    ref_t = {t["name"]: t for t in ref["header"]["tensors"]}

    entries = []
    for name in sorted(set(cand_t) | set(ref_t)):
        if name not in ref_t:
            entries.append({"tensor": name, "status": "only_in_candidate",
                            "candidate_nbytes": cand_t[name]["nbytes"]})
            continue
        if name not in cand_t:
            entries.append({"tensor": name, "status": "only_in_reference",
                            "reference_nbytes": ref_t[name]["nbytes"]})
            continue
        ct, rt = cand_t[name], ref_t[name]
        entry: dict = {"tensor": name,
                       "candidate_dtype": ct["dtype"],
                       "reference_dtype": rt["dtype"],
                       "candidate_shape": ct["shape"],
                       "reference_shape": rt["shape"]}
        if ct["dtype"] != rt["dtype"] or ct["shape"] != rt["shape"]:
            entry["status"] = "dtype_or_shape_mismatch"
            entries.append(entry)
            continue
        cb = _tensor_bytes(candidate_raw, cand, ct)
        rb = _tensor_bytes(reference_raw, ref, rt)
        entry["candidate_sha256"] = hashlib.sha256(cb).hexdigest()
        entry["reference_sha256"] = hashlib.sha256(rb).hexdigest()
        if cb == rb:
            entry["status"] = "identical"
            entry["differing_bytes"] = 0
            entries.append(entry)
            continue
        # Same dtype/shape implies same declared length in well-formed
        # files; guard anyway by comparing over the shared prefix and
        # counting any length tail as differing bytes.
        shared = min(len(cb), len(rb))
        differing = sum(1 for i in range(shared) if cb[i] != rb[i])
        differing += abs(len(cb) - len(rb))
        first = next((i for i in range(shared) if cb[i] != rb[i]), shared)
        entry["status"] = "bytes_differ"
        entry["differing_bytes"] = differing
        entry["nbytes"] = max(len(cb), len(rb))
        entry["differing_byte_fraction"] = (
            differing / entry["nbytes"] if entry["nbytes"] else 0.0)
        entry["first_differing_byte_offset_in_tensor"] = first
        mad = _max_abs_numeric_diff(cb, rb, ct["dtype"])
        if mad is not None:
            entry["max_abs_numeric_diff"] = mad
        entries.append(entry)

    differences_present = any(e["status"] != "identical" for e in entries)
    metadata_differs = cand["header"]["metadata"] != ref["header"]["metadata"]
    return {
        "candidate": candidate_name,
        "reference": reference_name,
        "candidate_sha256": cand["sha256"],
        "reference_sha256": ref["sha256"],
        "metadata": {"candidate": cand["header"]["metadata"],
                     "reference": ref["header"]["metadata"],
                     "differs": metadata_differs},
        "tensors": entries,
        "tensor_count_candidate": len(cand_t),
        "tensor_count_reference": len(ref_t),
        "identical_tensor_count": sum(
            1 for e in entries if e["status"] == "identical"),
        "differences_present": bool(differences_present or metadata_differs),
    }


def diff_files(candidate_path: str | Path,
               reference_path: str | Path) -> dict:
    cand_p, ref_p = Path(candidate_path), Path(reference_path)
    return diff_bytes(cand_p.read_bytes(), ref_p.read_bytes(),
                      candidate_name=str(cand_p),
                      reference_name=str(ref_p))
