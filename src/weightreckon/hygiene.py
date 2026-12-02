"""Repo hygiene audit (claim 4).

For a local checkpoint directory: report facts about the files
present — unexpected non-weight files, executable bits on data
files, oversized non-weight blobs, Git LFS pointer state, and
pickle-based weight formats. Every finding is a file fact with
evidence (path, size, mode); none is a verdict about the model.

Pure stdlib; local directory only — nothing is fetched.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

WEIGHT_EXTS = {".safetensors", ".bin", ".pt", ".pth", ".ckpt",
               ".onnx", ".gguf", ".npz"}
AUX_EXTS = {".json", ".txt", ".md", ".jinja", ".model", ".tiktoken"}
PICKLE_EXTS = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
DATA_EXTS = WEIGHT_EXTS | AUX_EXTS
# A non-weight file above this size is reported as an oversized blob
# fact. The threshold is a reporting threshold, not a safety limit.
OVERSIZED_NONWEIGHT_BYTES = 10 * 1024 * 1024

_LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"

# Claim 6 (OMS): an OpenSSF Model Signing bundle is a .sigstore file
# (JSON with a mediaType and verification material) or a .sig file.
# Presence is recorded as a fact; absence is recorded, not a finding
# (most checkpoints are unsigned). An empty or malformed bundle that
# IS present is a finding, because it claims a signature it does not
# carry in readable form. No signature is cryptographically verified
# here — that requires the signer's identity and Sigstore tooling,
# which are out of this reporter's local, stdlib-only scope.
SIGNATURE_SUFFIXES = {".sigstore", ".sig"}


def _lfs_pointer(raw: bytes) -> dict | None:
    if not raw.startswith(_LFS_PREFIX):
        return None
    fields = {}
    for line in raw.decode("utf-8", errors="replace").splitlines()[1:]:
        if " " in line:
            k, v = line.split(" ", 1)
            fields[k.strip()] = v.strip()
    return fields


def audit_directory(path: str | Path) -> dict:
    """Audit one local checkpoint directory; return the report dict."""
    root = Path(path)
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")
    files = []
    findings = []
    signature_files = []
    for entry in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = str(entry.relative_to(root))
        ext = entry.suffix.lower()
        size = entry.stat().st_size
        mode = entry.stat().st_mode
        executable = bool(mode & 0o111)
        raw_head = b""
        try:
            with entry.open("rb") as fh:
                raw_head = fh.read(4096)
        except OSError:
            raw_head = b""
        lfs = _lfs_pointer(raw_head) if size < 4096 else None
        kind = ("weight" if ext in WEIGHT_EXTS
                else "aux" if ext in AUX_EXTS or ext in SIGNATURE_SUFFIXES
                else "other")
        files.append({"path": rel, "size": size, "extension": ext,
                      "kind": kind, "executable": executable})
        if kind == "other":
            findings.append({"kind": "unexpected_file", "path": rel,
                             "size": size, "extension": ext or "(none)"})
        if executable and ext in DATA_EXTS:
            findings.append({"kind": "executable_data_file", "path": rel,
                             "size": size,
                             "mode": oct(mode & 0o777)})
        if kind != "weight" and size > OVERSIZED_NONWEIGHT_BYTES:
            findings.append({"kind": "oversized_nonweight_blob",
                             "path": rel, "size": size,
                             "threshold_bytes": OVERSIZED_NONWEIGHT_BYTES})
        if lfs is not None:
            declared = lfs.get("size")
            findings.append({
                "kind": "lfs_pointer_unresolved", "path": rel,
                "size": size,
                "declared_size": int(declared) if declared and declared.isdigit() else declared,
                "oid": lfs.get("oid"),
                "note": "file present is the LFS pointer, not the "
                        "resolved content its size field declares"})
        if ext in PICKLE_EXTS:
            findings.append({
                "kind": "pickle_format_file", "path": rel, "size": size,
                "extension": ext,
                "note": "weights stored in a pickle-based format (a "
                        "format fact); safetensors is the safer-format "
                        "alternative"})
        if ext in SIGNATURE_SUFFIXES or "sigstore" in entry.name.lower():
            signature_files.append(rel)
            if size == 0:
                findings.append({
                    "kind": "oms_signature_bundle_empty", "path": rel,
                    "size": 0,
                    "note": "a signature bundle file is present but "
                            "empty (a file fact, not a verdict)"})
            elif ext == ".sigstore":
                try:
                    bundle = json.loads(entry.read_bytes().decode("utf-8"))
                    well_formed = (isinstance(bundle, dict)
                                   and "mediaType" in bundle)
                except (UnicodeDecodeError, json.JSONDecodeError, OSError):
                    well_formed = False
                if not well_formed:
                    findings.append({
                        "kind": "oms_signature_bundle_malformed",
                        "path": rel, "size": size,
                        "note": "a .sigstore bundle is present but is "
                                "not JSON carrying a mediaType field "
                                "(a file fact, not a verdict)"})
    findings.sort(key=lambda f: (f["path"], f["kind"]))
    return {
        "directory": str(root),
        "file_count": len(files),
        "total_bytes": sum(f["size"] for f in files),
        "files": files,
        "oms": {"present": bool(signature_files),
                "signature_files": signature_files,
                "cryptographic_verification": "not performed (local "
                "reporter; verification needs signer identity and "
                "Sigstore tooling)"},
        "hygiene_findings": findings,
        "structural_anomalies_present": bool(findings),
    }
