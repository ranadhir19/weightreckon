# weightreckon

A safetensors **hygiene & forensics reporter**. It answers one
question about a local checkpoint file: *what is actually in this
file, byte for byte, and does its structure match its claims?*

## What it does

- **Header audit** — parses the safetensors header and reports the
  tensor inventory (name, dtype, shape, byte range), header-declared
  vs actual file size, and metadata fields verbatim.
- **Unindexed-bytes audit** — reports bytes not covered by any
  tensor's declared range (gaps between tensors, trailing bytes past
  the last tensor's end) with exact offsets and lengths. This is a
  structural fact, not a detection claim: clean files can have benign
  padding; the reporter states what is there and lets you judge.
- **Repo hygiene** — for a local checkpoint directory: unexpected
  non-weight files, executable bits on data files, oversized
  non-weight blobs (over a documented 10 MB reporting threshold),
  Git LFS pointers whose declared size does not match the resolved
  content present (the pointer file itself), and pickle-based
  weight formats reported as a format fact with safetensors named
  as the safer-format alternative. Each finding is a file fact with
  path/size/mode evidence — never a verdict about the model.
- **Reference diff (optional)** — when you supply a trusted reference
  checkpoint (`--reference REF`), a tensor-by-tensor comparison:
  tensors only on one side, dtype/shape mismatches, per-tensor SHA-256,
  exact differing-byte counts with the first differing offset, and —
  for float32/float64 tensors of matching shape — the largest absolute
  numeric difference. Each result is a comparison fact only, never a
  claim about why the bytes differ.
- **Metadata sanity + OMS check** — for a single file: the
  `__metadata__` block is checked against the format's norms —
  non-string values (the spec requires strings), empty keys,
  control characters in values, a single value over a documented
  4,096-character reporting threshold, and a metadata total over a
  documented 16,384-character threshold — each reported as a
  metadata fact with its key and length. For a checkpoint
  directory: the presence of an OpenSSF Model Signing (OMS /
  Sigstore) bundle (`.sigstore` / `.sig`) is recorded; absence is
  recorded, not a finding (most checkpoints are unsigned), while a
  bundle that is present but empty, or a `.sigstore` file that is
  not JSON carrying a `mediaType` field, is reported as a file
  fact. No signature is cryptographically verified here —
  verification needs the signer's identity and Sigstore tooling,
  outside this local reporter's scope, and the report says so.
- **Magic-byte carving** — scans the unindexed regions for known
  file-format signatures (ZIP, gzip, ELF, PDF, PNG, JPEG, 7-Zip,
  RAR, XZ, bzip2, PE/COFF, tar, and a pickle protocol marker at a
  region's start) and reports each hit as "bytes matching signature
  X at offset Y". A signature hit is a byte-pattern fact only —
  never a claim about what the bytes are or do. Signatures inside a
  tensor's declared range are tensor data and are not carved.

Output is a human-readable report plus a machine-readable JSON
receipt (`--json PATH`): file hash, header facts, unindexed regions,
carving hits, each finding with byte offsets as evidence.

## What it deliberately does NOT do

No detection claims. No entropy / chi-square / compressibility scores
presented as payload evidence, no "clean" / "suspicious" verdict
labels, no behavioural claims. This restraint is measured, not
modest: the calibration corpus behind this tool embedded
round-trip-verified payloads of 1 KB–16 MB into a 0.5B-parameter
bf16 checkpoint under two encoding families, and cheap reference-free
statistics showed **no separation** from the clean checkpoint on
either family. A tool that claimed detection on that evidence would
be claiming what its own measurements refute. weightreckon reports
structure; humans judge.

## Exit codes (for CI)

- `0` — report produced, no structural anomalies.
- `1` — structural anomalies present (unindexed bytes, header
  anomalies). This means **"structure worth a human look"**, never
  "payload detected".
- `2` — unparseable / not a safetensors file.

## Install

Requires Python 3.11 or newer. There are no runtime dependencies
(pure Python standard library).

```
pip install .
```

That installs the `weightreckon` command. To run from a source
checkout without installing, set `PYTHONPATH=src` and run
`python -m weightreckon.cli` with the same arguments as below.

## Usage

```
weightreckon model.safetensors [--json receipt.json]
weightreckon model.safetensors --reference trusted.safetensors [--json receipt.json]
weightreckon path/to/checkpoint-dir/ [--json receipt.json]
```

With `--reference`, exit codes are: `0` — no differences; `1` —
differences present (a comparison fact, not a verdict); `2` — either
file unparseable / not found.

Pure Python standard library; no runtime dependencies. Local files
you supply only — nothing is uploaded or fetched.

## Status

All recorded claims are implemented (header audit,
unindexed-bytes audit, magic-byte carving, repo hygiene, optional
reference diff, and the metadata-sanity + OMS check).

## License

MIT License — see the `LICENSE` file at the repo root for the
complete text. Copyright (c) 2026 Ranadhir Ghosh.
