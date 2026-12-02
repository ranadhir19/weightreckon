"""weightreckon — a safetensors hygiene & forensics reporter.

Answers one question about a local checkpoint file: what is actually
in it, byte for byte, and does its structure match its claims? It
parses the safetensors header (claim 1: header audit) and reports
bytes not covered by any tensor's declared range (claim 2:
unindexed-bytes audit) with exact offsets.

It makes NO detection claims: no entropy/chi-square/compressibility
scores as payload evidence, no "clean"/"suspicious" verdicts. The
programme's own corpus work (2026-11-30) showed cheap reference-free
statistics cannot separate a realistic payload from clean weights on
two of four encoding families, so detection statistics are out of
scope by design. Exit code 1 means "structure worth a human look",
never "payload detected".
"""

__version__ = "0.0.1"
