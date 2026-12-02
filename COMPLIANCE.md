# Compliance record — weightreckon

In-tree summary of the pre-publication IP/legal compliance record.
The full record lives in the brand goal's compliance ledger
(addenda dated 2026-11-29 through 2026-12-01 for this deliverable).

1. **Name** — `weightreckon`, cleared 2026-11-29. Evidence in
   NAME_CHECK.md in this tree.
2. **Originality** — all code and copy in this tree were authored
   for this deliverable. The safetensors header layout, the file
   format magic-byte signatures, the Git LFS pointer format, the
   safetensors metadata rule (values must be strings) and the
   Sigstore bundle shape are published format facts, implemented
   from the formats, not copied from any other tool's source,
   copy or structure. Only the gap/idea was taken from research,
   under the reference rule: no reference product's name, code,
   copy or substance is used.
3. **Scope discipline** — the tool is a hygiene and forensics
   reporter. It makes no detection claims: its own calibration
   work (payloads embedded in a local checkpoint under two
   encoding families) showed cheap reference-free statistics did
   not separate encoded from clean checkpoints, so the tool
   reports structure and lets humans judge. The calibration
   corpus is not part of this tree and is not redistributed.
4. **Copy** — README and all in-tree text were authored for this
   deliverable at build time. Figures stated in the copy are this
   tool's own documented reporting thresholds and its own
   calibration outcome, not third-party results presented as
   its own.
5. **License** — MIT License, complete standard text at the
   repo root (LICENSE), Copyright (c) 2026 Ranadhir Ghosh.
6. **Dependencies** — none at runtime. Pure Python standard
   library only; `pyproject.toml` declares an empty dependency
   list, verified by validate.py.
7. **Vendored assets** — none. No third-party code, images,
   fonts or data in this tree. Test fixtures are synthetic byte
   strings built in the tests themselves.
8. **Secrets and reference-integrity** — validate.py runs a
   secrets-pattern sweep and a reference-integrity scan over
   the exact tree; both report zero hits on the finished tree.
9. **Read-back** — not applicable yet: nothing has been
   published or pushed. Read-back verification is required
   after any future push.
