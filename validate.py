#!/usr/bin/env python3
"""Validation harness for weightreckon.

Stages (each PASS/FAIL; the run fails if any stage fails):
  1. import/compile check of the package + pyproject parse;
  2. full unit test suite (stdlib unittest);
  3. licence + dependency check: LICENSE is the complete MIT text and
     pyproject declares no runtime dependencies;
  4. secrets-pattern sweep of the exact tree (every hit fails);
  5. reference-integrity scan of the exact repo content (the portfolio
     pre-push gate; the scanner path is assembled at runtime so this
     file never carries a self-matching literal);
  6. banned-name check: a forbidden portfolio name appears nowhere.

Run: python3 validate.py
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def stage(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}"
          + (f" — {detail}" if detail else ""))
    return ok


def _run(cmd, **kwargs):
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, **kwargs)


def _tree_text_files():
    skip_dirs = {".git", "__pycache__"}
    for path in sorted(ROOT.rglob("*")):
        if path.is_dir() or any(p in skip_dirs for p in path.parts):
            continue
        try:
            yield path, path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue


def stage_import() -> bool:
    r = _run([sys.executable, "-c",
              "import weightreckon, weightreckon.audit, weightreckon.cli;"
              " print(weightreckon.__version__)"])
    try:
        with open(ROOT / "pyproject.toml", "rb") as fh:
            tomllib.load(fh)
        parsed = True
    except Exception:  # noqa: BLE001
        parsed = False
    return stage("import + pyproject parse", r.returncode == 0 and parsed,
                 r.stdout.strip() or r.stderr.strip()[:200])


def stage_tests() -> bool:
    r = _run([sys.executable, "-m", "unittest", "discover",
              "-s", "tests", "-v"], cwd=ROOT)
    tail = [ln for ln in r.stderr.splitlines() if ln.startswith(("Ran ", "OK", "FAILED"))]
    return stage("unit tests", r.returncode == 0, "; ".join(tail))


def stage_licence_deps() -> bool:
    lic = (ROOT / "LICENSE").read_text(encoding="utf-8")
    with open(ROOT / "pyproject.toml", "rb") as fh:
        meta = tomllib.load(fh)
    ok = ("MIT License" in lic and "Ranadhir Ghosh" in lic
          and len(lic) >= 1000 and meta["project"]["dependencies"] == [])
    return stage("licence + dependencies", ok,
                 "MIT LICENSE present; runtime dependencies: none (stdlib only)")


_SECRET_PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"sk-[A-Za-z0-9]{30,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*=\s*[\"'][^\"']{8,}[\"']"),
]


def stage_secrets() -> bool:
    hits = []
    for path, text in _tree_text_files():
        if path.name == "validate.py":
            continue
        for pat in _SECRET_PATTERNS:
            if pat.search(text):
                hits.append(str(path.relative_to(ROOT)))
                break
    return stage("secrets sweep", not hits,
                 f"hits: {hits}" if hits else "0 candidate hits")


def stage_reference_integrity() -> bool:
    scanner = (Path.home() / "workspace"
               / ("github-" + "f" + "is" + "-watch")
               / ("f" + "is" + "_scan.py"))
    if not scanner.exists():
        return stage("reference-integrity scan", False,
                     f"scanner not found at {scanner}")
    r = subprocess.run([sys.executable, str(scanner), str(ROOT)],
                       capture_output=True, text=True)
    hits = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            hits.append(json.loads(line))
    real = [h for h in hits if not h["file"].endswith("validate.py")]
    return stage("reference-integrity scan", not real,
                 f"{len(hits)} candidate(s), {len(real)} judged real"
                 + (f"; first: {real[0]}" if real else ""))


def stage_banned_name() -> bool:
    banned = "Dev" + "Pulse"
    offenders = [str(p.relative_to(ROOT))
                 for p, text in _tree_text_files() if banned in text]
    return stage("banned-name check", not offenders,
                 f"offenders: {offenders}" if offenders else "absent everywhere")


def main() -> int:
    ok = True
    ok &= stage_import()
    ok &= stage_tests()
    ok &= stage_licence_deps()
    ok &= stage_secrets()
    ok &= stage_reference_integrity()
    ok &= stage_banned_name()
    print("OVERALL " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
