"""weightreckon CLI: audit one local safetensors file.

Usage: weightreckon FILE [--json PATH]

Exit codes: 0 = report produced, no structural anomalies;
1 = structural anomalies present (unindexed bytes or header
anomalies) — "structure worth a human look", never "payload
detected"; 2 = unparseable / not a safetensors file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .audit import NotSafetensors, audit_file
from .diff import diff_files
from .hygiene import audit_directory


def _human(report: dict) -> str:
    h = report["header"]
    lines = [
        f"file: {report['file']}",
        f"size: {report['file_size']} bytes  sha256: {report['sha256']}",
        f"header: {h['header_length']} bytes, data starts at "
        f"{h['data_start']}, tensors: {h['tensor_count']}",
    ]
    if h["metadata"]:
        lines.append(f"metadata: {json.dumps(h['metadata'], sort_keys=True)}")
    for t in h["tensors"]:
        lines.append(
            f"  tensor {t['name']}: {t['dtype']} shape={t['shape']} "
            f"bytes [{t['absolute_range'][0]}, {t['absolute_range'][1]})")
    if report["unindexed_regions"]:
        lines.append("unindexed regions (covered by no tensor):")
        for r in report["unindexed_regions"]:
            lines.append(
                f"  offset {r['offset']}, length {r['length']} "
                f"(ends at {r['end']})")
    else:
        lines.append("unindexed regions: none")
    if report.get("carving_hits"):
        lines.append("carving hits (bytes matching a known signature, "
                     "in unindexed regions):")
        for hit in report["carving_hits"]:
            lines.append(
                f"  offset {hit['offset']}: signature {hit['signature']} "
                f"({hit['format']})")
    else:
        lines.append("carving hits: none")
    if report.get("metadata_findings"):
        lines.append("metadata findings (metadata facts, not verdicts):")
        for f in report["metadata_findings"]:
            lines.append(f"  {json.dumps(f, sort_keys=True)}")
    else:
        lines.append("metadata findings: none")
    for a in report["anomalies"]:
        lines.append(f"anomaly: {json.dumps(a, sort_keys=True)}")
    lines.append(
        "structural anomalies present: "
        + ("yes — structure worth a human look"
           if report["structural_anomalies_present"] else "no"))
    return "\n".join(lines)


def _human_dir(report: dict) -> str:
    lines = [
        f"directory: {report['directory']}",
        f"files: {report['file_count']}  total: {report['total_bytes']} bytes",
    ]
    for f in report["files"]:
        lines.append(
            f"  {f['path']}: {f['size']} bytes kind={f['kind']}"
            + (" executable" if f["executable"] else ""))
    oms = report.get("oms") or {}
    lines.append(
        "OMS signature bundle: "
        + (f"present ({', '.join(oms.get('signature_files', []))})"
           if oms.get("present") else "absent (recorded, not a finding)")
        + "; cryptographic verification not performed")
    if report["hygiene_findings"]:
        lines.append("hygiene findings (file facts, not verdicts):")
        for f in report["hygiene_findings"]:
            lines.append(f"  {json.dumps(f, sort_keys=True)}")
    else:
        lines.append("hygiene findings: none")
    lines.append(
        "structural anomalies present: "
        + ("yes — structure worth a human look"
           if report["structural_anomalies_present"] else "no"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="weightreckon",
        description="Safetensors hygiene & forensics reporter: header "
                    "audit + unindexed-bytes audit + magic-byte carving "
                    "+ repo hygiene for a checkpoint directory. "
                    "No detection claims.")
    ap.add_argument("file", help="local .safetensors file, or a local "
                                 "checkpoint directory for repo hygiene")
    ap.add_argument("--json", metavar="PATH",
                    help="also write the machine-readable JSON receipt "
                         "to PATH ('-' for stdout)")
    ap.add_argument("--reference", metavar="PATH",
                    help="optional trusted reference .safetensors file: "
                         "produce a tensor-by-tensor exact/range diff "
                         "against it instead of the single-file audit")
    args = ap.parse_args(argv)

    if args.reference:
        try:
            report = diff_files(args.file, args.reference)
        except (NotSafetensors, OSError) as exc:
            print(f"weightreckon: cannot diff {args.file} against "
                  f"{args.reference}: {exc}", file=sys.stderr)
            return 2
        lines = [
            f"candidate: {report['candidate']}",
            f"reference: {report['reference']}",
            f"tensors: candidate {report['tensor_count_candidate']}, "
            f"reference {report['tensor_count_reference']}, "
            f"identical {report['identical_tensor_count']}",
        ]
        for e in report["tensors"]:
            lines.append(f"  tensor {e['tensor']}: {e['status']}"
                         + (f" differing_bytes={e['differing_bytes']}"
                            f"/{e.get('nbytes', '')}"
                            if e["status"] == "bytes_differ" else ""))
        if report["metadata"]["differs"]:
            lines.append("metadata: differs between candidate and reference")
        lines.append("differences present: "
                     + ("yes" if report["differences_present"] else "no"))
        print("\n".join(lines))
        if args.json:
            receipt = json.dumps(report, indent=2, sort_keys=True)
            if args.json == "-":
                print(receipt)
            else:
                Path(args.json).write_text(receipt + "\n", encoding="utf-8")
        return 1 if report["differences_present"] else 0

    if Path(args.file).is_dir():
        try:
            report = audit_directory(args.file)
        except OSError as exc:
            print(f"weightreckon: cannot audit {args.file}: {exc}",
                  file=sys.stderr)
            return 2
        print(_human_dir(report))
        if args.json:
            receipt = json.dumps(report, indent=2, sort_keys=True)
            if args.json == "-":
                print(receipt)
            else:
                Path(args.json).write_text(receipt + "\n", encoding="utf-8")
        return 1 if report["structural_anomalies_present"] else 0

    try:
        report = audit_file(args.file)
    except (NotSafetensors, OSError) as exc:
        print(f"weightreckon: cannot audit {args.file}: {exc}",
              file=sys.stderr)
        return 2

    print(_human(report))
    if args.json:
        receipt = json.dumps(report, indent=2, sort_keys=True)
        if args.json == "-":
            print(receipt)
        else:
            Path(args.json).write_text(receipt + "\n", encoding="utf-8")
    return 1 if report["structural_anomalies_present"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
