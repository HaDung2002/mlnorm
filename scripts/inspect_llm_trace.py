#!/usr/bin/env python3
"""
Show what an LLM trace (``normalize-tokens --llm-trace-dir``) recorded for one
slot, stage by stage: RAW source, the src sent, the raw provider response and
its ``out`` for the slot, the parser's result or validation error, the backend
candidate, each shared Normalizer stage, the final token, what was written to
the temporary file, and whether the output was published — plus the token the
published file holds now.

Read-only: it reads the trace and the output file, writes nothing and calls
no model.

Examples:
    python scripts/inspect_llm_trace.py --trace-dir RUN/traces/case-019-... \\
        --sentence-idx 647 --slot 1
    python scripts/inspect_llm_trace.py --trace-dir DIR --sentence-idx 647 \\
        --slot 1 --show-raw          # also print the complete raw response
    python scripts/inspect_llm_trace.py --trace-dir DIR --list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlnorm.llm_trace import format_slot_report, load_trace, slot_report  # noqa: E402


def _list(directory: str) -> int:
    header, events = load_trace(directory)
    print(f"{directory}: {header.get('format')} run {header.get('run_id')} "
          f"status {header.get('status')} ({len(events)} events)")
    for job in (e for e in events if e["kind"] == "job"):
        jid = job["job_id"]
        pub = next((e for e in events if e["kind"] == "publication" and e["job_id"] == jid), None)
        sids = sorted({s for e in events if e["kind"] == "batch" and e["job_id"] == jid
                       for s in e["sids"]})
        requests = [e for e in events if e["kind"] == "request" and e["job_id"] == jid]
        parses = {e["request_id"]: e["outcome"] for e in events
                  if e["kind"] == "parse" and e["job_id"] == jid}
        print(f"  {jid}: {job['input_path']} -> {job['output_path']}")
        print(f"    sentence_idx: {sids[:20]}{' ...' if len(sids) > 20 else ''}")
        print(f"    requests: {len(requests)}; outcomes: "
              f"{ {r['request_id']: parses.get(r['request_id'], 'no parse record') for r in requests} }")
        print(f"    publication: {pub['status'] if pub else 'NOT RECORDED'}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--sentence-idx", type=int)
    parser.add_argument("--slot", type=int)
    parser.add_argument("--job", default=None, help="job id, when several jobs hold the sentence")
    parser.add_argument("--input", default=None, help="input file, instead of --job")
    parser.add_argument("--show-raw", action="store_true",
                        help="print the complete raw response text")
    parser.add_argument("--json", action="store_true", help="machine-readable report")
    parser.add_argument("--list", action="store_true", help="list jobs, requests and outcomes")
    args = parser.parse_args(argv)
    if args.list:
        return _list(args.trace_dir)
    if args.sentence_idx is None or args.slot is None:
        parser.error("--sentence-idx and --slot are required (or --list)")
    report = slot_report(args.trace_dir, args.sentence_idx, args.slot,
                         job_id=args.job, input_path=args.input)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_slot_report(report, show_raw=args.show_raw))
    return 1 if report.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
