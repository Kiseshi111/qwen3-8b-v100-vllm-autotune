#!/usr/bin/env python3
"""Summarize vllm bench JSON files into a wide TSV (same metrics as A10 perf JSON)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from vllm_bench_json import get_request_goodput

HEADER = (
    "tag\tfile\trequest_throughput\trequest_goodput\toutput_throughput\t"
    "p99_ttft_ms\tp99_tpot_ms\tp99_itl_ms\tcompleted\tfailed\n"
)


def row_from_json(path: Path, tag: str) -> str:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    def g(*keys, default=""):
        for k in keys:
            if k in data and data[k] is not None:
                return data[k]
        return default

    return "\t".join([
        tag,
        path.name,
        f"{float(g('request_throughput', default=0)):.4f}",
        f"{get_request_goodput(data) or 0:.4f}",
        f"{float(g('output_throughput', default=0)):.2f}",
        f"{float(g('p99_ttft_ms', default=0)):.1f}",
        f"{float(g('p99_tpot_ms', default=0)):.1f}",
        f"{float(g('p99_itl_ms', default=0)):.1f}",
        str(g("completed", default="")),
        str(g("failed", default="")),
    ]) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--perf-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", default="v100")
    p.add_argument(
        "--only",
        nargs="*",
        default=[
            "closed_c4.json",
            "closed_c8.json",
            "closed_c16.json",
            "open_r2.json",
            "open_r4.json",
        ],
    )
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [HEADER]
    for name in args.only:
        path = args.perf_dir / name
        if not path.is_file():
            continue
        lines.append(row_from_json(path, args.tag))
    args.out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {args.out} ({len(lines) - 1} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())