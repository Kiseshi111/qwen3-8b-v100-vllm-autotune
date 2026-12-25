#!/usr/bin/env python3
"""Label open-loop FP16 JSON as keep/discard vs frozen SLO and list max goodput among keep rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from vllm_bench_json import get_request_goodput

OPEN_FILES = [
    ("1.0", "open_r1p0.json"),
    ("1.25", "open_r1p25.json"),
    ("1.5", "open_r1p5.json"),
    ("1.75", "open_r1p75.json"),
    ("2.0", "open_r2.json"),
    ("2.5", "open_r2p5.json"),
    ("4.0", "open_r4.json"),
]

HEADER = (
    "req_rate\tfile\tgoodput\tp99_ttft_ms\tp99_tpot_ms\t"
    "status\tttft_slo_ms\ttpot_slo_ms\n"
)


def status(ttft: float, tpot: float, ttft_slo: float, tpot_slo: float) -> str:
    if ttft <= ttft_slo and tpot <= tpot_slo:
        return "keep"
    return "discard"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--perf-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ttft-slo-ms", type=float, default=2000.0)
    p.add_argument("--tpot-slo-ms", type=float, default=80.0)
    args = p.parse_args()

    rows = [HEADER]
    best_rate = ""
    best_gp = -1.0

    for rate, name in OPEN_FILES:
        path = args.perf_dir / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        gp = get_request_goodput(data) or 0.0
        ttft = float(data.get("p99_ttft_ms") or 0)
        tpot = float(data.get("p99_tpot_ms") or 0)
        st = status(ttft, tpot, args.ttft_slo_ms, args.tpot_slo_ms)
        if st == "keep" and gp > best_gp:
            best_gp = gp
            best_rate = rate
        rows.append(
            "\t".join([
                rate,
                name,
                f"{gp:.4f}",
                f"{ttft:.1f}",
                f"{tpot:.1f}",
                st,
                f"{args.ttft_slo_ms:.0f}",
                f"{args.tpot_slo_ms:.0f}",
            ])
            + "\n"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(rows), encoding="utf-8")
    print(f"Wrote {args.out} ({len(rows) - 1} rows)")
    if best_rate:
        print(f"best_keep_req_rate={best_rate} goodput={best_gp:.4f}")
    else:
        print("best_keep_req_rate=none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())