#!/usr/bin/env python3
"""A10 vs V100 AWQ perf JSON side-by-side for open-loop签收档位."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from vllm_bench_json import get_request_goodput

QUANT_FILES = [
    "quant_awq_r3p0.json",
    "quant_awq_r4p0.json",
    "quant_awq_r4p5.json",
    "quant_awq_r5p0.json",
]

HEADER = (
    "bench_file\t"
    "a10_out_tok_s\tv100_out_tok_s\t"
    "a10_goodput_rps\tv100_goodput_rps\t"
    "a10_ttft_p99_ms\tv100_ttft_p99_ms\t"
    "a10_tpot_p99_ms\tv100_tpot_p99_ms\n"
)


def load_metrics(path: Path) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    gp = get_request_goodput(data)
    return {
        "output_throughput": float(data.get("output_throughput") or 0),
        "request_goodput": gp if gp is not None else 0.0,
        "p99_ttft_ms": float(data.get("p99_ttft_ms") or 0),
        "p99_tpot_ms": float(data.get("p99_tpot_ms") or 0),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--a10-perf",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "a10_cuda_autotune" / "results" / "perf",
    )
    p.add_argument("--v100-perf", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [HEADER]
    for name in QUANT_FILES:
        a10 = load_metrics(args.a10_perf / name)
        v100 = load_metrics(args.v100_perf / name)
        if not a10 and not v100:
            continue
        rows.append("\t".join([
            name,
            f"{a10['output_throughput']:.2f}" if a10 else "-",
            f"{v100['output_throughput']:.2f}" if v100 else "-",
            f"{a10['request_goodput']:.3f}" if a10 else "-",
            f"{v100['request_goodput']:.3f}" if v100 else "-",
            f"{a10['p99_ttft_ms']:.1f}" if a10 else "-",
            f"{v100['p99_ttft_ms']:.1f}" if v100 else "-",
            f"{a10['p99_tpot_ms']:.1f}" if a10 else "-",
            f"{v100['p99_tpot_ms']:.1f}" if v100 else "-",
        ]) + "\n")
    args.out.write_text("".join(rows), encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())