#!/usr/bin/env python3
"""Side-by-side A10 vs V100 perf JSON (same filenames under results/perf/)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
from vllm_bench_json import get_request_goodput

BENCH_FILES = [
    "closed_c4.json",
    "closed_c8.json",
    "closed_c16.json",
    "open_r2.json",
    "open_r4.json",
]

HEADER = (
    "bench_file\t"
    "a10_out_tok_s\tv100_out_tok_s\tdelta_pct\t"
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
    p.add_argument(
        "--a10-open-map",
        default="sla_r2p0.json:open_r2.json,r0_baseline.json:open_r4.json",
        help="Map v100 open_r* to a10 sla_r* files when open_r* missing on A10 side",
    )
    args = p.parse_args()
    open_map: dict[str, str] = {}
    for pair in args.a10_open_map.split(","):
        if ":" in pair:
            a, b = pair.split(":", 1)
            open_map[b.strip()] = a.strip()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [HEADER]
    for name in BENCH_FILES:
        a10_name = open_map.get(name, name)
        a10 = load_metrics(args.a10_perf / a10_name)
        v100 = load_metrics(args.v100_perf / name)
        if not a10 and not v100:
            continue
        if not v100:
            v100 = None
        a10_ot = a10["output_throughput"] if a10 else 0.0
        v100_ot = v100["output_throughput"] if v100 else 0.0
        delta = ((v100_ot - a10_ot) / a10_ot * 100.0) if a10_ot > 0 and v100 else 0.0
        rows.append("\t".join([
            name,
            f"{a10_ot:.2f}" if a10 else "-",
            f"{v100_ot:.2f}" if v100 else "-",
            f"{delta:.1f}" if a10 and v100 else "-",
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