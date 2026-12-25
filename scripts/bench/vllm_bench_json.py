"""Helpers for vLLM benchmark_serving JSON (incl. v0.8.5 request_goodput: typo)."""

from __future__ import annotations


def get_request_goodput(data: dict) -> float | None:
    for key in ("request_goodput", "request_goodput:"):
        if key in data and data[key] is not None:
            return float(data[key])
    val = data.get("request_throughput")
    return float(val) if val is not None else None