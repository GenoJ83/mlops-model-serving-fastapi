"""CLI benchmark for model accuracy vs. baseline and serving latency percentiles."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

from src.app.runtime import PropertyFeatures, ServingRuntime


def run_benchmark(iterations: int = 300, batch_size: int = 16, sample_file: str | None = None) -> dict:
    rt = ServingRuntime()
    if sample_file:
        raw = json.loads(pathlib.Path(sample_file).read_text(encoding="utf-8"))
        items = [PropertyFeatures(**row) for row in raw]
    else:
        items = [
            PropertyFeatures(1800 + (i % 10) * 150, 2 + (i % 4), 1.5 + (i % 3) * 0.5, 5.5 + (i % 4))
            for i in range(batch_size)
        ]

    t0 = time.perf_counter()
    for i in range(iterations):
        rt.predict_one(items[i % len(items)])
    single_elapsed_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    for _ in range(max(10, iterations // 4)):
        rt.predict_batch(items)
    batch_elapsed_s = time.perf_counter() - t1

    return {
        "model_version": rt.model.version,
        "validation_metrics": rt.model.metrics,
        "single_inference": {
            "iterations": iterations,
            "throughput_rps": round(iterations / max(single_elapsed_s, 1e-9), 1),
            **rt.latency_summary(),
        },
        "batch_inference": {
            "batch_size": len(items),
            "batches": max(10, iterations // 4),
            "items_per_sec": round((max(10, iterations // 4) * len(items)) / max(batch_elapsed_s, 1e-9), 1),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark MLOps Property Valuation serving runtime")
    parser.add_argument("--iterations", type=int, default=300, help="Number of single-item predictions")
    parser.add_argument("--batch-size", type=int, default=16, help="Micro-batch size")
    parser.add_argument("--input", type=str, default=None, help="Optional JSON sample batch path")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    args = parser.parse_args(argv)

    report = run_benchmark(iterations=args.iterations, batch_size=args.batch_size, sample_file=args.input)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        vm = report["validation_metrics"]
        si = report["single_inference"]
        bi = report["batch_inference"]
        print(f"MLOps Serving Benchmark ({report['model_version']})")
        print(f"  Validation R2         : {vm['r2']:.4f}")
        print(f"  Validation MAE        : ${vm['mae_usd']:,.2f} (vs mean baseline ${vm['mean_baseline_mae_usd']:,.2f}, -{vm['mae_improvement_pct']:.1f}%)")
        print(f"  Single Latency (p50/p95/p99): {si['p50_ms']:.4f} / {si['p95_ms']:.4f} / {si['p99_ms']:.4f} ms ({si['throughput_rps']:,.0f} req/s)")
        print(f"  Batch Throughput (x{bi['batch_size']}) : {bi['items_per_sec']:,.0f} items/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
