# MLOps Model Serving (FastAPI)

[![CI](https://github.com/GenoJ83/mlops-model-serving-fastapi/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/mlops-model-serving-fastapi/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Production-grade MLOps serving service for real-time and micro-batched property valuation built with **FastAPI**, **NumPy/SciPy**, **KS-test data drift detection**, and **Prometheus** observability.

## Key Capabilities

- **FastAPI Serving API (`src/app/main.py`)**: Modern `lifespan` startup, `GET /health`, `GET /ready`, `GET /model/info`, `POST /predict`, `POST /predict/batch`, `POST /drift/check`, and `GET /metrics` (Prometheus exposition format) with `X-Request-ID` and `X-Latency-Ms` headers.
- **Serving Runtime (`src/app/runtime.py`)**: Deterministic standardized Ridge regression model with exact JSON artifact round-trip, live `p50`/`p95`/`p99` latency tracking, and two-sample Kolmogorov-Smirnov feature drift checks against training distributions.
- **Reproducible Benchmark CLI (`mlops-bench`)**: Evaluates validation accuracy vs. mean baseline alongside single-item and micro-batch throughput.

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .

# Run serving & accuracy benchmark on sample payload
python -m src.cli.serve_benchmark --iterations 200 --input examples/sample_batch.json

# Launch API locally
uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

## Captured Benchmark Results (`v1.1.0`)

```text
MLOps Serving Benchmark (v1.1.0)
  Validation R2         : 0.9966
  Validation MAE        : $11,624.46 (vs mean baseline $212,892.74, -94.5%)
  Single Latency (p50/p95/p99): 0.0032 / 0.0149 / 0.0806 ms (234,949 req/s)
  Batch Throughput (x5) : 174,612 items/s
```

## Running Tests & Quality Gates

```bash
ruff check src/app/ src/cli/serve_benchmark.py tests/test_e2e_serving_api.py
mypy src/app/runtime.py src/cli/serve_benchmark.py
pytest --cov=src/app --cov-report=term-missing tests/
```
