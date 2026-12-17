# MLOps Model Serving Service (FastAPI)

[![CI](https://github.com/GenoJ83/mlops-model-serving-fastapi/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/mlops-model-serving-fastapi/actions)
[![Release](https://img.shields.io/badge/release-v1.1.0-brightgreen)](https://github.com/GenoJ83/mlops-model-serving-fastapi/releases/tag/v1.1.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-ready **Machine Learning Model Serving** platform built with **FastAPI**, **NumPy/SciPy**, **Pydantic v2**, and **Prometheus** observability. It pairs real-time and micro-batched inference with live **Kolmogorov-Smirnov (KS) feature drift monitoring**, deterministic JSON model serialization, request-scoped latency headers, and an automated throughput/accuracy benchmark CLI.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Key Capabilities](#key-capabilities)
- [Installation & Setup](#installation--setup)
- [Quickstart & API Examples](#quickstart--api-examples)
- [REST API Reference](#rest-api-reference)
- [CLI Benchmark & Captured Metrics](#cli-benchmark--captured-metrics)
- [Observability & Prometheus Metrics](#observability--prometheus-metrics)
- [Project Structure](#project-structure)
- [Testing, Linting & CI Quality Gates](#testing-linting--ci-quality-gates)
- [Contributing & Security](#contributing--security)

---

## Architecture Overview

```mermaid
flowchart LR
    Client["Client / Upstream Service"] -->|"POST /predict or /predict/batch"| API["FastAPI Gateway (src/app/main.py)"]
    Client -->|"POST /drift/check"| API
    Prom["Prometheus Scraper"] -->|"GET /metrics"| API
    API -->|"Pydantic v2 Validation"| Runtime["ServingRuntime (src/app/runtime.py)"]
    Runtime --> Model["StandardizedRidgeModel (JSON / Joblib)"]
    Runtime --> Drift["Two-Sample KS Drift Monitor (scipy.stats)"]
    Runtime --> Telemetry["Latency Histogram & Counters (p50/p95/p99)"]
    Telemetry --> API
```

The serving engine cleanly separates **framework-agnostic ML runtime logic** (`src/app/runtime.py`) from the **FastAPI HTTP transport layer** (`src/app/main.py`). This enables sub-millisecond in-process benchmarking, deterministic unit testing without spinning up sockets, and full end-to-end HTTP verification via `TestClient`.

---

## Key Capabilities

- **Modern FastAPI Lifespan & Strict Contracts**: Uses FastAPI's `lifespan` context manager (no deprecated startup hooks) and strict Pydantic v2 field bounds (`square_footage`, `bedrooms`, `bathrooms`, `location_score`), automatically rejecting malformed inputs with `HTTP 422`.
- **Single & Micro-Batched Inference**: Supports both low-latency point predictions (`POST /predict`) and vectorized batch scoring (`POST /predict/batch`, up to 256 items per request) with per-request `X-Request-ID` and `X-Latency-Ms` response headers.
- **Live Feature Drift Detection (`POST /drift/check`)**: Executes two-sample Kolmogorov-Smirnov tests (`scipy.stats.ks_2samp`) comparing incoming production feature distributions against the training reference matrix at configurable significance level $\alpha$.
- **Exact JSON Model Serialization**: `StandardizedRidgeModel.save_json()` / `load_json()` persists feature standardization statistics (`mean`, `scale`), L2 weights, bias, version metadata, and validation metrics for zero-pickle portability and exact round-trip reproducibility.
- **Prometheus Telemetry (`GET /metrics`)**: Exposes request counters, scored item counts, error totals, rolling `p95` inference latency, service uptime, and active model validation $R^2$.
- **Extended MLOps Tooling**: Includes experiment tracking (`src/experiments/`), probability calibration & conformal prediction (`src/calibration/`), canary/shadow routing & A/B testing (`src/deployment/`), and domain serving guards (`src/domain_extensions/`).

---

## Installation & Setup

### Local Python Environment

```bash
git clone https://github.com/GenoJ83/mlops-model-serving-fastapi.git
cd mlops-model-serving-fastapi

python3 -m venv .venv
source .venv/bin/activate

# Install core runtime + serving stack
pip install -r requirements.txt
pip install -e ".[dev]"
```

### Docker Compose

```bash
docker compose up --build
```

---

## Quickstart & API Examples

### 1. Start the Serving API

```bash
uvicorn src.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2. Query Health, Readiness & Model Metadata

```bash
curl -s http://localhost:8000/health | jq
curl -s http://localhost:8000/ready | jq
curl -s http://localhost:8000/model/info | jq
```

### 3. Single & Batch Valuation Requests

```bash
# Single property prediction
curl -i -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"square_footage": 2400, "bedrooms": 4, "bathrooms": 2.5, "location_score": 8.6}'

# Micro-batched prediction
curl -s -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"square_footage": 1450, "bedrooms": 2, "bathrooms": 1.5, "location_score": 7.2},
      {"square_footage": 3350, "bedrooms": 5, "bathrooms": 3.5, "location_score": 9.1}
    ]
  }' | jq
```

### 4. Online Feature Drift Check

```bash
curl -s -X POST http://localhost:8000/drift/check \
  -H "Content-Type: application/json" \
  -d '{"alpha": 0.01, "items": [ ... 5+ property payloads ... ]}' | jq
```

---

## REST API Reference

| Method | Endpoint | Purpose | Response Headers / Notes |
|---|---|---|---|
| `GET` | `/health` | Liveness probe returning active model version | `200 OK` |
| `GET` | `/ready` | Readiness probe with served request counter | `200 OK` |
| `GET` | `/model/info` | Active model version, validation metrics, and latency percentiles | `200 OK` |
| `POST` | `/predict` | Single-item valuation with strict Pydantic validation | `X-Request-ID`, `X-Latency-Ms`; `422` on invalid input |
| `POST` | `/predict/batch` | Vectorized batch scoring (`1..256` items) | `X-Request-ID`, `X-Latency-Ms` |
| `POST` | `/drift/check` | Per-feature two-sample KS drift check (`>= 5` samples) | Returns `drift_detected`, `drifted_features`, and p-values |
| `GET` | `/metrics` | Prometheus text exposition metrics | `text/plain` |

### Input Feature Schema (`PropertyPredictionInput`)

| Field | Type | Validation Bounds | Description |
|---|---|---|---|
| `square_footage` | `int` | `100 < x < 20000` | Gross interior area in sq ft |
| `bedrooms` | `int` | `1 <= x <= 12` | Bedroom count |
| `bathrooms` | `float` | `0.5 <= x <= 10.0` | Bathroom count (half-bath increments) |
| `location_score` | `float` | `0.0 <= x <= 10.0` | Neighborhood & amenity index |

---

## CLI Benchmark & Captured Metrics

Run the reproducible accuracy and latency benchmark against `examples/sample_batch.json`:

```bash
# Human-readable summary
python -m src.cli.serve_benchmark --iterations 200 --input examples/sample_batch.json

# Structured JSON output (for CI latency regression checks)
python -m src.cli.serve_benchmark --iterations 200 --input examples/sample_batch.json --json
```

### Captured Output (`v1.1.0`)

```text
MLOps Serving Benchmark (v1.1.0)
  Validation R2         : 0.9966
  Validation MAE        : $11,624.46 (vs mean baseline $212,892.74, -94.5%)
  Single Latency (p50/p95/p99): 0.0032 / 0.0149 / 0.0806 ms (234,949 req/s)
  Batch Throughput (x5) : 174,612 items/s
```

---

## Observability & Prometheus Metrics

Sample scrape from `GET /metrics`:

```prometheus
# HELP mlops_prediction_requests_total Total inference HTTP/runtime requests
# TYPE mlops_prediction_requests_total counter
mlops_prediction_requests_total{version="v1.1.0"} 128
# HELP mlops_prediction_items_total Total property items scored
# TYPE mlops_prediction_items_total counter
mlops_prediction_items_total{version="v1.1.0"} 412
# HELP mlops_inference_latency_p95_ms P95 inference latency in milliseconds
# TYPE mlops_inference_latency_p95_ms gauge
mlops_inference_latency_p95_ms{version="v1.1.0"} 0.0149
# HELP mlops_model_validation_r2 Validation R2 score of active model
# TYPE mlops_model_validation_r2 gauge
mlops_model_validation_r2{version="v1.1.0"} 0.9966
```

---

## Project Structure

```text
mlops-model-serving-fastapi/
├── .github/
│   ├── ISSUE_TEMPLATE/         # Bug report & feature request forms
│   └── workflows/ci.yml        # Python 3.10–3.12 matrix (Ruff, Mypy, Pytest + Coverage)
├── examples/
│   └── sample_batch.json       # Realistic 5-property inference fixture
├── src/
│   ├── app/
│   │   ├── main.py             # FastAPI gateway & endpoints
│   │   ├── runtime.py          # StandardizedRidgeModel, ServingRuntime, KS drift & Prometheus
│   │   ├── batch_worker.py     # Async micro-batching helpers
│   │   └── explainer.py        # Feature attribution helper
│   ├── cli/
│   │   └── serve_benchmark.py  # Reproducible accuracy & throughput CLI (`mlops-bench`)
│   ├── schemas/                # Strict Pydantic v2 contracts
│   ├── registry/               # Model metadata registry
│   ├── monitoring/             # Offline drift & telemetry utilities
│   ├── calibration/            # Conformal prediction, ECE, OOD & fairness audits
│   └── deployment/             # Canary router, shadow runner, bandits & A/B stats
├── tests/
│   ├── test_e2e_serving_api.py # Runtime, serialization, drift, CLI & FastAPI TestClient E2E
│   └── test_api.py             # Backward-compatible API smoke tests
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Testing, Linting & CI Quality Gates

Every push and pull request is verified across **Python 3.10, 3.11, and 3.12** in GitHub Actions:

```bash
# Static linting
ruff check src/app/ src/cli/serve_benchmark.py tests/test_e2e_serving_api.py

# Static type checking
mypy src/app/runtime.py src/cli/serve_benchmark.py

# Full unit + E2E test suite with line coverage
PYTHONPATH=. pytest --cov=src/app --cov-report=term-missing tests/
```

---

## Contributing & Security

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- Report security issues privately according to [SECURITY.md](SECURITY.md).
- Licensed under the [MIT License](LICENSE).
