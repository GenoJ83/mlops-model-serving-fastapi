"""End-to-end tests for ServingRuntime, serialization, KS drift, CLI benchmark, and FastAPI HTTP routes."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from src.app.runtime import PropertyFeatures, ServingRuntime, StandardizedRidgeModel


def test_runtime_single_batch_and_prometheus_metrics():
    rt = ServingRuntime()
    assert rt.model.metrics["r2"] > 0.95
    assert rt.model.metrics["mae_improvement_pct"] > 80.0

    one = rt.predict_one(PropertyFeatures(2200, 3, 2.5, 8.2))
    assert one["predicted_price"] > 400000.0
    assert one["currency"] == "USD"

    batch = rt.predict_batch([
        PropertyFeatures(1200, 2, 1.0, 6.0),
        PropertyFeatures(3600, 5, 3.5, 9.4),
    ])
    assert batch["batch_size"] == 2
    assert batch["predictions"][1]["predicted_price"] > batch["predictions"][0]["predicted_price"]

    prom = rt.render_prometheus_metrics()
    assert "mlops_prediction_requests_total" in prom
    assert "mlops_inference_latency_p95_ms" in prom


def test_model_json_serialization_roundtrip_is_exact(tmp_path):
    rt = ServingRuntime()
    artifact = rt.model.save_json(tmp_path / "model.json")
    reloaded = StandardizedRidgeModel.load_json(artifact)
    sample = PropertyFeatures(2500, 4, 2.5, 7.8)
    p1 = float(rt.model.predict_matrix(sample.to_vector().reshape(1, -1))[0])
    p2 = float(reloaded.predict_matrix(sample.to_vector().reshape(1, -1))[0])
    assert abs(p1 - p2) < 1e-9


def test_ks_drift_detector_flags_shifted_payloads():
    rt = ServingRuntime()
    shifted = [PropertyFeatures(18000, 11, 9.0, 0.2) for _ in range(15)]
    res = rt.check_drift(shifted, alpha=0.01)
    assert res["drift_detected"] is True
    assert "square_footage" in res["drifted_features"]


def test_serve_benchmark_cli_json_output():
    proc = subprocess.run(
        [sys.executable, "-m", "src.cli.serve_benchmark", "--iterations", "40", "--input", "examples/sample_batch.json", "--json"],
        capture_output=True, text=True, check=True,
    )
    data = json.loads(proc.stdout)
    assert data["validation_metrics"]["r2"] > 0.95
    assert data["single_inference"]["iterations"] == 40


def test_fastapi_http_endpoints_end_to_end():
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from src.app.main import app

    assert fastapi is not None
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "healthy"
        assert client.get("/ready").json()["ready"] is True
        assert client.get("/model/info").status_code == 200

        r = client.post("/predict", json={"square_footage": 2100, "bedrooms": 3, "bathrooms": 2.0, "location_score": 8.0})
        assert r.status_code == 200
        assert "X-Request-ID" in r.headers
        assert r.json()["predicted_price"] > 300000.0

        # Invalid payload -> 422
        bad = client.post("/predict", json={"square_footage": 50, "bedrooms": 0, "bathrooms": 0.1, "location_score": 15.0})
        assert bad.status_code == 422

        rb = client.post("/predict/batch", json={"items": [
            {"square_footage": 1500, "bedrooms": 2, "bathrooms": 1.5, "location_score": 6.5},
            {"square_footage": 3000, "bedrooms": 4, "bathrooms": 3.0, "location_score": 9.0},
        ]})
        assert rb.status_code == 200
        assert rb.json()["batch_size"] == 2

        rd = client.post("/drift/check", json={"items": [
            {"square_footage": 16000, "bedrooms": 10, "bathrooms": 8.0, "location_score": 0.5}
            for _ in range(8)
        ]})
        assert rd.status_code == 200
        assert rd.json()["drift_detected"] is True

        rm = client.get("/metrics")
        assert rm.status_code == 200
        assert "mlops_prediction_requests_total" in rm.text
