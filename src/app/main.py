"""Production FastAPI application with health, readiness, batch inference, KS drift checks, and Prometheus metrics."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from src.app.runtime import PropertyFeatures, ServingRuntime
from src.schemas.prediction_schema import PropertyPredictionInput, PropertyPredictionOutput

runtime: ServingRuntime | None = None


def get_runtime() -> ServingRuntime:
    global runtime
    if runtime is None:
        runtime = ServingRuntime()
    return runtime


def get_model():
    """Backward-compatible helper returning the active fitted valuation model."""
    return get_runtime().model


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_runtime()
    yield


class BatchPredictionInput(BaseModel):
    items: list[PropertyPredictionInput] = Field(..., min_length=1, max_length=256)


class DriftCheckInput(BaseModel):
    items: list[PropertyPredictionInput] = Field(..., min_length=5, max_length=2000)
    alpha: float = Field(default=0.01, gt=0.0, lt=0.5)


app = FastAPI(
    title="MLOps Property Valuation Service",
    version="1.1.0",
    description="Real-time & micro-batched ML serving with KS drift monitoring and Prometheus metrics.",
    lifespan=lifespan,
)


def _to_features(p: PropertyPredictionInput) -> PropertyFeatures:
    return PropertyFeatures(
        square_footage=p.square_footage,
        bedrooms=p.bedrooms,
        bathrooms=p.bathrooms,
        location_score=p.location_score,
    )


@app.get("/health")
def health() -> dict[str, Any]:
    rt = get_runtime()
    return {"status": "healthy", "model_version": rt.model.version}


@app.get("/ready")
def ready() -> dict[str, Any]:
    rt = get_runtime()
    return {
        "ready": True,
        "model_version": rt.model.version,
        "requests_served": rt.request_count,
    }


@app.get("/model/info")
def model_info() -> dict[str, Any]:
    rt = get_runtime()
    return {
        "model_version": rt.model.version,
        "metrics": rt.model.metrics,
        "latency": rt.latency_summary(),
    }


@app.post("/predict", response_model=PropertyPredictionOutput)
def predict(payload: PropertyPredictionInput, response: Response) -> PropertyPredictionOutput:
    rt = get_runtime()
    res = rt.predict_one(_to_features(payload))
    response.headers["X-Request-ID"] = uuid.uuid4().hex[:12]
    response.headers["X-Latency-Ms"] = str(res["latency_ms"])
    return PropertyPredictionOutput(
        predicted_price=res["predicted_price"],
        model_version=res["model_version"],
        currency=res["currency"],
    )


@app.post("/predict/batch")
def predict_batch(payload: BatchPredictionInput, response: Response) -> dict[str, Any]:
    rt = get_runtime()
    res = rt.predict_batch([_to_features(item) for item in payload.items])
    response.headers["X-Request-ID"] = uuid.uuid4().hex[:12]
    response.headers["X-Latency-Ms"] = str(res["latency_ms"])
    return res


@app.post("/drift/check")
def drift_check(payload: DriftCheckInput) -> dict[str, Any]:
    rt = get_runtime()
    try:
        return rt.check_drift([_to_features(item) for item in payload.items], alpha=payload.alpha)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    return get_runtime().render_prometheus_metrics()
