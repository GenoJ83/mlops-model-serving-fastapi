"""Framework-independent production serving runtime with metrics, batching, and KS drift detection."""
from __future__ import annotations

import json
import math
import pathlib
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

FEATURE_NAMES = ("square_footage", "bedrooms", "bathrooms", "location_score")


@dataclass(frozen=True)
class PropertyFeatures:
    square_footage: int
    bedrooms: int
    bathrooms: float
    location_score: float

    def validate(self) -> None:
        if not (100 < self.square_footage < 20000):
            raise ValueError("square_footage must be between 101 and 19999")
        if not (1 <= self.bedrooms <= 12):
            raise ValueError("bedrooms must be between 1 and 12")
        if not (0.5 <= self.bathrooms <= 10.0):
            raise ValueError("bathrooms must be between 0.5 and 10.0")
        if not (0.0 <= self.location_score <= 10.0):
            raise ValueError("location_score must be between 0.0 and 10.0")

    def to_vector(self) -> np.ndarray:
        return np.array(
            [float(self.square_footage), float(self.bedrooms), float(self.bathrooms), float(self.location_score)],
            dtype=np.float64,
        )


def generate_synthetic_housing(n_samples: int = 1200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic housing dataset for reproducible training, drift checks, and benchmarks."""
    rng = np.random.default_rng(seed)
    sqft = rng.integers(650, 5200, size=n_samples).astype(np.float64)
    beds = rng.integers(1, 7, size=n_samples).astype(np.float64)
    baths = np.round(rng.uniform(1.0, 4.5, size=n_samples) * 2.0) / 2.0
    loc = np.round(rng.uniform(2.5, 9.8, size=n_samples), 2)
    X = np.column_stack([sqft, beds, baths, loc])
    noise = rng.normal(0.0, 14500.0, size=n_samples)
    y = 45000.0 + 185.0 * sqft + 24000.0 * beds + 19500.0 * baths + 31000.0 * loc + noise
    return X, np.maximum(50000.0, y)


class StandardizedRidgeModel:
    """Zero-dependency standardized L2 linear regressor with JSON serialization."""

    def __init__(
        self,
        alpha: float = 1.0,
        mean: np.ndarray | None = None,
        scale: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        bias: float = 0.0,
        version: str = "v1.1.0",
    ) -> None:
        self.alpha = alpha
        self.mean = mean
        self.scale = scale
        self.weights = weights
        self.bias = bias
        self.version = version
        self.metrics: dict[str, float] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> StandardizedRidgeModel:
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale = np.where(std > 1e-12, std, 1.0)
        Xs = (X - self.mean) / self.scale
        n_features = Xs.shape[1]
        y_mean = float(y.mean())
        yc = y - y_mean
        gram = Xs.T @ Xs + self.alpha * np.eye(n_features)
        self.weights = np.linalg.solve(gram, Xs.T @ yc)
        self.bias = y_mean
        return self

    def predict_matrix(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None or self.weights is None:
            raise RuntimeError("Model has not been fitted")
        Xs = (X - self.mean) / self.scale
        return Xs @ self.weights + self.bias

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
        preds = self.predict_matrix(X)
        residuals = y - preds
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        ss_res = float(np.sum(residuals ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        baseline_mae = float(np.mean(np.abs(y - y.mean())))
        self.metrics = {
            "r2": round(r2, 4),
            "mae_usd": round(mae, 2),
            "rmse_usd": round(rmse, 2),
            "mean_baseline_mae_usd": round(baseline_mae, 2),
            "mae_improvement_pct": round((1.0 - mae / max(baseline_mae, 1e-9)) * 100.0, 2),
        }
        return dict(self.metrics)

    def save_json(self, path: str | pathlib.Path) -> pathlib.Path:
        if self.mean is None or self.scale is None or self.weights is None:
            raise RuntimeError("Cannot save unfitted model")
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "alpha": self.alpha,
            "feature_names": list(FEATURE_NAMES),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "metrics": self.metrics,
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> StandardizedRidgeModel:
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        m = cls(
            alpha=float(data["alpha"]),
            mean=np.array(data["mean"], dtype=np.float64),
            scale=np.array(data["scale"], dtype=np.float64),
            weights=np.array(data["weights"], dtype=np.float64),
            bias=float(data["bias"]),
            version=str(data.get("version", "v1.1.0")),
        )
        m.metrics = {k: float(v) for k, v in data.get("metrics", {}).items()}
        return m


class ServingRuntime:
    """Stateful serving engine tracking request telemetry, latency histograms, and live KS drift."""

    def __init__(self, model: StandardizedRidgeModel | None = None, reference_X: np.ndarray | None = None) -> None:
        X_all, y_all = generate_synthetic_housing(n_samples=1200, seed=42)
        split = 960
        X_train, y_train = X_all[:split], y_all[:split]
        X_val, y_val = X_all[split:], y_all[split:]
        if model is None:
            model = StandardizedRidgeModel(alpha=1.0, version="v1.1.0").fit(X_train, y_train)
            model.evaluate(X_val, y_val)
        self.model = model
        self.reference_X = reference_X if reference_X is not None else X_train
        self.request_count = 0
        self.batch_item_count = 0
        self.error_count = 0
        self.latencies_ms: list[float] = []
        self.started_at = time.time()

    def predict_one(self, item: PropertyFeatures) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            item.validate()
            vec = item.to_vector().reshape(1, -1)
            price = float(self.model.predict_matrix(vec)[0])
        except Exception:
            self.error_count += 1
            raise
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.request_count += 1
        self.batch_item_count += 1
        self.latencies_ms.append(latency_ms)
        return {
            "predicted_price": round(max(0.0, price), 2),
            "model_version": self.model.version,
            "currency": "USD",
            "latency_ms": round(latency_ms, 4),
        }

    def predict_batch(self, items: list[PropertyFeatures]) -> dict[str, Any]:
        if not items:
            raise ValueError("Batch payload must contain at least one property")
        t0 = time.perf_counter()
        try:
            for it in items:
                it.validate()
            mat = np.vstack([it.to_vector() for it in items])
            preds = self.model.predict_matrix(mat)
        except Exception:
            self.error_count += 1
            raise
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.request_count += 1
        self.batch_item_count += len(items)
        self.latencies_ms.append(latency_ms)
        return {
            "predictions": [
                {"predicted_price": round(max(0.0, float(p)), 2), "model_version": self.model.version, "currency": "USD"}
                for p in preds
            ],
            "batch_size": len(items),
            "latency_ms": round(latency_ms, 4),
        }

    def check_drift(self, items: list[PropertyFeatures], alpha: float = 0.01) -> dict[str, Any]:
        if len(items) < 5:
            raise ValueError("At least 5 samples are required for a reliable KS drift check")
        mat = np.vstack([it.to_vector() for it in items])
        per_feature: dict[str, dict[str, Any]] = {}
        drifted_features: list[str] = []
        for idx, fname in enumerate(FEATURE_NAMES):
            ks_stat, p_val = stats.ks_2samp(self.reference_X[:, idx], mat[:, idx])
            is_drifted = bool(p_val < alpha)
            if is_drifted:
                drifted_features.append(fname)
            per_feature[fname] = {
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 6),
                "drifted": is_drifted,
            }
        return {
            "sample_count": len(items),
            "alpha": alpha,
            "drift_detected": len(drifted_features) > 0,
            "drifted_features": drifted_features,
            "features": per_feature,
        }

    def latency_summary(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}
        arr = np.array(self.latencies_ms, dtype=np.float64)
        return {
            "p50_ms": round(float(np.percentile(arr, 50)), 4),
            "p95_ms": round(float(np.percentile(arr, 95)), 4),
            "p99_ms": round(float(np.percentile(arr, 99)), 4),
            "mean_ms": round(float(np.mean(arr)), 4),
        }

    def render_prometheus_metrics(self) -> str:
        lat = self.latency_summary()
        uptime_s = round(max(0.0, time.time() - self.started_at), 2)
        r2 = self.model.metrics.get("r2", math.nan)
        lines = [
            "# HELP mlops_prediction_requests_total Total inference HTTP/runtime requests",
            "# TYPE mlops_prediction_requests_total counter",
            f'mlops_prediction_requests_total{{version="{self.model.version}"}} {self.request_count}',
            "# HELP mlops_prediction_items_total Total property items scored",
            "# TYPE mlops_prediction_items_total counter",
            f'mlops_prediction_items_total{{version="{self.model.version}"}} {self.batch_item_count}',
            "# HELP mlops_prediction_errors_total Total failed inference requests",
            "# TYPE mlops_prediction_errors_total counter",
            f'mlops_prediction_errors_total{{version="{self.model.version}"}} {self.error_count}',
            "# HELP mlops_inference_latency_p95_ms P95 inference latency in milliseconds",
            "# TYPE mlops_inference_latency_p95_ms gauge",
            f'mlops_inference_latency_p95_ms{{version="{self.model.version}"}} {lat["p95_ms"]}',
            "# HELP mlops_service_uptime_seconds Process uptime in seconds",
            "# TYPE mlops_service_uptime_seconds gauge",
            f"mlops_service_uptime_seconds {uptime_s}",
        ]
        if not math.isnan(r2):
            lines.extend([
                "# HELP mlops_model_validation_r2 Validation R2 score of active model",
                "# TYPE mlops_model_validation_r2 gauge",
                f'mlops_model_validation_r2{{version="{self.model.version}"}} {r2}',
            ])
        return "\n".join(lines) + "\n"
