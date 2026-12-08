import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class MetricPoint:
    step: int
    value: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class ExperimentRun:
    run_id: str
    experiment_name: str
    params: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)
    metrics: Dict[str, List[MetricPoint]] = field(default_factory=dict)
    artifacts: List[str] = field(default_factory=list)
    status: str = "RUNNING"
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None

    def latest_metric(self, name: str) -> Optional[float]:
        series = self.metrics.get(name)
        if not series:
            return None
        return series[-1].value

    def best_metric(self, name: str, maximize: bool = True) -> Optional[float]:
        series = self.metrics.get(name)
        if not series:
            return None
        values = [pt.value for pt in series]
        return max(values) if maximize else min(values)


class ExperimentTracker:
    """In-memory and JSON-serializable ML experiment tracker."""

    def __init__(self, experiment_name: str) -> None:
        self.experiment_name = experiment_name
        self._runs: Dict[str, ExperimentRun] = {}

    def start_run(
        self,
        params: Optional[Dict[str, Any]] = None,
        tags: Optional[Dict[str, str]] = None,
        run_id: Optional[str] = None,
    ) -> ExperimentRun:
        rid = run_id or uuid.uuid4().hex[:12]
        run = ExperimentRun(
            run_id=rid,
            experiment_name=self.experiment_name,
            params=dict(params or {}),
            tags=dict(tags or {}),
        )
        self._runs[rid] = run
        return run

    def log_param(self, run_id: str, key: str, value: Any) -> None:
        self._get(run_id).params[key] = value

    def log_metric(self, run_id: str, name: str, value: float, step: Optional[int] = None) -> None:
        run = self._get(run_id)
        series = run.metrics.setdefault(name, [])
        resolved_step = step if step is not None else len(series)
        series.append(MetricPoint(step=resolved_step, value=float(value)))

    def log_artifact(self, run_id: str, artifact_path: str) -> None:
        run = self._get(run_id)
        if artifact_path not in run.artifacts:
            run.artifacts.append(artifact_path)

    def end_run(self, run_id: str, status: str = "COMPLETED") -> ExperimentRun:
        run = self._get(run_id)
        run.status = status
        run.ended_at = time.time()
        return run

    def get_run(self, run_id: str) -> ExperimentRun:
        return self._get(run_id)

    def list_runs(self, status: Optional[str] = None) -> List[ExperimentRun]:
        runs = list(self._runs.values())
        if status is not None:
            runs = [r for r in runs if r.status == status]
        return runs

    def get_best_run(self, metric_name: str, maximize: bool = True) -> Optional[ExperimentRun]:
        candidates = [
            (r, r.best_metric(metric_name, maximize=maximize))
            for r in self._runs.values()
        ]
        valid = [(r, val) for r, val in candidates if val is not None]
        if not valid:
            return None
        return max(valid, key=lambda pair: pair[1])[0] if maximize else min(valid, key=lambda pair: pair[1])[0]

    def export_json(self) -> str:
        payload = {
            "experiment_name": self.experiment_name,
            "runs": {rid: asdict(run) for rid, run in self._runs.items()},
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    def _get(self, run_id: str) -> ExperimentRun:
        if run_id not in self._runs:
            raise KeyError(f"Unknown run_id: {run_id}")
        return self._runs[run_id]
