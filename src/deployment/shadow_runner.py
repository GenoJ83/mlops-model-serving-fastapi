import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ShadowRecord:
    champion_output: Any
    challenger_output: Optional[Any]
    matched: bool
    champion_ms: float
    challenger_ms: float
    challenger_error: Optional[str] = None


class ShadowDeploymentRunner:
    """Executes champion and challenger predictors side-by-side without impacting live output."""

    def __init__(
        self,
        champion_fn: Callable[[Any], Any],
        challenger_fn: Callable[[Any], Any],
        comparator: Optional[Callable[[Any, Any], bool]] = None,
    ) -> None:
        self.champion_fn = champion_fn
        self.challenger_fn = challenger_fn
        self.comparator = comparator or (lambda a, b: a == b)
        self.records: List[ShadowRecord] = []

    def invoke(self, payload: Any) -> Any:
        t0 = time.perf_counter()
        champ_out = self.champion_fn(payload)
        champ_ms = (time.perf_counter() - t0) * 1000.0

        chall_out: Optional[Any] = None
        chall_err: Optional[str] = None
        matched = False
        t1 = time.perf_counter()
        try:
            chall_out = self.challenger_fn(payload)
            matched = bool(self.comparator(champ_out, chall_out))
        except Exception as exc:  # noqa: BLE001 - isolate shadow failures from production path
            chall_err = str(exc)
        chall_ms = (time.perf_counter() - t1) * 1000.0

        self.records.append(
            ShadowRecord(
                champion_output=champ_out,
                challenger_output=chall_out,
                matched=matched,
                champion_ms=champ_ms,
                challenger_ms=chall_ms,
                challenger_error=chall_err,
            )
        )
        return champ_out

    def summary(self) -> Dict[str, float]:
        total = len(self.records)
        if total == 0:
            return {"total": 0, "agreement_rate": 1.0, "error_rate": 0.0, "avg_latency_delta_ms": 0.0}
        agreements = sum(1 for r in self.records if r.matched)
        errors = sum(1 for r in self.records if r.challenger_error is not None)
        avg_delta = sum(r.challenger_ms - r.champion_ms for r in self.records) / total
        return {
            "total": total,
            "agreement_rate": round(agreements / total, 4),
            "error_rate": round(errors / total, 4),
            "avg_latency_delta_ms": round(avg_delta, 4),
        }
