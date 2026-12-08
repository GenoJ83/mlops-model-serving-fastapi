from typing import Dict, Sequence


class SLOBurnRateMonitor:
    """Evaluates latency and availability SLO error-budget consumption and burn rate."""

    def __init__(self, target_availability: float = 0.999, latency_budget_ms: float = 100.0) -> None:
        self.target_availability = target_availability
        self.latency_budget_ms = latency_budget_ms

    def evaluate(self, latencies_ms: Sequence[float], errors: int) -> Dict[str, float]:
        total = len(latencies_ms)
        if total == 0:
            return {"error_rate": 0.0, "slo_violation_rate": 0.0, "burn_rate": 0.0}
        slow = sum(1 for x in latencies_ms if x > self.latency_budget_ms)
        bad = min(total, errors + slow)
        bad_rate = bad / total
        budget = max(1.0 - self.target_availability, 1e-6)
        return {
            "error_rate": round(errors / total, 6),
            "slo_violation_rate": round(bad_rate, 6),
            "burn_rate": round(bad_rate / budget, 3),
        }
