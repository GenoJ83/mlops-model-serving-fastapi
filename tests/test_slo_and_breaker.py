from src.domain_extensions.circuit_breaker import CircuitBreakerPredictor
from src.domain_extensions.slo_monitor import SLOBurnRateMonitor


def test_slo_burn_rate():
    mon = SLOBurnRateMonitor(target_availability=0.99, latency_budget_ms=50.0)
    res = mon.evaluate([20.0, 30.0, 75.0, 25.0], errors=0)
    assert res["slo_violation_rate"] == 0.25
    assert res["burn_rate"] == 25.0


def test_circuit_breaker_trips_and_recovers():
    def flaky(x):
        raise RuntimeError("timeout")

    cb = CircuitBreakerPredictor(flaky, lambda x: -1, failure_threshold=2)
    assert cb.predict(5) == -1 and not cb.is_open
    assert cb.predict(5) == -1 and cb.is_open
    cb.reset()
    assert not cb.is_open
