from typing import Any, Callable


class CircuitBreakerPredictor:
    """Protects inference endpoints by tripping to a fast fallback after consecutive failures."""

    def __init__(
        self,
        primary_fn: Callable[[Any], Any],
        fallback_fn: Callable[[Any], Any],
        failure_threshold: int = 3,
    ) -> None:
        self.primary_fn = primary_fn
        self.fallback_fn = fallback_fn
        self.failure_threshold = max(1, failure_threshold)
        self.consecutive_failures: int = 0
        self.is_open: bool = False

    def predict(self, payload: Any) -> Any:
        if self.is_open:
            return self.fallback_fn(payload)
        try:
            res = self.primary_fn(payload)
            self.consecutive_failures = 0
            return res
        except Exception:  # noqa: BLE001
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.failure_threshold:
                self.is_open = True
            return self.fallback_fn(payload)

    def reset(self) -> None:
        self.consecutive_failures = 0
        self.is_open = False
