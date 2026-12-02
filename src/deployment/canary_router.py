import hashlib
from typing import Dict


class CanaryTrafficRouter:
    """Deterministic hash-based traffic router for safe canary rollouts."""

    def __init__(self, canary_percentage: float = 10.0, salt: str = "v1") -> None:
        self.set_percentage(canary_percentage)
        self.salt = salt
        self.stats: Dict[str, int] = {"champion": 0, "canary": 0}

    def set_percentage(self, pct: float) -> None:
        if not (0.0 <= pct <= 100.0):
            raise ValueError("canary_percentage must be between 0 and 100")
        self.canary_percentage = float(pct)

    def bucket_for(self, entity_id: str) -> float:
        digest = hashlib.sha256(f"{self.salt}:{entity_id}".encode("utf-8")).hexdigest()
        return (int(digest[:8], 16) % 10000) / 100.0

    def route(self, entity_id: str) -> str:
        bucket = self.bucket_for(entity_id)
        target = "canary" if bucket < self.canary_percentage else "champion"
        self.stats[target] += 1
        return target

    def rollback(self) -> None:
        self.canary_percentage = 0.0
