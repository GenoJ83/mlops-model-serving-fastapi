from typing import Any, Optional


class EarlyStoppingMonitor:
    """Tracks validation metrics across epochs and triggers early stopping."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4, mode: str = "min") -> None:
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = patience
        self.min_delta = abs(min_delta)
        self.mode = mode
        self.best_score: Optional[float] = None
        self.best_epoch: int = -1
        self.best_state: Optional[Any] = None
        self.bad_epochs: int = 0
        self.should_stop: bool = False

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(self, epoch: int, score: float, state: Optional[Any] = None) -> bool:
        """Update monitor with epoch score. Returns True if training should stop."""
        if self._is_improvement(score):
            self.best_score = float(score)
            self.best_epoch = epoch
            self.best_state = state
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
        return self.should_stop
