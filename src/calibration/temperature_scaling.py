import math
from typing import List, Sequence


def softmax(logits: Sequence[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [x / temperature for x in logits]
    max_val = max(scaled)
    exps = [math.exp(x - max_val) for x in scaled]
    denom = sum(exps)
    return [e / denom for e in exps]


class TemperatureScaler:
    """Post-hoc temperature scaling calibrator minimizing multi-class NLL via golden-section search."""

    def __init__(self, t_min: float = 0.05, t_max: float = 10.0) -> None:
        self.t_min = t_min
        self.t_max = t_max
        self.temperature: float = 1.0

    @staticmethod
    def nll_loss(logits_batch: Sequence[Sequence[float]], labels: Sequence[int], temperature: float) -> float:
        total = 0.0
        for logits, label in zip(logits_batch, labels):
            probs = softmax(logits, temperature=temperature)
            p = max(probs[label], 1e-12)
            total -= math.log(p)
        return total / max(1, len(labels))

    def fit(self, logits_batch: Sequence[Sequence[float]], labels: Sequence[int], iterations: int = 40) -> float:
        if not logits_batch or len(logits_batch) != len(labels):
            raise ValueError("logits_batch and labels must be non-empty and equal length")
        gr = (math.sqrt(5.0) + 1.0) / 2.0
        a, b = self.t_min, self.t_max
        c = b - (b - a) / gr
        d = a + (b - a) / gr
        for _ in range(iterations):
            if self.nll_loss(logits_batch, labels, c) < self.nll_loss(logits_batch, labels, d):
                b = d
            else:
                a = c
            c = b - (b - a) / gr
            d = a + (b - a) / gr
        self.temperature = round((a + b) / 2.0, 6)
        return self.temperature

    def predict_proba(self, logits_batch: Sequence[Sequence[float]]) -> List[List[float]]:
        return [softmax(logits, temperature=self.temperature) for logits in logits_batch]
