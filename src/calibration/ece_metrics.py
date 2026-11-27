from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class ReliabilityBin:
    bin_index: int
    lower: float
    upper: float
    count: int
    avg_confidence: float
    avg_accuracy: float


class CalibrationEvaluator:
    """Computes Expected Calibration Error (ECE), MCE, Brier score, and reliability bins."""

    def __init__(self, n_bins: int = 10) -> None:
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1")
        self.n_bins = n_bins

    def brier_score(self, probs: Sequence[float], labels: Sequence[int]) -> float:
        if not probs or len(probs) != len(labels):
            raise ValueError("probs and labels must be non-empty and equal length")
        return sum((float(p) - float(y)) ** 2 for p, y in zip(probs, labels)) / len(probs)

    def reliability_bins(self, confidences: Sequence[float], correctness: Sequence[int]) -> List[ReliabilityBin]:
        if not confidences or len(confidences) != len(correctness):
            raise ValueError("confidences and correctness must be non-empty and equal length")
        bins: List[ReliabilityBin] = []
        width = 1.0 / self.n_bins
        for i in range(self.n_bins):
            lo = i * width
            hi = (i + 1) * width
            members = [
                (c, y)
                for c, y in zip(confidences, correctness)
                if (lo <= c <= hi if i == self.n_bins - 1 else lo <= c < hi)
            ]
            if members:
                avg_conf = sum(m[0] for m in members) / len(members)
                avg_acc = sum(m[1] for m in members) / len(members)
            else:
                avg_conf = 0.0
                avg_acc = 0.0
            bins.append(ReliabilityBin(i, lo, hi, len(members), avg_conf, avg_acc))
        return bins

    def evaluate(self, confidences: Sequence[float], correctness: Sequence[int]) -> Dict[str, float]:
        bins = self.reliability_bins(confidences, correctness)
        total = len(confidences)
        ece = sum((b.count / total) * abs(b.avg_accuracy - b.avg_confidence) for b in bins if b.count > 0)
        mce = max((abs(b.avg_accuracy - b.avg_confidence) for b in bins if b.count > 0), default=0.0)
        brier = self.brier_score(confidences, correctness)
        return {
            "ece": round(ece, 6),
            "mce": round(mce, 6),
            "brier_score": round(brier, 6),
        }
