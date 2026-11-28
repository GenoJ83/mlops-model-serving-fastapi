import math
from typing import List, Sequence, Tuple


class SplitConformalPredictor:
    """Distribution-free split conformal prediction for regression intervals and classification sets."""

    def __init__(self, alpha: float = 0.1) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.quantile_: float = 0.0
        self._calibrated: bool = False

    def _finite_sample_quantile(self, scores: Sequence[float]) -> float:
        n = len(scores)
        if n == 0:
            raise ValueError("Calibration scores cannot be empty")
        sorted_scores = sorted(float(s) for s in scores)
        rank = math.ceil((n + 1) * (1.0 - self.alpha))
        idx = min(max(rank - 1, 0), n - 1)
        return sorted_scores[idx]

    def calibrate_regression(self, y_true: Sequence[float], y_pred: Sequence[float]) -> float:
        if len(y_true) != len(y_pred) or not y_true:
            raise ValueError("y_true and y_pred must be non-empty and equal length")
        residuals = [abs(float(t) - float(p)) for t, p in zip(y_true, y_pred)]
        self.quantile_ = self._finite_sample_quantile(residuals)
        self._calibrated = True
        return self.quantile_

    def predict_interval(self, y_pred: Sequence[float]) -> List[Tuple[float, float]]:
        if not self._calibrated:
            raise RuntimeError("Predictor must be calibrated before prediction")
        return [(float(p) - self.quantile_, float(p) + self.quantile_) for p in y_pred]

    def calibrate_classification(self, probs_batch: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
        if len(probs_batch) != len(labels) or not labels:
            raise ValueError("probs_batch and labels must be non-empty and equal length")
        nonconformity = [1.0 - float(probs[y]) for probs, y in zip(probs_batch, labels)]
        self.quantile_ = self._finite_sample_quantile(nonconformity)
        self._calibrated = True
        return self.quantile_

    def predict_sets(self, probs_batch: Sequence[Sequence[float]]) -> List[List[int]]:
        if not self._calibrated:
            raise RuntimeError("Predictor must be calibrated before prediction")
        threshold = 1.0 - self.quantile_
        sets: List[List[int]] = []
        for probs in probs_batch:
            pred_set = [cls_idx for cls_idx, p in enumerate(probs) if float(p) >= threshold]
            if not pred_set:
                pred_set = [max(range(len(probs)), key=lambda i: probs[i])]
            sets.append(pred_set)
        return sets
