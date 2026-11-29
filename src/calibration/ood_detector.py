import math
from typing import List, Sequence


class EntropyOODDetector:
    """Detects out-of-distribution predictions via normalized Shannon entropy."""

    def __init__(self, threshold: float = 0.75) -> None:
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold

    @staticmethod
    def normalized_entropy(probs: Sequence[float]) -> float:
        k = len(probs)
        if k <= 1:
            return 0.0
        entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs if p > 0)
        return entropy / math.log(k)

    def is_ood(self, probs: Sequence[float]) -> bool:
        return self.normalized_entropy(probs) >= self.threshold


class GaussianOODDetector:
    """Diagonal Mahalanobis-style standardized distance OOD detector for feature vectors."""

    def __init__(self, z_threshold: float = 3.0) -> None:
        self.z_threshold = z_threshold
        self.means_: List[float] = []
        self.stds_: List[float] = []

    def fit(self, vectors: Sequence[Sequence[float]]) -> "GaussianOODDetector":
        if not vectors or not vectors[0]:
            raise ValueError("vectors must be non-empty")
        dim = len(vectors[0])
        n = len(vectors)
        self.means_ = [sum(v[j] for v in vectors) / n for j in range(dim)]
        self.stds_ = []
        for j in range(dim):
            var = sum((v[j] - self.means_[j]) ** 2 for v in vectors) / max(1, n)
            self.stds_.append(max(math.sqrt(var), 1e-6))
        return self

    def score(self, vector: Sequence[float]) -> float:
        if not self.means_:
            raise RuntimeError("Detector must be fit first")
        sq_dist = sum(((x - m) / s) ** 2 for x, m, s in zip(vector, self.means_, self.stds_))
        return math.sqrt(sq_dist / len(self.means_))

    def is_ood(self, vector: Sequence[float]) -> bool:
        return self.score(vector) > self.z_threshold
