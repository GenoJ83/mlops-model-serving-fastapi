import math
import random
from typing import Dict, List, Sequence


class UCB1Bandit:
    """Upper Confidence Bound (UCB1) bandit for adaptive model variant selection."""

    def __init__(self, arms: Sequence[str]) -> None:
        if not arms:
            raise ValueError("arms must not be empty")
        self.arms: List[str] = list(arms)
        self.counts: Dict[str, int] = {a: 0 for a in self.arms}
        self.values: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.total_pulls: int = 0

    def select_arm(self) -> str:
        for arm in self.arms:
            if self.counts[arm] == 0:
                return arm
        best_arm = self.arms[0]
        best_score = -1.0
        for arm in self.arms:
            bonus = math.sqrt((2.0 * math.log(self.total_pulls)) / self.counts[arm])
            score = self.values[arm] + bonus
            if score > best_score:
                best_score = score
                best_arm = arm
        return best_arm

    def update(self, arm: str, reward: float) -> None:
        self.counts[arm] += 1
        self.total_pulls += 1
        n = self.counts[arm]
        self.values[arm] += (reward - self.values[arm]) / n


class ThompsonSamplingBandit:
    """Beta-Bernoulli Thompson Sampling bandit for online model selection."""

    def __init__(self, arms: Sequence[str], seed: int = 42) -> None:
        if not arms:
            raise ValueError("arms must not be empty")
        self.arms: List[str] = list(arms)
        self.alpha: Dict[str, float] = {a: 1.0 for a in self.arms}
        self.beta: Dict[str, float] = {a: 1.0 for a in self.arms}
        self._rng = random.Random(seed)

    def select_arm(self) -> str:
        return max(self.arms, key=lambda a: self._rng.betavariate(self.alpha[a], self.beta[a]))

    def update(self, arm: str, success: bool) -> None:
        if success:
            self.alpha[arm] += 1.0
        else:
            self.beta[arm] += 1.0
