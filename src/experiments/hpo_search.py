import itertools
import math
import random
from typing import Any, Dict, List, Sequence, Tuple


class GridSearchPlanner:
    """Generates full Cartesian product of discrete hyperparameter grids."""

    def __init__(self, param_grid: Dict[str, Sequence[Any]]) -> None:
        if not param_grid:
            raise ValueError("param_grid must not be empty")
        self.param_grid = {k: list(v) for k, v in param_grid.items()}

    def generate(self) -> List[Dict[str, Any]]:
        keys = sorted(self.param_grid.keys())
        value_lists = [self.param_grid[k] for k in keys]
        return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


class RandomSearchPlanner:
    """Samples configurations from continuous, log-uniform, or categorical spaces."""

    def __init__(self, search_space: Dict[str, Dict[str, Any]], seed: int = 42) -> None:
        self.search_space = search_space
        self._rng = random.Random(seed)

    def sample(self, n_trials: int) -> List[Dict[str, Any]]:
        if n_trials <= 0:
            return []
        trials: List[Dict[str, Any]] = []
        for _ in range(n_trials):
            cfg: Dict[str, Any] = {}
            for name, spec in sorted(self.search_space.items()):
                dist = spec.get("type", "choice")
                if dist == "choice":
                    cfg[name] = self._rng.choice(spec["values"])
                elif dist == "uniform":
                    cfg[name] = round(self._rng.uniform(spec["low"], spec["high"]), 6)
                elif dist == "log_uniform":
                    lo = math.log(spec["low"])
                    hi = math.log(spec["high"])
                    cfg[name] = round(math.exp(self._rng.uniform(lo, hi)), 8)
                elif dist == "int":
                    cfg[name] = self._rng.randint(int(spec["low"]), int(spec["high"]))
                else:
                    raise ValueError(f"Unsupported distribution type: {dist}")
            trials.append(cfg)
        return trials


class SuccessiveHalvingScheduler:
    """Hyperband-style successive halving scheduler for early trial pruning."""

    def __init__(self, eta: int = 2, min_resource: int = 1, max_resource: int = 16) -> None:
        if eta < 2:
            raise ValueError("eta must be >= 2")
        if min_resource <= 0 or max_resource < min_resource:
            raise ValueError("Invalid resource bounds")
        self.eta = eta
        self.min_resource = min_resource
        self.max_resource = max_resource

    def rung_budgets(self) -> List[int]:
        budgets: List[int] = []
        cur = self.min_resource
        while cur <= self.max_resource:
            budgets.append(cur)
            cur *= self.eta
        return budgets

    def select_top(
        self,
        trial_scores: List[Tuple[str, float]],
        maximize: bool = True,
    ) -> List[str]:
        if not trial_scores:
            return []
        ranked = sorted(trial_scores, key=lambda x: x[1], reverse=maximize)
        keep_count = max(1, len(ranked) // self.eta)
        return [tid for tid, _ in ranked[:keep_count]]
