from src.experiments.hpo_search import (
    GridSearchPlanner,
    RandomSearchPlanner,
    SuccessiveHalvingScheduler,
)


def test_grid_search_planner():
    planner = GridSearchPlanner({"lr": [0.01, 0.1], "depth": [3, 5, 7]})
    configs = planner.generate()
    assert len(configs) == 6
    assert {"lr": 0.01, "depth": 3} in configs


def test_random_search_reproducible():
    space = {
        "lr": {"type": "log_uniform", "low": 1e-4, "high": 1e-1},
        "dropout": {"type": "uniform", "low": 0.1, "high": 0.5},
        "layers": {"type": "int", "low": 1, "high": 4},
        "opt": {"type": "choice", "values": ["adam", "sgd"]},
    }
    p1 = RandomSearchPlanner(space, seed=123).sample(5)
    p2 = RandomSearchPlanner(space, seed=123).sample(5)
    assert p1 == p2
    assert all(1e-4 <= c["lr"] <= 1e-1 for c in p1)
    assert all(1 <= c["layers"] <= 4 for c in p1)


def test_successive_halving():
    sched = SuccessiveHalvingScheduler(eta=2, min_resource=2, max_resource=16)
    assert sched.rung_budgets() == [2, 4, 8, 16]
    survivors = sched.select_top([("t1", 0.71), ("t2", 0.89), ("t3", 0.65), ("t4", 0.84)], maximize=True)
    assert survivors == ["t2", "t4"]
