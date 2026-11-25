from src.experiments.lineage import DatasetLineageTracker
from src.experiments.leaderboard import LeaderboardEntry, RunLeaderboard


def test_lineage_ancestry_and_fingerprinting():
    lineage = DatasetLineageTracker()
    n1 = lineage.register("base", {"rows": 1000, "cols": 12}, {"lr": 0.01})
    n2 = lineage.register("finetune", {"rows": 1000, "cols": 12}, {"lr": 0.001}, parent_run_id="base")
    assert n1.dataset_hash == n2.dataset_hash
    assert n1.config_hash != n2.config_hash
    assert lineage.ancestry("finetune") == ["finetune", "base"]


def test_leaderboard_pareto_frontier():
    entries = [
        LeaderboardEntry("fast-low", 0.80, 5.0, "light"),
        LeaderboardEntry("dominated", 0.82, 20.0, "mid"),
        LeaderboardEntry("balanced", 0.88, 12.0, "medium"),
        LeaderboardEntry("accurate-slow", 0.94, 30.0, "heavy"),
    ]
    lb = RunLeaderboard(entries)
    frontier_ids = [e.run_id for e in lb.pareto_frontier(maximize_score=True)]
    assert frontier_ids == ["fast-low", "balanced", "accurate-slow"]
    md = lb.to_markdown()
    assert "accurate-slow" in md
