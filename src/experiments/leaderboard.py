from dataclasses import dataclass
from typing import List


@dataclass
class LeaderboardEntry:
    run_id: str
    primary_score: float
    latency_ms: float
    model_name: str = "candidate"


class RunLeaderboard:
    """Ranks experiment runs and computes quality-vs-latency Pareto frontier."""

    def __init__(self, entries: List[LeaderboardEntry]) -> None:
        self.entries = list(entries)

    def rank(self, maximize_score: bool = True) -> List[LeaderboardEntry]:
        return sorted(
            self.entries,
            key=lambda e: (-e.primary_score if maximize_score else e.primary_score, e.latency_ms),
        )

    def pareto_frontier(self, maximize_score: bool = True) -> List[LeaderboardEntry]:
        frontier: List[LeaderboardEntry] = []
        for candidate in self.entries:
            dominated = False
            for other in self.entries:
                if other.run_id == candidate.run_id:
                    continue
                better_or_eq_score = (
                    other.primary_score >= candidate.primary_score
                    if maximize_score
                    else other.primary_score <= candidate.primary_score
                )
                strictly_better_score = (
                    other.primary_score > candidate.primary_score
                    if maximize_score
                    else other.primary_score < candidate.primary_score
                )
                better_or_eq_lat = other.latency_ms <= candidate.latency_ms
                strictly_better_lat = other.latency_ms < candidate.latency_ms
                if better_or_eq_score and better_or_eq_lat and (strictly_better_score or strictly_better_lat):
                    dominated = True
                    break
            if not dominated:
                frontier.append(candidate)
        return sorted(frontier, key=lambda e: e.latency_ms)

    def to_markdown(self, maximize_score: bool = True) -> str:
        lines = [
            "| Rank | Run ID | Model | Score | Latency (ms) |",
            "|---:|---|---|---:|---:|",
        ]
        for idx, entry in enumerate(self.rank(maximize_score=maximize_score), start=1):
            lines.append(
                f"| {idx} | `{entry.run_id}` | {entry.model_name} | {entry.primary_score:.4f} | {entry.latency_ms:.2f} |"
            )
        return "\n".join(lines)
