import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List


@dataclass
class ModelCard:
    model_name: str
    version: str
    domain: str
    intended_use: str
    metrics: Dict[str, float] = field(default_factory=dict)
    fairness_checks: Dict[str, object] = field(default_factory=dict)
    limitations: List[str] = field(default_factory=list)
    sla_p99_ms: float = 50.0


class ModelCardGenerator:
    """Exports structured governance model cards as JSON or Markdown."""

    @staticmethod
    def to_json(card: ModelCard) -> str:
        return json.dumps(asdict(card), indent=2, sort_keys=True)

    @staticmethod
    def to_markdown(card: ModelCard) -> str:
        lines = [
            f"# Model Card: {card.model_name} (`v{card.version}`)",
            "",
            f"- **Domain**: {card.domain}",
            f"- **Intended Use**: {card.intended_use}",
            f"- **Latency SLA (p99)**: {card.sla_p99_ms:.1f} ms",
            "",
            "## Evaluation Metrics",
        ]
        for k, v in sorted(card.metrics.items()):
            lines.append(f"- `{k}`: **{v:.4f}**")
        if card.limitations:
            lines.append("")
            lines.append("## Known Limitations")
            for item in card.limitations:
                lines.append(f"- {item}")
        return "\n".join(lines)
