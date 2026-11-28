from typing import Dict, Sequence


class FairnessAuditor:
    """Evaluates binary classification fairness across protected demographic groups."""

    def audit(
        self,
        y_true: Sequence[int],
        y_pred: Sequence[int],
        groups: Sequence[str],
    ) -> Dict[str, object]:
        if not (len(y_true) == len(y_pred) == len(groups)) or not groups:
            raise ValueError("y_true, y_pred, and groups must be non-empty and equal length")

        unique_groups = sorted(set(groups))
        pos_rates: Dict[str, float] = {}
        tpr_rates: Dict[str, float] = {}

        for grp in unique_groups:
            idxs = [i for i, g in enumerate(groups) if g == grp]
            pos_rates[grp] = sum(1 for i in idxs if y_pred[i] == 1) / len(idxs)
            positives = [i for i in idxs if y_true[i] == 1]
            if positives:
                tpr_rates[grp] = sum(1 for i in positives if y_pred[i] == 1) / len(positives)
            else:
                tpr_rates[grp] = 0.0

        max_pos = max(pos_rates.values())
        min_pos = min(pos_rates.values())
        dp_diff = max_pos - min_pos
        disparate_impact = (min_pos / max_pos) if max_pos > 0 else 1.0
        eo_diff = max(tpr_rates.values()) - min(tpr_rates.values())

        return {
            "group_positive_rates": {k: round(v, 4) for k, v in pos_rates.items()},
            "group_tpr": {k: round(v, 4) for k, v in tpr_rates.items()},
            "demographic_parity_diff": round(dp_diff, 4),
            "equal_opportunity_diff": round(eo_diff, 4),
            "disparate_impact_ratio": round(disparate_impact, 4),
            "passes_80_percent_rule": disparate_impact >= 0.8,
        }
