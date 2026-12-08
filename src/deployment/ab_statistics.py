import math
from typing import Dict


class ABTestAnalyzer:
    """Two-proportion z-test significance, lift, and sample size planner for ML A/B tests."""

    @staticmethod
    def two_proportion_z_test(
        ctrl_success: int,
        ctrl_total: int,
        treat_success: int,
        treat_total: int,
        alpha: float = 0.05,
    ) -> Dict[str, object]:
        if ctrl_total <= 0 or treat_total <= 0:
            raise ValueError("Group totals must be positive")
        p1 = ctrl_success / ctrl_total
        p2 = treat_success / treat_total
        pooled = (ctrl_success + treat_success) / (ctrl_total + treat_total)
        se = math.sqrt(max(pooled * (1.0 - pooled) * (1.0 / ctrl_total + 1.0 / treat_total), 1e-12))
        z_stat = (p2 - p1) / se
        p_value = math.erfc(abs(z_stat) / math.sqrt(2.0))
        rel_lift = ((p2 - p1) / p1) if p1 > 0 else 0.0
        se_diff = math.sqrt(max(p1 * (1.0 - p1) / ctrl_total + p2 * (1.0 - p2) / treat_total, 1e-12))
        margin = 1.959964 * se_diff
        return {
            "control_rate": round(p1, 5),
            "treatment_rate": round(p2, 5),
            "relative_lift": round(rel_lift, 5),
            "z_stat": round(z_stat, 4),
            "p_value": round(p_value, 6),
            "significant": p_value < alpha,
            "ci_95_diff": (round((p2 - p1) - margin, 5), round((p2 - p1) + margin, 5)),
        }

    @staticmethod
    def required_sample_size_per_group(baseline_rate: float, mde_abs: float) -> int:
        if not (0.0 < baseline_rate < 1.0) or mde_abs <= 0.0:
            raise ValueError("Invalid baseline_rate or mde_abs")
        z_alpha = 1.959964  # 95% two-sided
        z_beta = 0.841621   # 80% power
        p2 = min(max(baseline_rate + mde_abs, 1e-6), 1.0 - 1e-6)
        p_avg = (baseline_rate + p2) / 2.0
        num = (
            z_alpha * math.sqrt(2.0 * p_avg * (1.0 - p_avg))
            + z_beta * math.sqrt(baseline_rate * (1.0 - baseline_rate) + p2 * (1.0 - p2))
        ) ** 2
        return int(math.ceil(num / (mde_abs ** 2)))
