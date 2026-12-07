import math
from typing import Dict


def sanitize_numeric_payload(features: Dict[str, float], default: float = 0.0) -> Dict[str, float]:
    """Replaces NaN or infinite values in incoming inference payloads with safe defaults."""
    clean: Dict[str, float] = {}
    for k, v in features.items():
        fv = float(v)
        clean[k] = default if (math.isnan(fv) or math.isinf(fv)) else fv
    return clean
