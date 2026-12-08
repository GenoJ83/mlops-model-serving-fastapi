import math
from src.domain_extensions.payload_sanitizer import sanitize_numeric_payload


def test_sanitize_nan_and_inf():
    out = sanitize_numeric_payload({"a": 1.5, "b": float("nan"), "c": float("inf")}, default=-1.0)
    assert out == {"a": 1.5, "b": -1.0, "c": -1.0}
