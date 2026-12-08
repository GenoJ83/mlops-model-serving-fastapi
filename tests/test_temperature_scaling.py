from src.calibration.temperature_scaling import TemperatureScaler, softmax


def test_softmax_sums_to_one():
    probs = softmax([2.0, 1.0, 0.1])
    assert abs(sum(probs) - 1.0) < 1e-9
    assert probs[0] > probs[1] > probs[2]


def test_temperature_scaler_reduces_overconfident_nll():
    # Overconfident logits with one misclassified sample
    logits = [[8.0, -8.0], [7.0, -7.0], [-6.0, 6.0], [6.0, -6.0]]
    labels = [0, 0, 0, 0]
    scaler = TemperatureScaler()
    before_nll = scaler.nll_loss(logits, labels, temperature=1.0)
    opt_t = scaler.fit(logits, labels)
    after_nll = scaler.nll_loss(logits, labels, temperature=opt_t)
    assert opt_t > 1.0
    assert after_nll < before_nll
    calibrated = scaler.predict_proba(logits)
    assert len(calibrated) == len(logits)
