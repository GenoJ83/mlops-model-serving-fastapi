from src.calibration.ece_metrics import CalibrationEvaluator


def test_perfect_calibration_low_ece():
    evaluator = CalibrationEvaluator(n_bins=5)
    confs = [0.95, 0.92, 0.98, 0.05, 0.08]
    correct = [1, 1, 1, 0, 0]
    metrics = evaluator.evaluate(confs, correct)
    assert metrics["ece"] < 0.08
    assert metrics["brier_score"] < 0.01


def test_overconfident_model_high_ece():
    evaluator = CalibrationEvaluator(n_bins=5)
    confs = [0.95, 0.95, 0.95, 0.95]
    correct = [1, 0, 0, 0]
    metrics = evaluator.evaluate(confs, correct)
    assert abs(metrics["ece"] - 0.70) < 1e-6
    assert abs(metrics["mce"] - 0.70) < 1e-6
