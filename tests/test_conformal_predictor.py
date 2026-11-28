from src.calibration.conformal import SplitConformalPredictor


def test_conformal_regression_coverage():
    cp = SplitConformalPredictor(alpha=0.1)
    y_true = [10.0, 12.0, 15.0, 20.0, 22.0, 25.0, 30.0, 32.0, 35.0, 40.0]
    y_pred = [10.4, 11.7, 15.5, 19.2, 22.1, 24.6, 30.8, 31.5, 35.2, 39.1]
    q = cp.calibrate_regression(y_true, y_pred)
    assert q >= 0.8
    intervals = cp.predict_interval([15.0, 25.0])
    assert intervals[0][0] < 15.0 < intervals[0][1]
    assert abs((intervals[1][1] - intervals[1][0]) - 2.0 * q) < 1e-9


def test_conformal_classification_sets():
    cp = SplitConformalPredictor(alpha=0.2)
    cal_probs = [[0.85, 0.15], [0.70, 0.30], [0.20, 0.80], [0.10, 0.90], [0.45, 0.55]]
    cal_labels = [0, 0, 1, 1, 0]
    cp.calibrate_classification(cal_probs, cal_labels)
    sets = cp.predict_sets([[0.92, 0.08], [0.51, 0.49]])
    assert sets[0] == [0]
    assert 0 in sets[1] and 1 in sets[1]
