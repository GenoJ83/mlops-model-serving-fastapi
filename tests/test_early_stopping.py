from src.experiments.early_stopping import EarlyStoppingMonitor


def test_early_stopping_min_mode():
    monitor = EarlyStoppingMonitor(patience=2, min_delta=0.01, mode="min")
    assert monitor.step(0, 0.80, state="w0") is False
    assert monitor.step(1, 0.72, state="w1") is False
    assert monitor.step(2, 0.715, state="w2") is False  # delta < 0.01 -> bad_epochs=1
    assert monitor.step(3, 0.73, state="w3") is True    # bad_epochs=2 -> stop
    assert monitor.best_epoch == 1
    assert monitor.best_state == "w1"
    assert monitor.best_score == 0.72


def test_early_stopping_max_mode():
    monitor = EarlyStoppingMonitor(patience=2, min_delta=0.005, mode="max")
    assert monitor.step(0, 0.60) is False
    assert monitor.step(1, 0.65) is False
    assert monitor.step(2, 0.64) is False
    assert monitor.step(3, 0.70) is False  # resets bad_epochs
    assert monitor.bad_epochs == 0
    assert monitor.best_score == 0.70
