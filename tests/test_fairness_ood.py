from src.calibration.fairness_audit import FairnessAuditor
from src.calibration.ood_detector import EntropyOODDetector, GaussianOODDetector


def test_fairness_auditor_detects_disparity():
    auditor = FairnessAuditor()
    y_true = [1, 1, 0, 0, 1, 1, 0, 0]
    y_pred = [1, 1, 0, 0, 0, 0, 0, 0]
    groups = ["A", "A", "A", "A", "B", "B", "B", "B"]
    report = auditor.audit(y_true, y_pred, groups)
    assert report["demographic_parity_diff"] == 0.5
    assert report["equal_opportunity_diff"] == 1.0
    assert report["passes_80_percent_rule"] is False


def test_ood_detectors():
    ent = EntropyOODDetector(threshold=0.8)
    assert ent.is_ood([0.33, 0.34, 0.33]) is True
    assert ent.is_ood([0.96, 0.02, 0.02]) is False

    gauss = GaussianOODDetector(z_threshold=2.5).fit(
        [[1.0, 2.0], [1.1, 1.9], [0.9, 2.1], [1.05, 2.05]]
    )
    assert gauss.is_ood([1.0, 2.0]) is False
    assert gauss.is_ood([10.0, -5.0]) is True
