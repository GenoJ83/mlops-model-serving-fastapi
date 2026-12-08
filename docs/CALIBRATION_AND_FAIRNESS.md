# Probability Calibration, Conformal Uncertainty & Fairness

The `src/calibration/` package equips production models with calibrated confidence estimates, uncertainty guarantees, subgroup fairness audits, and OOD safety guards.

## Modules
- **`TemperatureScaler`**: Minimizes validation negative log-likelihood via golden-section search to fix overconfident softmax logits.
- **`CalibrationEvaluator`**: Computes Expected Calibration Error (ECE), Maximum Calibration Error (MCE), and Brier score across reliability bins.
- **`SplitConformalPredictor`**: Produces finite-sample `1 - alpha` regression intervals and classification prediction sets.
- **`FairnessAuditor`**: Evaluates demographic parity, equal opportunity, and the 80% disparate impact rule.
- **`EntropyOODDetector` & `GaussianOODDetector`**: Flags high-entropy or far-from-training feature inputs at inference time.
