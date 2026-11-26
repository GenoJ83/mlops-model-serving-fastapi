# Experiment Tracking, HPO & Run Lineage

The `src/experiments/` package provides deterministic experiment management and hyperparameter search without external server dependencies.

## Components
- **`ExperimentTracker`**: Logs hyperparameters, step-indexed metric series, artifacts, and exports JSON summaries.
- **`GridSearchPlanner` & `RandomSearchPlanner`**: Generates deterministic search configurations across discrete, uniform, and log-uniform spaces.
- **`SuccessiveHalvingScheduler`**: Implements Hyperband-style budget rungs to eliminate underperforming trials early.
- **`EarlyStoppingMonitor`**: Halts stagnant training runs while preserving the best checkpoint state.
- **`DatasetLineageTracker`**: Computes SHA-256 fingerprints of dataset summaries and configs to track parent-child provenance.
- **`RunLeaderboard`**: Computes score rankings and quality-vs-latency Pareto frontiers.
