import json
import pytest
from src.experiments.tracker import ExperimentTracker


def test_experiment_tracker_lifecycle():
    tracker = ExperimentTracker("baseline-eval")
    r1 = tracker.start_run(params={"lr": 0.01}, tags={"stage": "dev"}, run_id="run-1")
    tracker.log_param("run-1", "batch_size", 32)
    tracker.log_metric("run-1", "val_loss", 0.55, step=0)
    tracker.log_metric("run-1", "val_loss", 0.42, step=1)
    tracker.log_artifact("run-1", "checkpoints/model_r1.bin")
    tracker.end_run("run-1")

    r2 = tracker.start_run(params={"lr": 0.005}, run_id="run-2")
    tracker.log_metric("run-2", "val_loss", 0.31, step=0)
    tracker.end_run("run-2")

    assert r1.latest_metric("val_loss") == 0.42
    assert r1.best_metric("val_loss", maximize=False) == 0.42
    best = tracker.get_best_run("val_loss", maximize=False)
    assert best is not None and best.run_id == "run-2"
    assert len(tracker.list_runs(status="COMPLETED")) == 2

    exported = json.loads(tracker.export_json())
    assert exported["experiment_name"] == "baseline-eval"
    assert "run-1" in exported["runs"]


def test_experiment_tracker_unknown_run():
    tracker = ExperimentTracker("empty")
    with pytest.raises(KeyError):
        tracker.log_metric("missing", "acc", 0.9)
