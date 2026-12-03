from src.deployment.shadow_runner import ShadowDeploymentRunner


def test_shadow_runner_isolates_errors_and_tracks_agreement():
    def champion(x):
        return x * 2

    def challenger(x):
        if x < 0:
            raise ValueError("negative not supported")
        return x * 2 if x != 3 else 7

    runner = ShadowDeploymentRunner(champion, challenger)
    assert runner.invoke(2) == 4
    assert runner.invoke(3) == 6
    assert runner.invoke(-1) == -2  # champion still returns safely

    stats = runner.summary()
    assert stats["total"] == 3
    assert abs(stats["agreement_rate"] - (1.0 / 3.0)) < 1e-3
    assert abs(stats["error_rate"] - (1.0 / 3.0)) < 1e-3
