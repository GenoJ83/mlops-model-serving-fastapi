from src.deployment.canary_router import CanaryTrafficRouter


def test_canary_router_sticky_and_distribution():
    router = CanaryTrafficRouter(canary_percentage=25.0, salt="exp-42")
    first = router.route("user-1001")
    second = router.route("user-1001")
    assert first == second

    router2 = CanaryTrafficRouter(canary_percentage=20.0, salt="dist")
    for i in range(500):
        router2.route(f"uid-{i}")
    canary_ratio = router2.stats["canary"] / 500.0
    assert 0.12 <= canary_ratio <= 0.28

    router2.rollback()
    assert router2.route("any-user") == "champion"
