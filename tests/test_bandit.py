import random
from src.deployment.bandit import ThompsonSamplingBandit, UCB1Bandit


def test_ucb1_converges_to_best_arm():
    bandit = UCB1Bandit(["model_a", "model_b"])
    rewards = {"model_a": 0.2, "model_b": 0.9}
    for _ in range(100):
        arm = bandit.select_arm()
        bandit.update(arm, rewards[arm])
    assert bandit.counts["model_b"] > bandit.counts["model_a"]


def test_thompson_sampling_prefers_higher_conversion():
    rng = random.Random(7)
    ts = ThompsonSamplingBandit(["v1", "v2"], seed=7)
    probs = {"v1": 0.15, "v2": 0.75}
    pulls = {"v1": 0, "v2": 0}
    for _ in range(150):
        arm = ts.select_arm()
        pulls[arm] += 1
        ts.update(arm, rng.random() < probs[arm])
    assert pulls["v2"] > pulls["v1"]
