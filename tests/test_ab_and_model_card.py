import json
from src.deployment.ab_statistics import ABTestAnalyzer
from src.deployment.model_card import ModelCard, ModelCardGenerator


def test_ab_test_significance_and_sizing():
    res = ABTestAnalyzer.two_proportion_z_test(100, 1000, 155, 1000)
    assert res["significant"] is True
    assert res["p_value"] < 0.01
    assert res["relative_lift"] > 0.5

    n = ABTestAnalyzer.required_sample_size_per_group(0.10, 0.02)
    assert 3000 <= n <= 4500


def test_model_card_serialization():
    card = ModelCard(
        model_name="prod-clf",
        version="2.1.0",
        domain="MLOps",
        intended_use="Real-time scoring",
        metrics={"f1": 0.912, "ece": 0.024},
        limitations=["Requires normalized inputs"],
    )
    parsed = json.loads(ModelCardGenerator.to_json(card))
    assert parsed["version"] == "2.1.0"
    md = ModelCardGenerator.to_markdown(card)
    assert "prod-clf" in md
    assert "Requires normalized inputs" in md
