from deepface_analytics.evaluation.metrics import age_metrics, classification_metrics


def test_classification_metrics() -> None:
    result = classification_metrics([0, 1, 1], [0, 1, 0])
    assert 0 <= result["macro_f1"] <= 1


def test_age_metrics() -> None:
    result = age_metrics([20, 30], [22, 35])
    assert result["mae"] == 3.5
    assert result["within_5_years"] == 1.0

