
from src.safety import classify_safety, get_recommendation


def test_safety_classification():
    # Normal operating conditions
    assert classify_safety(35, 3) == "SAFE"

    # Exact warning boundaries
    assert classify_safety(45, 3) == "WARNING"
    assert classify_safety(50, 3) == "WARNING"
    assert classify_safety(40, 5) == "WARNING"
    assert classify_safety(40, 7) == "WARNING"

    # Critical conditions
    assert classify_safety(51, 3) == "CRITICAL"
    assert classify_safety(40, 7.1) == "CRITICAL"

    # Below expected operating temperature
    assert classify_safety(14, 3) == "WARNING"


def test_recommendation():
    recommendation = get_recommendation("CRITICAL")

    assert isinstance(recommendation, str)
    assert "engineer" in recommendation.lower()
