from hoopvision.models import BallTracker


def test_tracker_does_not_fabricate_missing_detection() -> None:
    tracker = BallTracker(max_jump_fraction=0.1)
    selected = tracker.select([{"x": 10.0, "y": 10.0, "confidence": 0.9}], 100)
    assert selected is not None
    assert tracker.select([], 100) is None
    assert tracker.select([{"x": 90.0, "y": 90.0, "confidence": 0.99}], 100) is None
