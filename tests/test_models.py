"""Test predictive maintenance models."""
import pytest
from src.models.failure_classifier import FailureClassifier

def test_failure_classifier():
    """Test failure classification."""
    classifier = FailureClassifier()
    features = {"vibration_rms": 0.5, "temperature_mean": 75, "pressure_mean": 105}
    prob, ftype, conf = classifier.predict(features)
    
    assert 0 <= prob <= 1
    assert ftype in classifier.FAILURE_TYPES
    assert 0 <= conf <= 1

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
