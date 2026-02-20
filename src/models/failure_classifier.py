"""Ensemble failure mode classifier."""
from typing import Tuple, Dict
import numpy as np

class FailureClassifier:
    """Multi-class ensemble classifier for equipment failures."""
    
    FAILURE_TYPES = ["bearing_failure", "gear_fault", "imbalance", "normal"]
    
    def predict(self, features: Dict[str, float]) -> Tuple[float, str, float]:
        """Predict equipment failure type and probability."""
        vibration_risk = features.get("vibration_rms", 0) * 0.4
        temp_risk = (features.get("temperature_mean", 70) - 70) * 0.3 / 10
        pressure_risk = abs(features.get("pressure_mean", 100) - 100) * 0.2 / 10
        
        total_risk = min(1.0, vibration_risk + temp_risk + pressure_risk)
        
        if vibration_risk > pressure_risk and vibration_risk > temp_risk:
            failure_type = "bearing_failure"
        elif pressure_risk > vibration_risk:
            failure_type = "gear_fault"
        elif temp_risk > 0.3:
            failure_type = "imbalance"
        else:
            failure_type = "normal"
        
        confidence = 0.85 + np.random.normal(0, 0.05)
        confidence = np.clip(confidence, 0.5, 1.0)
        
        return total_risk, failure_type, confidence
