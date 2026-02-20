"""Example: Analyze equipment and predict failures."""
from src.data.sensor_ingestion import SensorDataIngester
from src.features.feature_engineer import FeatureEngineer
from src.models.failure_classifier import FailureClassifier
from src.models.rul_predictor import RULPredictor
from src.alerting.alert_engine import AlertEngine

def main():
    """Demonstrate full predictive maintenance pipeline."""
    print("PREDICTIVE MAINTENANCE AI - EQUIPMENT ANALYSIS")
    
    ingester = SensorDataIngester()
    engineer = FeatureEngineer()
    classifier = FailureClassifier()
    rul_model = RULPredictor()
    alert_engine = AlertEngine()
    
    for device_id in ["PUMP-001", "MOTOR-002", "COMPRESSOR-003"]:
        print(f"Analyzing {device_id}...")
        
        sensor_data = ingester.ingest_multi_sensor_data(device_id=device_id, time_window_hours=24)
        features = engineer.extract_features(sensor_data)
        failure_prob, failure_type, confidence = classifier.predict(features)
        remaining_days = rul_model.predict(features)
        
        work_order = alert_engine.generate_alert(
            device_id=device_id,
            failure_probability=failure_prob,
            failure_type=failure_type,
            remaining_days=remaining_days,
            equipment_criticality=0.9
        )
        
        print(f"  Failure Probability: {failure_prob:.1%}")
        print(f"  Failure Type: {failure_type.replace('_', ' ').title()}")
        print(f"  RUL: {remaining_days:.1f} days")
        if work_order:
            print(f"  Alert: {work_order.priority.upper()} priority")

if __name__ == "__main__":
    main()
