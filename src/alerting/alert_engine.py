"""Alert generation and maintenance work order creation."""
from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta

@dataclass
class MaintenanceWorkOrder:
    """Maintenance work order for equipment."""
    work_order_id: str
    device_id: str
    priority: str
    failure_type: str
    predicted_failure_date: datetime
    recommended_actions: List[str]

class AlertEngine:
    """Generate maintenance alerts and work orders from predictions."""
    
    PRIORITY_THRESHOLDS = {"critical": 0.85, "high": 0.65, "medium": 0.45, "low": 0.25}
    FAILURE_ACTIONS = {
        "bearing_failure": ["Inspect bearing", "Check lubrication", "Plan bearing replacement"],
        "gear_fault": ["Inspect gear condition", "Check alignment", "Plan replacement"],
        "imbalance": ["Check rotor balance", "Verify bolts", "Schedule balancing"],
    }
    
    def generate_alert(self, device_id: str, failure_probability: float, failure_type: str,
                      remaining_days: float, equipment_criticality: float = 0.8) -> Optional[MaintenanceWorkOrder]:
        """Generate maintenance alert and work order."""
        if failure_probability < self.PRIORITY_THRESHOLDS["low"]:
            return None
        
        priority = self._determine_priority(failure_probability, equipment_criticality)
        predicted_failure_date = datetime.now() + timedelta(days=remaining_days)
        actions = self.FAILURE_ACTIONS.get(failure_type, ["Inspect equipment"])
        
        return MaintenanceWorkOrder(
            work_order_id=f"WO-{device_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            device_id=device_id,
            priority=priority,
            failure_type=failure_type,
            predicted_failure_date=predicted_failure_date,
            recommended_actions=actions
        )
    
    def _determine_priority(self, failure_probability: float, criticality: float) -> str:
        """Determine work order priority."""
        combined_risk = failure_probability * criticality
        for priority, threshold in sorted(self.PRIORITY_THRESHOLDS.items(), key=lambda x: x[1], reverse=True):
            if combined_risk >= threshold:
                return priority
        return "low"
