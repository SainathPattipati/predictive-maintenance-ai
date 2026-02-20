"""Multi-sensor data ingestion for predictive maintenance."""
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timedelta

@dataclass
class SensorReading:
    """Container for a single sensor reading."""
    timestamp: datetime
    device_id: str
    sensor_type: str
    value: float
    unit: str

class SensorDataIngester:
    """Multi-sensor time series data ingestion system."""
    
    SENSOR_TYPES = ["vibration", "temperature", "pressure", "current"]
    MISSING_DATA_METHOD = "interpolate"
    OUTLIER_THRESHOLD_STD = 3.5
    
    def __init__(self, missing_data_method: str = "interpolate"):
        """Initialize sensor ingester.
        
        Args:
            missing_data_method: Strategy for handling missing data
        """
        self.missing_data_method = missing_data_method
        self.sensor_buffer: Dict[str, pd.DataFrame] = {}
    
    def ingest_multi_sensor_data(
        self,
        device_id: str,
        time_window_hours: int = 24,
        sampling_rate_hz: int = 100
    ) -> pd.DataFrame:
        """Ingest multi-sensor data for equipment."""
        data_points = time_window_hours * 3600 * sampling_rate_hz
        timestamps = pd.date_range(
            start=datetime.now() - timedelta(hours=time_window_hours),
            periods=data_points,
            freq=f"{1000/sampling_rate_hz:.0f}ms"
        )
        
        sensor_data = {}
        for sensor_type in self.SENSOR_TYPES:
            sensor_data[sensor_type] = self._generate_sensor_timeseries(
                timestamps, sensor_type, device_id
            )
        
        df = pd.DataFrame(sensor_data, index=timestamps)
        return self._handle_missing_data(df)
    
    def _generate_sensor_timeseries(
        self, timestamps: pd.DatetimeIndex, sensor_type: str, device_id: str
    ) -> np.ndarray:
        """Generate realistic sensor time series."""
        n = len(timestamps)
        trend = np.linspace(0, 0.1, n)
        noise = np.random.normal(0, 0.05, n)
        
        if sensor_type == "vibration":
            signal = 0.5 * np.sin(np.linspace(0, 100*np.pi, n)) + trend + noise
        elif sensor_type == "temperature":
            signal = 70 + 5 * np.sin(np.linspace(0, 10*np.pi, n)) + trend + noise
        elif sensor_type == "pressure":
            signal = 100 + 10 * np.sin(np.linspace(0, 50*np.pi, n)) + trend + noise
        else:
            signal = 50 + 5 * np.sin(np.linspace(0, 20*np.pi, n)) + trend + noise
        
        return signal
    
    def _handle_missing_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in sensor data."""
        if self.missing_data_method == "interpolate":
            return df.interpolate(method="linear", limit_direction="both")
        return df
