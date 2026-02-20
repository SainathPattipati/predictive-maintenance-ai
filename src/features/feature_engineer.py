"""Feature engineering for predictive maintenance."""
from typing import Dict
import numpy as np
import pandas as pd
from scipy import stats

class FeatureEngineer:
    """Extract time and frequency domain features from sensor data."""
    
    def __init__(self, sampling_rate_hz: int = 100):
        self.sampling_rate = sampling_rate_hz
    
    def extract_features(self, sensor_data: pd.DataFrame, window_minutes: int = 60) -> Dict[str, float]:
        """Extract comprehensive feature set from sensor data."""
        features = {}
        
        for col in sensor_data.columns:
            signal_data = sensor_data[col].values
            features.update(self._extract_time_domain_features(signal_data, col))
            features.update(self._extract_frequency_domain_features(signal_data, col))
        
        return features
    
    def _extract_time_domain_features(self, signal_data: np.ndarray, sensor_name: str) -> Dict[str, float]:
        """Extract time-domain features."""
        return {
            f"{sensor_name}_mean": float(np.mean(signal_data)),
            f"{sensor_name}_std": float(np.std(signal_data)),
            f"{sensor_name}_rms": float(np.sqrt(np.mean(signal_data**2))),
            f"{sensor_name}_kurtosis": float(stats.kurtosis(signal_data)),
            f"{sensor_name}_skewness": float(stats.skew(signal_data)),
            f"{sensor_name}_peak": float(np.max(np.abs(signal_data))),
        }
    
    def _extract_frequency_domain_features(self, signal_data: np.ndarray, sensor_name: str) -> Dict[str, float]:
        """Extract frequency-domain features using FFT."""
        fft_values = np.abs(np.fft.fft(signal_data))
        freqs = np.fft.fftfreq(len(signal_data), 1/self.sampling_rate)
        psd = fft_values**2 / len(signal_data)
        
        return {
            f"{sensor_name}_spectral_centroid": float(
                np.sum(freqs[:len(freqs)//2] * psd[:len(psd)//2]) / np.sum(psd[:len(psd)//2])
            ),
            f"{sensor_name}_peak_frequency": float(freqs[np.argmax(psd[:len(psd)//2])]),
        }
