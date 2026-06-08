import numpy as np
import logging
from config import SENSOR_SAMPLE_RATE, SENSOR_CHANNELS, RESPIRATORY_CONDITIONS

logger = logging.getLogger(__name__)


class SensorModel:
    """Sensor data (accelerometer/vibration) classifier"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.sample_rate = SENSOR_SAMPLE_RATE
        self.channels = SENSOR_CHANNELS
        
        if model_path:
            self.load(model_path)
    
    def load(self, model_path):
        """Load trained model"""
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            logger.info(f"Sensor model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading sensor model: {str(e)}")
    
    def preprocess_sensor_data(self, sensor_data):
        """
        Preprocess accelerometer data
        
        Args:
            sensor_data: Dict with 'x', 'y', 'z' arrays or values
        
        Returns:
            Preprocessed feature array
        """
        try:
            x = np.array(sensor_data.get("x", []))
            y = np.array(sensor_data.get("y", []))
            z = np.array(sensor_data.get("z", []))
            
            if len(x) == 0 or len(y) == 0 or len(z) == 0:
                return None
            
            features = self._extract_features(x, y, z)
            return features
        
        except Exception as e:
            logger.error(f"Error preprocessing sensor data: {str(e)}")
            return None
    
    def _extract_features(self, x, y, z):
        """Extract statistical features from sensor axes"""
        features = []
        
        for axis in [x, y, z]:
            features.extend([
                np.mean(axis),
                np.std(axis),
                np.max(axis),
                np.min(axis),
                np.median(axis),
            ])
        
        magnitude = np.sqrt(x**2 + y**2 + z**2)
        features.extend([
            np.mean(magnitude),
            np.std(magnitude),
        ])
        
        return np.array(features).reshape(1, -1)
    
    def predict(self, sensor_data):
        """
        Predict respiratory condition from sensor data
        
        Args:
            sensor_data: Dict with accelerometer readings
        
        Returns:
            Dict with condition, confidence, and class scores
        """
        if self.model is None:
            return self._mock_prediction()
        
        try:
            features = self.preprocess_sensor_data(sensor_data)
            if features is None:
                return self._mock_prediction()
            
            predictions = self.model.predict(features, verbose=0)
            scores = predictions[0]
            
            predicted_class = np.argmax(scores)
            confidence = float(scores[predicted_class])
            
            return {
                "condition": RESPIRATORY_CONDITIONS[predicted_class],
                "confidence": confidence,
                "scores": scores.tolist(),
                "modality": "sensor"
            }
        
        except Exception as e:
            logger.error(f"Sensor prediction error: {str(e)}")
            return self._mock_prediction()
    
    def _mock_prediction(self):
        """Return mock prediction for testing"""
        scores = np.random.dirichlet(np.ones(len(RESPIRATORY_CONDITIONS)))
        predicted_class = np.argmax(scores)
        return {
            "condition": RESPIRATORY_CONDITIONS[predicted_class],
            "confidence": float(scores[predicted_class]),
            "scores": scores.tolist(),
            "modality": "sensor",
            "mock": True
        }
