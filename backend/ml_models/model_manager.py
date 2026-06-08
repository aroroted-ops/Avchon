import numpy as np
import logging
from config import (
    AUDIO_WEIGHT, VIDEO_WEIGHT, SENSOR_WEIGHT,
    RESPIRATORY_CONDITIONS, CONFIDENCE_THRESHOLD
)

logger = logging.getLogger(__name__)


class ModelManager:
    """Manages all models and ensemble predictions"""
    
    def __init__(self):
        self.audio_model = None
        self.video_model = None
        self.sensor_model = None
    
    def load_models(self):
        """Load all trained models"""
        try:
            from ml_models.audio_model import AudioModel
            from ml_models.video_model import VideoModel
            from ml_models.sensor_model import SensorModel
            
            self.audio_model = AudioModel()
            self.video_model = VideoModel()
            self.sensor_model = SensorModel()
            
            logger.info("All models loaded successfully")
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
    
    def ensemble_predict(self, audio=None, video=None, sensor=None):
        """
        Combine predictions from all modalities
        
        Args:
            audio: Audio model prediction dict
            video: Video model prediction dict
            sensor: Sensor model prediction dict
        
        Returns:
            Dict with condition and confidence
        """
        scores = np.zeros(len(RESPIRATORY_CONDITIONS))
        total_weight = 0
        
        if audio is not None:
            audio_scores = audio.get("scores", np.zeros(len(RESPIRATORY_CONDITIONS)))
            scores += np.array(audio_scores) * AUDIO_WEIGHT
            total_weight += AUDIO_WEIGHT
        
        if video is not None:
            video_scores = video.get("scores", np.zeros(len(RESPIRATORY_CONDITIONS)))
            scores += np.array(video_scores) * VIDEO_WEIGHT
            total_weight += VIDEO_WEIGHT
        
        if sensor is not None:
            sensor_scores = sensor.get("scores", np.zeros(len(RESPIRATORY_CONDITIONS)))
            scores += np.array(sensor_scores) * SENSOR_WEIGHT
            total_weight += SENSOR_WEIGHT
        
        if total_weight == 0:
            return {
                "condition": "unknown",
                "confidence": 0.0,
                "error": "No valid predictions"
            }
        
        scores = scores / total_weight
        
        predicted_class = np.argmax(scores)
        confidence = float(scores[predicted_class])
        
        return {
            "condition": RESPIRATORY_CONDITIONS[predicted_class],
            "confidence": confidence,
            "scores": scores.tolist(),
            "meets_threshold": confidence >= CONFIDENCE_THRESHOLD
        }
    
    def get_status(self):
        """Get status of loaded models"""
        return {
            "audio_model_loaded": self.audio_model is not None,
            "video_model_loaded": self.video_model is not None,
            "sensor_model_loaded": self.sensor_model is not None,
            "ensemble_ready": all([
                self.audio_model is not None,
                self.video_model is not None,
                self.sensor_model is not None
            ])
        }
