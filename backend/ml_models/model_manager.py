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
        self.cough_model = None
    
    def load_models(self):
        """Load all models; each one independently, so one failure doesn't block the rest"""
        from ml_models.audio_model import AudioModel, CoughModel

        loaders = {
            "audio_model": lambda: AudioModel(),
            "cough_model": lambda: CoughModel(),
            "video_model": lambda: __import__("ml_models.video_model", fromlist=["VideoModel"]).VideoModel(),
            "sensor_model": lambda: __import__("ml_models.sensor_model", fromlist=["SensorModel"]).SensorModel(),
        }
        for attr, make in loaders.items():
            try:
                setattr(self, attr, make())
            except Exception as e:
                logger.error(f"Error loading {attr}: {str(e)}")
        logger.info("Model status: %s", self.get_status())
    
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
        weights = {"audio": AUDIO_WEIGHT, "video": VIDEO_WEIGHT, "sensor": SENSOR_WEIGHT}
        provided = {"audio": audio, "video": video, "sensor": sensor}
        scores = np.zeros(len(RESPIRATORY_CONDITIONS))
        total_weight = 0
        used, skipped = [], []

        for name, pred in provided.items():
            if pred is None:
                continue
            # Untrained models return random "mock" scores; fusing those with a
            # real model's output would only add noise, so leave them out.
            if pred.get("mock"):
                skipped.append(name)
                continue
            s = np.asarray(pred.get("scores", []), dtype=float)
            if s.shape != scores.shape:
                logger.warning("%s scores have shape %s, expected %s - skipped",
                               name, s.shape, scores.shape)
                skipped.append(name)
                continue
            scores += s * weights[name]
            total_weight += weights[name]
            used.append(name)

        if total_weight == 0:
            # nothing trained: fall back to the mock scores so the API still answers
            mocks = [p for p in provided.values() if p is not None]
            if not mocks:
                return {"condition": "unknown", "confidence": 0.0,
                        "error": "No valid predictions"}
            scores = np.mean([np.asarray(p["scores"], dtype=float) for p in mocks], axis=0)
            predicted_class = int(np.argmax(scores))
            return {
                "condition": RESPIRATORY_CONDITIONS[predicted_class],
                "confidence": float(scores[predicted_class]),
                "scores": scores.tolist(),
                "meets_threshold": False,
                "modalities_used": [],
                "modalities_skipped": skipped,
                "mock": True,
            }

        scores = scores / total_weight
        predicted_class = int(np.argmax(scores))
        confidence = float(scores[predicted_class])

        return {
            "condition": RESPIRATORY_CONDITIONS[predicted_class],
            "confidence": confidence,
            "scores": scores.tolist(),
            "meets_threshold": confidence >= CONFIDENCE_THRESHOLD,
            "modalities_used": used,
            "modalities_skipped": skipped,
            "mock": False,
        }

    def get_status(self):
        """Get status of loaded models (True only when trained weights are loaded)"""
        def trained(m):
            return m is not None and getattr(m, "model", None) is not None

        return {
            "audio_model_loaded": trained(self.audio_model),
            "cough_model_loaded": trained(self.cough_model),
            "video_model_loaded": trained(self.video_model),
            "sensor_model_loaded": trained(self.sensor_model),
            "ensemble_ready": all(trained(m) for m in
                                  (self.audio_model, self.video_model, self.sensor_model)),
        }


# Shared instance used by main.py and api/routes.py
model_manager = ModelManager()
model_manager.load_models()
