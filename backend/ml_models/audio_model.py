import numpy as np
import librosa
import logging
from config import SAMPLE_RATE, AUDIO_DURATION, N_MELS, N_FFTX, RESPIRATORY_CONDITIONS

logger = logging.getLogger(__name__)


class AudioModel:
    """Audio respiratory sound classifier"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.sample_rate = SAMPLE_RATE
        self.duration = AUDIO_DURATION
        self.n_mels = N_MELS
        self.n_fft = N_FFTX
        
        if model_path:
            self.load(model_path)
    
    def load(self, model_path):
        """Load trained model"""
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            logger.info(f"Audio model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading audio model: {str(e)}")
    
    def preprocess_audio(self, audio_path):
        """
        Load and preprocess audio file
        
        Args:
            audio_path: Path to WAV file
        
        Returns:
            Mel spectrogram
        """
        try:
            y, sr = librosa.load(audio_path, sr=self.sample_rate, duration=self.duration)
            
            if len(y) < self.sample_rate * self.duration:
                y = np.pad(y, (0, self.sample_rate * self.duration - len(y)))
            
            mel_spec = librosa.feature.melspectrogram(
                y=y, sr=sr, n_mels=self.n_mels, n_fft=self.n_fft
            )
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            return mel_spec_db
        
        except Exception as e:
            logger.error(f"Error preprocessing audio: {str(e)}")
            return None
    
    def predict(self, audio_path):
        """
        Predict respiratory condition from audio
        
        Args:
            audio_path: Path to WAV file
        
        Returns:
            Dict with condition, confidence, and class scores
        """
        if self.model is None:
            return self._mock_prediction()
        
        try:
            mel_spec = self.preprocess_audio(audio_path)
            if mel_spec is None:
                return self._mock_prediction()
            
            mel_spec = np.expand_dims(mel_spec, axis=(0, -1))
            
            predictions = self.model.predict(mel_spec, verbose=0)
            scores = predictions[0]
            
            predicted_class = np.argmax(scores)
            confidence = float(scores[predicted_class])
            
            return {
                "condition": RESPIRATORY_CONDITIONS[predicted_class],
                "confidence": confidence,
                "scores": scores.tolist(),
                "modality": "audio"
            }
        
        except Exception as e:
            logger.error(f"Audio prediction error: {str(e)}")
            return self._mock_prediction()
    
    def _mock_prediction(self):
        """Return mock prediction for testing"""
        scores = np.random.dirichlet(np.ones(len(RESPIRATORY_CONDITIONS)))
        predicted_class = np.argmax(scores)
        return {
            "condition": RESPIRATORY_CONDITIONS[predicted_class],
            "confidence": float(scores[predicted_class]),
            "scores": scores.tolist(),
            "modality": "audio",
            "mock": True
        }
