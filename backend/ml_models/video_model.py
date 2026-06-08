import numpy as np
import cv2
import logging
from config import VIDEO_FRAME_RATE, VIDEO_DURATION, VIDEO_HEIGHT, VIDEO_WIDTH, RESPIRATORY_CONDITIONS

logger = logging.getLogger(__name__)


class VideoModel:
    """Video-based respiratory analysis"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.frame_rate = VIDEO_FRAME_RATE
        self.duration = VIDEO_DURATION
        self.height = VIDEO_HEIGHT
        self.width = VIDEO_WIDTH
        
        if model_path:
            self.load(model_path)
    
    def load(self, model_path):
        """Load trained model"""
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(model_path)
            logger.info(f"Video model loaded from {model_path}")
        except Exception as e:
            logger.error(f"Error loading video model: {str(e)}")
    
    def extract_frames(self, video_path):
        """
        Extract frames from video
        
        Args:
            video_path: Path to video file
        
        Returns:
            List of frames and optical flow
        """
        try:
            cap = cv2.VideoCapture(video_path)
            frames = []
            prev_gray = None
            flows = []
            
            frame_count = 0
            max_frames = int(self.frame_rate * self.duration)
            
            while cap.isOpened() and frame_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.resize(frame, (self.width, self.height))
                frames.append(frame)
                
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if prev_gray is not None:
                    flow = cv2.calcOpticalFlowFarneback(
                        prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
                    )
                    flows.append(flow)
                
                prev_gray = gray
                frame_count += 1
            
            cap.release()
            
            return np.array(frames), np.array(flows) if flows else None
        
        except Exception as e:
            logger.error(f"Error extracting frames: {str(e)}")
            return None, None
    
    def predict(self, video_path):
        """
        Predict respiratory condition from video
        
        Args:
            video_path: Path to video file
        
        Returns:
            Dict with condition, confidence, and class scores
        """
        if self.model is None:
            return self._mock_prediction()
        
        try:
            frames, flows = self.extract_frames(video_path)
            if frames is None or len(frames) == 0:
                return self._mock_prediction()
            
            frames = frames.astype("float32") / 255.0
            
            predictions = self.model.predict(frames[np.newaxis, ...], verbose=0)
            scores = predictions[0]
            
            predicted_class = np.argmax(scores)
            confidence = float(scores[predicted_class])
            
            return {
                "condition": RESPIRATORY_CONDITIONS[predicted_class],
                "confidence": confidence,
                "scores": scores.tolist(),
                "modality": "video"
            }
        
        except Exception as e:
            logger.error(f"Video prediction error: {str(e)}")
            return self._mock_prediction()
    
    def _mock_prediction(self):
        """Return mock prediction for testing"""
        scores = np.random.dirichlet(np.ones(len(RESPIRATORY_CONDITIONS)))
        predicted_class = np.argmax(scores)
        return {
            "condition": RESPIRATORY_CONDITIONS[predicted_class],
            "confidence": float(scores[predicted_class]),
            "scores": scores.tolist(),
            "modality": "video",
            "mock": True
        }
