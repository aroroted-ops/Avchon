import numpy as np
import librosa
import cv2
import logging
from config import SAMPLE_RATE, AUDIO_DURATION, N_MELS, N_FFTX

logger = logging.getLogger(__name__)


class AudioPreprocessor:
    """Audio preprocessing and augmentation"""
    
    def __init__(self):
        self.sample_rate = SAMPLE_RATE
        self.duration = AUDIO_DURATION
        self.n_mels = N_MELS
        self.n_fft = N_FFTX
    
    def load_and_resample(self, audio_path, sr=None):
        """Load audio and resample"""
        try:
            y, sr = librosa.load(audio_path, sr=sr or self.sample_rate)
            return y, sr
        except Exception as e:
            logger.error(f"Error loading audio {audio_path}: {str(e)}")
            return None, None
    
    def pad_or_truncate(self, y, duration=None):
        """Pad or truncate to fixed duration"""
        duration = duration or self.duration
        target_length = int(duration * self.sample_rate)
        
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)))
        else:
            y = y[:target_length]
        
        return y
    
    def to_mel_spectrogram(self, y, sr=None):
        """Convert to mel spectrogram"""
        sr = sr or self.sample_rate
        
        mel_spec = librosa.feature.melspectrogram(
            y=y, sr=sr, n_mels=self.n_mels, n_fft=self.n_fft
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def augment_audio(self, y, sr=None):
        """Augment audio with noise and time-stretching"""
        sr = sr or self.sample_rate
        
        augmented = []
        
        augmented.append(y)
        
        noise = np.random.normal(0, 0.005, len(y))
        augmented.append(y + noise)
        
        stretched = librosa.effects.time_stretch(y, rate=0.95)
        stretched = self.pad_or_truncate(stretched)
        augmented.append(stretched)
        
        stretched = librosa.effects.time_stretch(y, rate=1.05)
        stretched = self.pad_or_truncate(stretched)
        augmented.append(stretched)
        
        return augmented
    
    def preprocess(self, audio_path, augment=False):
        """Full preprocessing pipeline"""
        y, sr = self.load_and_resample(audio_path)
        if y is None:
            return None
        
        y = self.pad_or_truncate(y)
        
        if augment:
            audio_list = self.augment_audio(y, sr)
            spectrograms = [self.to_mel_spectrogram(a, sr) for a in audio_list]
            return spectrograms
        else:
            spec = self.to_mel_spectrogram(y, sr)
            return [spec]


class VideoPreprocessor:
    """Video preprocessing and augmentation"""
    
    def __init__(self, height=224, width=224, fps=30):
        self.height = height
        self.width = width
        self.fps = fps
    
    def extract_frames(self, video_path, max_frames=None):
        """Extract frames from video"""
        try:
            cap = cv2.VideoCapture(video_path)
            frames = []
            
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame = cv2.resize(frame, (self.width, self.height))
                frames.append(frame)
                
                frame_count += 1
                if max_frames and frame_count >= max_frames:
                    break
            
            cap.release()
            return np.array(frames)
        
        except Exception as e:
            logger.error(f"Error extracting frames: {str(e)}")
            return None
    
    def compute_optical_flow(self, frames):
        """Compute optical flow between frames"""
        flows = []
        prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        
        for frame in frames[1:]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            flows.append(flow)
            prev_gray = gray
        
        return np.array(flows)
    
    def augment_video(self, frames):
        """Augment video with rotations and flips"""
        augmented = [frames]
        
        flipped = np.array([cv2.flip(f, 1) for f in frames])
        augmented.append(flipped)
        
        return augmented
    
    def preprocess(self, video_path, augment=False):
        """Full video preprocessing pipeline"""
        frames = self.extract_frames(video_path)
        if frames is None:
            return None
        
        if augment:
            video_list = self.augment_video(frames)
            return video_list
        else:
            return [frames]


class SensorPreprocessor:
    """Sensor data preprocessing"""
    
    @staticmethod
    def normalize(data):
        """Normalize sensor data"""
        mean = np.mean(data)
        std = np.std(data)
        return (data - mean) / (std + 1e-8)
    
    @staticmethod
    def extract_features(sensor_data):
        """Extract statistical features from sensor data"""
        features = {}
        
        for axis in ['x', 'y', 'z']:
            if axis in sensor_data:
                data = np.array(sensor_data[axis])
                features[f"{axis}_mean"] = np.mean(data)
                features[f"{axis}_std"] = np.std(data)
                features[f"{axis}_max"] = np.max(data)
                features[f"{axis}_min"] = np.min(data)
        
        return features
