import os
import numpy as np
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


class DatasetGenerator:
    """Generate synthetic training data for testing"""
    
    @staticmethod
    def generate_synthetic_audio(condition, num_samples=100, output_dir="data/raw/audio"):
        """
        Generate synthetic audio samples for testing
        
        This creates placeholder audio files that can be used for
        testing the pipeline before real data is collected
        """
        import librosa
        import soundfile as sf
        from config import SAMPLE_RATE, AUDIO_DURATION, RESPIRATORY_CONDITIONS
        
        os.makedirs(f"{output_dir}/{condition}", exist_ok=True)
        
        for i in range(num_samples):
            y = np.random.randn(int(SAMPLE_RATE * AUDIO_DURATION))
            output_path = f"{output_dir}/{condition}/sample_{i:04d}.wav"
            
            sf.write(output_path, y, SAMPLE_RATE)
        
        logger.info(f"Generated {num_samples} synthetic audio samples for {condition}")
    
    @staticmethod
    def generate_synthetic_video(condition, num_samples=50, output_dir="data/raw/video"):
        """
        Generate synthetic video samples for testing
        """
        import cv2
        from config import VIDEO_HEIGHT, VIDEO_WIDTH, VIDEO_FRAME_RATE, VIDEO_DURATION
        
        os.makedirs(f"{output_dir}/{condition}", exist_ok=True)
        
        num_frames = int(VIDEO_FRAME_RATE * VIDEO_DURATION)
        
        for i in range(num_samples):
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_path = f"{output_dir}/{condition}/sample_{i:04d}.mp4"
            
            out = cv2.VideoWriter(output_path, fourcc, VIDEO_FRAME_RATE, (VIDEO_WIDTH, VIDEO_HEIGHT))
            
            for _ in range(num_frames):
                frame = np.random.randint(0, 255, (VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
                out.write(frame)
            
            out.release()
        
        logger.info(f"Generated {num_samples} synthetic video samples for {condition}")
    
    @staticmethod
    def generate_synthetic_sensor(condition, num_samples=200, output_dir="data/raw/sensor"):
        """
        Generate synthetic sensor data for testing
        """
        from config import SENSOR_SAMPLE_RATE, RESPIRATORY_CONDITIONS
        
        os.makedirs(output_dir, exist_ok=True)
        
        output_file = f"{output_dir}/sensor_data.json"
        
        data = []
        for i in range(num_samples):
            record = {
                "id": f"sample_{i:04d}",
                "condition": condition,
                "x": np.random.randn(int(SENSOR_SAMPLE_RATE * 10)).tolist(),
                "y": np.random.randn(int(SENSOR_SAMPLE_RATE * 10)).tolist(),
                "z": np.random.randn(int(SENSOR_SAMPLE_RATE * 10)).tolist(),
                "timestamp": datetime.now().isoformat()
            }
            data.append(record)
        
        with open(output_file, 'w') as f:
            json.dump(data, f)
        
        logger.info(f"Generated {num_samples} synthetic sensor samples for {condition}")
    
    @staticmethod
    def generate_all_synthetic_data(output_base="data/raw", samples_per_condition=50):
        """
        Generate complete synthetic dataset for all conditions
        """
        from config import RESPIRATORY_CONDITIONS
        
        conditions = list(RESPIRATORY_CONDITIONS.values())
        
        for condition in conditions:
            try:
                DatasetGenerator.generate_synthetic_audio(
                    condition, 
                    num_samples=samples_per_condition,
                    output_dir=f"{output_base}/audio"
                )
                DatasetGenerator.generate_synthetic_video(
                    condition,
                    num_samples=int(samples_per_condition / 2),
                    output_dir=f"{output_base}/video"
                )
                DatasetGenerator.generate_synthetic_sensor(
                    condition,
                    num_samples=samples_per_condition,
                    output_dir=f"{output_base}/sensor"
                )
            except Exception as e:
                logger.error(f"Error generating synthetic data for {condition}: {str(e)}")
        
        logger.info("Synthetic dataset generation complete")


class DatasetManager:
    """Manage datasets - track, validate, clean"""
    
    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.manifest_file = self.data_dir / "manifest.json"
    
    def create_manifest(self):
        """Create dataset manifest"""
        manifest = {
            "created": datetime.now().isoformat(),
            "audio": self._scan_directory(self.data_dir / "raw" / "audio"),
            "video": self._scan_directory(self.data_dir / "raw" / "video"),
            "sensor": self._scan_directory(self.data_dir / "raw" / "sensor"),
        }
        
        with open(self.manifest_file, 'w') as f:
            json.dump(manifest, f, indent=2)
        
        logger.info("Dataset manifest created")
        return manifest
    
    def _scan_directory(self, directory):
        """Scan directory and count files"""
        if not directory.exists():
            return {}
        
        result = {}
        for condition_dir in directory.iterdir():
            if condition_dir.is_dir():
                file_count = len(list(condition_dir.glob("*")))
                result[condition_dir.name] = file_count
        
        return result
    
    def get_dataset_stats(self):
        """Get statistics about the dataset"""
        if not self.manifest_file.exists():
            self.create_manifest()
        
        with open(self.manifest_file, 'r') as f:
            manifest = json.load(f)
        
        return manifest
