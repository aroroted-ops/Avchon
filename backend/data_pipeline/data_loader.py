import os
import json
import numpy as np
import pandas as pd
import librosa
import cv2
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from config import (
    SAMPLE_RATE, AUDIO_DURATION, N_MELS, N_FFTX,
    VIDEO_HEIGHT, VIDEO_WIDTH, VIDEO_FRAME_RATE,
    RESPIRATORY_CONDITIONS, BATCH_SIZE, TEST_SPLIT, VALIDATION_SPLIT
)

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and organize training data"""
    
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def load_audio_data(self, audio_dir):
        """
        Load audio files and labels
        
        Expected structure:
            audio_dir/
                healthy_lungs/
                    file1.wav
                asthma/
                    file1.wav
                ...
        """
        try:
            data = []
            labels = []
            
            condition_to_id = {v: k for k, v in RESPIRATORY_CONDITIONS.items()}
            
            for condition_dir in audio_dir.iterdir():
                if not condition_dir.is_dir():
                    continue
                
                condition = condition_dir.name
                if condition not in condition_to_id:
                    logger.warning(f"Unknown condition: {condition}")
                    continue
                
                label = condition_to_id[condition]
                
                for audio_file in condition_dir.glob("*.wav"):
                    data.append((str(audio_file), label))
                    labels.append(label)
            
            logger.info(f"Loaded {len(data)} audio files")
            return data, labels
        
        except Exception as e:
            logger.error(f"Error loading audio data: {str(e)}")
            return [], []
    
    def load_video_data(self, video_dir):
        """
        Load video files and labels
        
        Expected structure:
            video_dir/
                healthy_lungs/
                    file1.mp4
                asthma/
                    file1.mp4
                ...
        """
        try:
            data = []
            labels = []
            
            condition_to_id = {v: k for k, v in RESPIRATORY_CONDITIONS.items()}
            
            for condition_dir in video_dir.iterdir():
                if not condition_dir.is_dir():
                    continue
                
                condition = condition_dir.name
                if condition not in condition_to_id:
                    continue
                
                label = condition_to_id[condition]
                
                for video_file in condition_dir.glob("*.mp4"):
                    data.append((str(video_file), label))
                    labels.append(label)
            
            logger.info(f"Loaded {len(data)} video files")
            return data, labels
        
        except Exception as e:
            logger.error(f"Error loading video data: {str(e)}")
            return [], []
    
    def load_sensor_data(self, sensor_file):
        """
        Load sensor data from CSV or JSON
        
        Expected format (CSV):
            sensor_id, condition, x_values, y_values, z_values, ...
        
        Or JSON:
            [{
                "condition": "asthma",
                "x": [...],
                "y": [...],
                "z": [...]
            }]
        """
        try:
            data = []
            labels = []
            
            condition_to_id = {v: k for k, v in RESPIRATORY_CONDITIONS.items()}
            
            if sensor_file.endswith(".json"):
                with open(sensor_file, 'r') as f:
                    records = json.load(f)
                
                for record in records:
                    condition = record.get("condition")
                    if condition not in condition_to_id:
                        continue
                    
                    label = condition_to_id[condition]
                    data.append(record)
                    labels.append(label)
            
            elif sensor_file.endswith(".csv"):
                df = pd.read_csv(sensor_file)
                
                for _, row in df.iterrows():
                    condition = row.get("condition")
                    if condition not in condition_to_id:
                        continue
                    
                    label = condition_to_id[condition]
                    sensor_record = {k: v for k, v in row.items() if k != "condition"}
                    data.append(sensor_record)
                    labels.append(label)
            
            logger.info(f"Loaded {len(data)} sensor records")
            return data, labels
        
        except Exception as e:
            logger.error(f"Error loading sensor data: {str(e)}")
            return [], []
    
    def split_data(self, data, labels, test_size=TEST_SPLIT):
        """
        Split data into train, val, test sets
        """
        train_data, test_data, train_labels, test_labels = train_test_split(
            data, labels, test_size=test_size, random_state=42, stratify=labels
        )
        
        val_size = int(VALIDATION_SPLIT / (1 - test_size))
        train_data, val_data, train_labels, val_labels = train_test_split(
            train_data, train_labels, test_size=val_size, random_state=42, stratify=train_labels
        )
        
        return (train_data, train_labels), (val_data, val_labels), (test_data, test_labels)
