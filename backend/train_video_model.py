"""
Training script for video classification model
"""
import sys
import os
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import tensorflow as tf
from tensorflow.keras import layers, models
from data_pipeline.data_loader import DataLoader
from data_pipeline.preprocessor import VideoPreprocessor
from utils.logger import setup_logging
from config import (
    NUM_CLASSES, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    VIDEO_MODEL_PATH, VIDEO_HEIGHT, VIDEO_WIDTH, VIDEO_FRAME_RATE, VIDEO_DURATION
)

logger = setup_logging("train_video")


def build_video_model(input_shape):
    """Build CNN model for video frames"""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        layers.Conv3D(32, (3, 3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling3D((2, 2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv3D(64, (3, 3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling3D((2, 2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv3D(128, (3, 3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling3D((2, 2, 2)),
        layers.Dropout(0.25),
        
        layers.GlobalAveragePooling3D(),
        
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model


def prepare_video_data(data_dir="data/raw/video", augment=True):
    """Load and preprocess video data"""
    logger.info("Loading video data...")
    
    data_dir = Path(data_dir)
    if not data_dir.exists():
        logger.error(f"Video data directory not found: {data_dir}")
        return None, None, None, None
    
    preprocessor = VideoPreprocessor(height=VIDEO_HEIGHT, width=VIDEO_WIDTH)
    X = []
    y = []
    
    max_frames = int(VIDEO_FRAME_RATE * VIDEO_DURATION)
    
    for condition_dir in data_dir.iterdir():
        if not condition_dir.is_dir():
            continue
        
        condition = condition_dir.name
        try:
            from config import RESPIRATORY_CONDITIONS
            condition_id = {v: k for k, v in RESPIRATORY_CONDITIONS.items()}[condition]
        except KeyError:
            logger.warning(f"Unknown condition: {condition}")
            continue
        
        for video_file in condition_dir.glob("*.mp4"):
            try:
                videos = preprocessor.preprocess(str(video_file), augment=augment)
                if videos:
                    for video_frames in videos:
                        if len(video_frames) > 0:
                            if len(video_frames) < max_frames:
                                padding = np.zeros((max_frames - len(video_frames), VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
                                video_frames = np.vstack([video_frames, padding])
                            else:
                                video_frames = video_frames[:max_frames]
                            
                            X.append(video_frames)
                            y.append(condition_id)
            except Exception as e:
                logger.warning(f"Error processing {video_file}: {str(e)}")
    
    if len(X) == 0:
        logger.error("No video data loaded")
        return None, None, None, None
    
    X = np.array(X)
    y = np.array(y)
    
    X = X.astype('float32') / 255.0
    y_categorical = tf.keras.utils.to_categorical(y, NUM_CLASSES)
    
    logger.info(f"Loaded {len(X)} video samples")
    logger.info(f"Shape: {X.shape}")
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    return X_train, X_val, X_test, (y_train, y_val, y_test)


def train_video_model():
    """Train video classification model"""
    logger.info("Training video model...")
    
    X_train, X_val, X_test, (y_train, y_val, y_test) = prepare_video_data()
    
    if X_train is None:
        logger.error("Failed to prepare training data")
        return
    
    input_shape = X_train.shape[1:]
    logger.info(f"Input shape: {input_shape}")
    
    model = build_video_model(input_shape)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    logger.info("Starting training...")
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        verbose=1
    )
    
    logger.info("Evaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    logger.info(f"Test accuracy: {test_acc:.4f}")
    
    VIDEO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(VIDEO_MODEL_PATH))
    logger.info(f"Model saved to {VIDEO_MODEL_PATH}")


if __name__ == "__main__":
    train_video_model()
