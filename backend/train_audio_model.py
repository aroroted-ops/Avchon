"""
Training script for audio classification model
"""
import sys
import os
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import tensorflow as tf
from tensorflow.keras import layers, models
from data_pipeline.data_loader import DataLoader
from data_pipeline.preprocessor import AudioPreprocessor
from utils.logger import setup_logging
from config import (
    NUM_CLASSES, BATCH_SIZE, EPOCHS, LEARNING_RATE,
    AUDIO_MODEL_PATH, N_MELS, AUDIO_DURATION, SAMPLE_RATE
)

logger = setup_logging("train_audio")


def build_audio_model(input_shape):
    """Build CNN model for audio spectrograms"""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        layers.GlobalAveragePooling2D(),
        
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model


def prepare_audio_data(data_dir="data/raw/audio", augment=True):
    """Load and preprocess audio data"""
    logger.info("Loading audio data...")
    
    data_dir = Path(data_dir)
    if not data_dir.exists():
        logger.error(f"Audio data directory not found: {data_dir}")
        return None, None, None, None
    
    preprocessor = AudioPreprocessor()
    X = []
    y = []
    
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
        
        for audio_file in condition_dir.glob("*.wav"):
            try:
                specs = preprocessor.preprocess(str(audio_file), augment=augment)
                if specs:
                    for spec in specs:
                        X.append(spec)
                        y.append(condition_id)
            except Exception as e:
                logger.warning(f"Error processing {audio_file}: {str(e)}")
    
    if len(X) == 0:
        logger.error("No audio data loaded")
        return None, None, None, None
    
    X = np.array(X)
    y = np.array(y)
    
    X = np.expand_dims(X, axis=-1)
    y_categorical = tf.keras.utils.to_categorical(y, NUM_CLASSES)
    
    logger.info(f"Loaded {len(X)} audio samples")
    logger.info(f"Shape: {X.shape}")
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    return X_train, X_val, X_test, (y_train, y_val, y_test)


def train_audio_model():
    """Train audio classification model"""
    logger.info("Training audio model...")
    
    X_train, X_val, X_test, (y_train, y_val, y_test) = prepare_audio_data()
    
    if X_train is None:
        logger.error("Failed to prepare training data")
        return
    
    input_shape = X_train.shape[1:]
    logger.info(f"Input shape: {input_shape}")
    
    model = build_audio_model(input_shape)
    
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
    
    AUDIO_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(AUDIO_MODEL_PATH))
    logger.info(f"Model saved to {AUDIO_MODEL_PATH}")


if __name__ == "__main__":
    train_audio_model()
