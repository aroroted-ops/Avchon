"""
Training script for sensor data model
"""
import sys
import os
import numpy as np
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import tensorflow as tf
from tensorflow.keras import layers, models
from data_pipeline.preprocessor import SensorPreprocessor
from utils.logger import setup_logging
from config import NUM_CLASSES, BATCH_SIZE, EPOCHS, LEARNING_RATE, SENSOR_MODEL_PATH

logger = setup_logging("train_sensor")


def build_sensor_model(input_dim=17):
    """Build model for sensor data"""
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model


def prepare_sensor_data(data_file="data/raw/sensor/sensor_data.json"):
    """Load and preprocess sensor data"""
    logger.info("Loading sensor data...")
    
    data_file = Path(data_file)
    if not data_file.exists():
        logger.error(f"Sensor data file not found: {data_file}")
        return None, None, None, None
    
    with open(data_file, 'r') as f:
        records = json.load(f)
    
    X = []
    y = []
    
    for record in records:
        try:
            condition = record.get("condition")
            from config import RESPIRATORY_CONDITIONS
            condition_id = {v: k for k, v in RESPIRATORY_CONDITIONS.items()}[condition]
            
            sensor_data = {k: v for k, v in record.items() if k in ['x', 'y', 'z']}
            features = SensorPreprocessor.extract_features(sensor_data)
            
            feature_vector = list(features.values())
            X.append(feature_vector)
            y.append(condition_id)
        except Exception as e:
            logger.warning(f"Error processing record: {str(e)}")
    
    if len(X) == 0:
        logger.error("No sensor data loaded")
        return None, None, None, None
    
    X = np.array(X)
    y = np.array(y)
    
    X_normalized = SensorPreprocessor.normalize(X)
    y_categorical = tf.keras.utils.to_categorical(y, NUM_CLASSES)
    
    logger.info(f"Loaded {len(X)} sensor samples")
    logger.info(f"Shape: {X.shape}")
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_normalized, y_categorical, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    return X_train, X_val, X_test, (y_train, y_val, y_test)


def train_sensor_model():
    """Train sensor classification model"""
    logger.info("Training sensor model...")
    
    X_train, X_val, X_test, (y_train, y_val, y_test) = prepare_sensor_data()
    
    if X_train is None:
        logger.error("Failed to prepare training data")
        return
    
    input_dim = X_train.shape[1]
    logger.info(f"Input dimension: {input_dim}")
    
    model = build_sensor_model(input_dim=input_dim)
    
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
    
    SENSOR_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(SENSOR_MODEL_PATH))
    logger.info(f"Model saved to {SENSOR_MODEL_PATH}")


if __name__ == "__main__":
    train_sensor_model()
