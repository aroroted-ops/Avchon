import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "ml_models" / "weights"
DATASET_DIR = BASE_DIR / "data" / "datasets"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, DATASET_DIR, PROCESSED_DIR, RAW_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model paths
AUDIO_MODEL_PATH = MODELS_DIR / "audio_model.h5"
VIDEO_MODEL_PATH = MODELS_DIR / "video_model.h5"
SENSOR_MODEL_PATH = MODELS_DIR / "sensor_model.h5"

# Audio processing
SAMPLE_RATE = 22050
AUDIO_DURATION = 10  # seconds
N_MELS = 128
N_FFTX = 2048

# Video processing
VIDEO_FRAME_RATE = 30
VIDEO_DURATION = 10  # seconds
VIDEO_HEIGHT = 224
VIDEO_WIDTH = 224

# Sensor processing
SENSOR_SAMPLE_RATE = 100
SENSOR_CHANNELS = 3  # x, y, z axes

# Classes
RESPIRATORY_CONDITIONS = {
    0: "healthy_lungs",
    1: "asthma",
    2: "pneumonia",
    3: "cough_dry",
    4: "cough_wet",
    5: "hantavirus",
    6: "bacterial_respiratory_disease"
}

NUM_CLASSES = len(RESPIRATORY_CONDITIONS)

# Model training params
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Ensemble weights
AUDIO_WEIGHT = 0.4
VIDEO_WEIGHT = 0.35
SENSOR_WEIGHT = 0.25

# Confidence threshold for diagnosis
CONFIDENCE_THRESHOLD = 0.6
