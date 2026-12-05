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
# Trained audio models are stored as portable weight files (.npz) plus the
# architecture in ml_models/audio_networks.py, so they load on any TF 2.x.
LUNG_SOUND_MODEL_PATH = MODELS_DIR / "lung_sound_model.npz"
COUGH_MODEL_PATH = MODELS_DIR / "cough_model.npz"
AUDIO_MODEL_PATH = LUNG_SOUND_MODEL_PATH  # kept for older imports
# Preferred models: linear heads on pretrained PANNs embeddings (need PyTorch and
# the PANNs Cnn14 weights in ml_models/weights/panns, see prepare_datasets.py --download-panns).
# If either is missing the NumPy-only log-mel models above are used instead.
LUNG_SOUND_PANNS_MODEL_PATH = MODELS_DIR / "lung_sound_model_panns.npz"
COUGH_PANNS_MODEL_PATH = MODELS_DIR / "cough_model_panns.npz"
PANNS_DIR = MODELS_DIR / "panns"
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
# Remapped to what public data actually supports (ICBHI 2017 + COUGHVID v3).
#   chronic_respiratory_disease  = COPD, bronchiectasis, asthma
#   acute_respiratory_infection  = pneumonia, URTI, LRTI, bronchiolitis
# Hantavirus and "bacterial respiratory disease" were dropped: no public
# recordings exist for them. Cough type (dry/wet) is a separate finding from
# its own model, not a diagnosis, so it is not part of the fused classes.
LUNG_SOUND_CLASSES = {
    0: "healthy_lungs",
    1: "chronic_respiratory_disease",
    2: "acute_respiratory_infection",
}
COUGH_CLASSES = {
    0: "cough_dry",
    1: "cough_wet",
}

# Diagnosis label space shared by the audio, video and sensor models + ensemble
RESPIRATORY_CONDITIONS = LUNG_SOUND_CLASSES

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
