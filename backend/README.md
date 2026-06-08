# AI Medical Diagnostics System

An intelligent multimodal respiratory disease detection system using audio, video, and sensor data.

## Overview

This system combines three AI models to diagnose respiratory conditions:
- **Audio Model**: Analyzes respiratory sounds (coughs, breathing patterns)
- **Video Model**: Analyzes visual respiratory indicators (chest movement, breathing rate, distress)
- **Sensor Model**: Analyzes vibration/acceleration data from sensors or stethoscope devices

## Supported Conditions

The system can detect:
1. Healthy lungs
2. Asthma
3. Pneumonia
4. Cough (dry)
5. Cough (wet)
6. Hantavirus
7. Bacterial respiratory disease

## Project Structure

```
backend/
├── main.py                 # FastAPI server entry point
├── config.py              # Configuration and constants
├── requirements.txt       # Python dependencies
├── setup_data.py          # Generate synthetic training data
├── train_audio_model.py   # Train audio classifier
├── train_video_model.py   # Train video classifier
├── train_sensor_model.py  # Train sensor classifier
│
├── api/
│   └── routes/
│       └── diagnosis.py   # Diagnosis endpoints
│
├── ml_models/
│   ├── model_manager.py   # Ensemble prediction
│   ├── audio_model.py     # Audio classification
│   ├── video_model.py     # Video analysis
│   └── sensor_model.py    # Sensor data analysis
│
├── data_pipeline/
│   ├── data_loader.py     # Load datasets
│   ├── preprocessor.py    # Audio/video/sensor preprocessing
│   └── dataset_generator.py  # Generate synthetic data
│
└── utils/
    └── logger.py          # Logging setup
```

## Quick Start

### 1. Install Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Generate Synthetic Training Data

```bash
python setup_data.py
```

This creates mock datasets for all conditions across all three modalities (audio, video, sensor).

### 3. Train Models

```bash
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
```

Models will be saved to `backend/ml_models/weights/`

### 4. Start API Server

```bash
python main.py
```

Server runs on `http://localhost:8000`

## API Endpoints

### Health Check
```
GET /health
```

### Multimodal Diagnosis
```
POST /api/diagnose
Content-Type: multipart/form-data

- audio_file: WAV audio file (optional)
- video_file: MP4 video file (optional)
- sensor_data: JSON string with x, y, z arrays (optional)
```

### Single Modality Diagnosis
```
POST /api/diagnose/audio-only
POST /api/diagnose/video-only
POST /api/diagnose/sensor-only
```

## Response Format

```json
{
  "success": true,
  "prediction": "asthma",
  "confidence": 0.87,
  "scores": {
    "audio": 0.85,
    "video": 0.89,
    "sensor": 0.86
  }
}
```

## Model Architecture

### Audio Model (CNN)
- Input: Mel spectrograms (128 bands × time)
- Architecture: 3x Conv2D + pooling + dense layers
- Output: 7-class classification

### Video Model (3D CNN)
- Input: Video frames (224×224)
- Architecture: 3D convolutions for temporal features
- Output: 7-class classification

### Sensor Model (Dense)
- Input: 17 statistical features from accelerometer data
- Architecture: Dense layers with dropout
- Output: 7-class classification

### Ensemble
- Weighted voting: 40% audio, 35% video, 25% sensor
- Confidence threshold: 0.6

## Training Data Format

### Audio
```
data/raw/audio/
├── healthy_lungs/
│   ├── sample_0001.wav
│   ├── sample_0002.wav
│   └── ...
├── asthma/
│   └── ...
└── ...
```

### Video
```
data/raw/video/
├── healthy_lungs/
│   ├── sample_0001.mp4
│   └── ...
└── ...
```

### Sensor
```
data/raw/sensor/
└── sensor_data.json
```

JSON format:
```json
[
  {
    "condition": "asthma",
    "x": [values...],
    "y": [values...],
    "z": [values...]
  }
]
```

## Next Steps

1. **Collect Real Data**: Replace synthetic data with real respiratory recordings
2. **Fine-tune Models**: Train on your specific dataset
3. **Deploy Frontend**: Build Next.js UI for data input
4. **Integrate Database**: Store diagnostic results
5. **Add Authentication**: Secure patient data

## License

MIT
