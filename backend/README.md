# AI Medical Diagnostics System

An intelligent multimodal respiratory disease detection system using audio, video, and sensor data.

## Overview

This system combines three AI models to diagnose respiratory conditions:
- **Audio Model**: Analyzes respiratory sounds (coughs, breathing patterns)
- **Video Model**: Analyzes visual respiratory indicators (chest movement, breathing rate, distress)
- **Sensor Model**: Analyzes vibration/acceleration data from sensors or stethoscope devices

## Supported Conditions

The classes follow what public data can actually support (see "Real-data audio models" below):

| Class | Built from (ICBHI 2017 diagnoses) |
|---|---|
| `healthy_lungs` | Healthy |
| `chronic_respiratory_disease` | COPD, bronchiectasis, asthma |
| `acute_respiratory_infection` | Pneumonia, URTI, LRTI, bronchiolitis |

A separate cough model reports cough type (`cough_dry` / `cough_wet`) as a finding.
Hantavirus and "bacterial respiratory disease" were removed: no public recordings exist for them.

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

### 2. Real-data audio models (recommended)

```bash
python prepare_datasets.py --download   # ~3.5 GB: ICBHI 2017 + COUGHVID v3, then builds features
python train_audio_model.py --task lung  # healthy / chronic / acute  (patient-grouped 5-fold CV + final model)
python train_audio_model.py --task cough # dry / wet cough           (5-fold CV + final model)
```

Weights are written to `ml_models/weights/{lung_sound,cough}_model.npz` together with
`{lung,cough}_metrics.json` (cross-validation results). ffmpeg must be on PATH to decode
COUGHVID's webm/ogg files. Pre-trained weights are already in `ml_models/weights/`.

See `ml_models/weights/TRAINING_REPORT.md` for the data sources, label mapping and results.

### 2a. Pretrained (PANNs) models - used by default when available

```bash
python prepare_datasets.py --download-panns      # 358 MB PANNs Cnn14 weights (needed to run them)
# to retrain from scratch:
python prepare_datasets.py --download --download-extra   # + SPRSound, KAUH (~5 GB)
python prepare_datasets.py --panns               # PANNs features (~1.5 h on CPU)
python train_pretrained_models.py                # CV, leave-one-dataset-out, final heads
```

The lung model also returns crackle/wheeze findings (experimental); the cough model
segments the coughs first. Without PyTorch or the PANNs weights the backend uses the
log-mel models automatically.

### 2b. Synthetic Training Data (video / sensor only)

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

- audio_file: audio file (optional; wav/webm/ogg/m4a)
- audio_type: "lung" (default, stethoscope/breath -> diagnosis) or "cough" (-> dry/wet finding)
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
  "prediction": "chronic_respiratory_disease",
  "confidence": 0.87,
  "class_scores": {"healthy_lungs": 0.05, "chronic_respiratory_disease": 0.87, "acute_respiratory_infection": 0.08},
  "modalities_used": ["audio"],
  "modalities_skipped": ["video"],
  "mock": false,
  "findings": {},
  "scores": {
    "audio": 0.85,
    "video": 0.89,
    "sensor": 0.86
  }
}
```

## Model Architecture

### Audio Models - trained on real data
- Default: frozen PANNs Cnn14 (AudioSet) embeddings + linear heads. Lung model trained on
  ICBHI 2017 + SPRSound + KAUH, cough model on COUGHVID v3 (segmented coughs, soft expert labels),
  plus a crackle/wheeze detector trained on SPRSound events
- Cross-dataset tests show diagnosis does not yet transfer to new hospitals/devices - see the report
- Fallback (no PyTorch / no PANNs weights): the log-mel models below (ICBHI 2017, COUGHVID v3)
- Input: 10 s windows, 64-band log-mel spectrogram (22.05 kHz, up to 8 kHz), 64 x 431
- Deployed: logistic regression on per-band mean/std (NumPy-only inference). It matched
  or beat the CNN in patient-grouped cross-validation (lung 0.67 vs 0.56 balanced accuracy,
  cough 0.60 vs 0.59)
- Optional CNN (`--arch cnn`): strided Conv2D stem + 4 conv blocks + global average pooling
- Lung-sound model: healthy / chronic / acute, window scores averaged over the recording
- Cough model: dry / wet
- Full results and limitations: `ml_models/weights/TRAINING_REPORT.md`

### Video Model (3D CNN)
- Input: Video frames (224×224)
- Architecture: 3D convolutions for temporal features
- Output: classification over the shared diagnosis classes (still synthetic data)

### Sensor Model (Dense)
- Input: 17 statistical features from accelerometer data
- Architecture: Dense layers with dropout
- Output: classification over the shared diagnosis classes (still synthetic data)

### Ensemble
- Weighted voting: 40% audio, 35% video, 25% sensor
- Modalities without trained weights (mock output) are left out of the vote and listed in `modalities_skipped`
- Confidence threshold: 0.6

## Training Data Format

### Audio
```
data/raw/audio/
├── healthy_lungs/
│   ├── sample_0001.wav
│   ├── sample_0002.wav
│   └── ...
├── chronic_respiratory_disease/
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
    "condition": "chronic_respiratory_disease",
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
