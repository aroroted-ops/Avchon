# AI Medical Diagnostics — Model Architecture

This document specifies the machine learning and signal-processing architectures across the repository:

1. **Part I — Deep Learning Backend (`backend/` & `native/src/cpp/neural_net.cpp`)**: Three modality-specific neural networks (Audio 2D CNN, Video 3D CNN, Sensor Dense NN) combined via weighted ensemble voting across **7 respiratory classes**.
2. **Part II — Root Multimodal Fusion Engine (`fusion_engine.py` & `native/src/cpp/fusion_engine.cpp`)**: A 31-feature multimodal clinical fusion pipeline (`StandardScaler` + calibrated 300-tree `RandomForestClassifier`) across **8 respiratory classes**.

---

## Part I: Deep Learning Backend (`backend/` — 7 Classes)

```
┌─────────────────────────────────────────────────────────────────┐
│                     Input Modalities                            │
│    Audio (WAV)    │    Video (MP4)    │    Sensor (JSON)        │
└─────────┬─────────┴────────┬──────────┴────────────┬────────────┘
          │                  │                       │
      PREPROCESSING      PREPROCESSING           PREPROCESSING
          │                  │                       │
    ┌─────▼──────┐    ┌──────▼──────┐        ┌───────▼────────┐
    │ Mel Spec   │    │ Frame Seq   │        │ Statistical    │
    │ (128 × T)  │    │ (T×224×224) │        │ Features (17)  │
    └─────┬──────┘    └──────┬──────┘        └───────┬────────┘
          │                  │                       │
    ┌─────▼──────────┐ ┌─────▼──────────┐    ┌───────▼────────┐
    │ Audio 2D CNN   │ │ Video 3D CNN   │    │ Sensor Dense   │
    │ GAP + Dense    │ │ GAP + Dense    │    │ 128→64→32→7    │
    └─────┬──────────┘ └─────┬──────────┘    └───────┬────────┘
          │                  │                       │
       Scores[7]          Scores[7]              Scores[7]
          │                  │                       │
          └──────────────────┼───────────────────────┘
                             │
                    ┌────────▼────────┐
                    │ Ensemble Voting │
                    │ (0.40 / 0.35 /  │
                    │  0.25 weighted) │
                    └────────┬────────┘
                             │
                    ┌────────▼─────────┐
                    │ Final Prediction │
                    │ + Confidence     │
                    └──────────────────┘
```

### Target Classes (`backend/config.py`)

| Index | Condition Key |
|-------|---------------|
| `0` | `healthy_lungs` |
| `1` | `asthma` |
| `2` | `pneumonia` |
| `3` | `cough_dry` |
| `4` | `cough_wet` |
| `5` | `hantavirus` |
| `6` | `bacterial_respiratory_disease` |

---

### 1. Audio Model (`backend/ml_models/audio_model.py`, `backend/train_audio_model.py`)

#### Input & Preprocessing
- **Sample rate**: `22050` Hz (`SAMPLE_RATE`)
- **Duration**: `10` seconds (`AUDIO_DURATION`, padded/truncated to `220,500` samples)
- **Mel Spectrogram**: `N_MELS = 128`, `N_FFTX = 2048` (`librosa.feature.melspectrogram` → `librosa.power_to_db(..., ref=np.max)`)
- **Tensor shape**: `(128, T, 1)` where `T ≈ 431` frames

#### Network Architecture (`build_audio_model`)
```
Input(shape=(128, T, 1))
  ├─ Conv2D(32, (3, 3), activation='relu', padding='same')
  ├─ BatchNormalization() → MaxPooling2D((2, 2)) → Dropout(0.25)
  ├─ Conv2D(64, (3, 3), activation='relu', padding='same')
  ├─ BatchNormalization() → MaxPooling2D((2, 2)) → Dropout(0.25)
  ├─ Conv2D(128, (3, 3), activation='relu', padding='same')
  ├─ BatchNormalization() → MaxPooling2D((2, 2)) → Dropout(0.25)
  ├─ GlobalAveragePooling2D()
  ├─ Dense(256, activation='relu') → BatchNormalization() → Dropout(0.5)
  ├─ Dense(128, activation='relu') → BatchNormalization() → Dropout(0.5)
  └─ Dense(7, activation='softmax')
```
- Using `GlobalAveragePooling2D()` avoids flattening large spatial feature maps, keeping parameter count compact (`~144K` parameters instead of tens of millions) and supporting variable `T`.
- Mirrors `avchon::BackendAudioModel` in `native/include/avchon/neural_net.hpp`.

---

### 2. Video Model (`backend/ml_models/video_model.py`, `backend/train_video_model.py`)

#### Input & Preprocessing
- **Frame rate**: `30` fps (`VIDEO_FRAME_RATE`)
- **Duration**: `10` seconds (`VIDEO_DURATION`, up to `300` frames)
- **Resolution**: `224 × 224` RGB (`VIDEO_HEIGHT`, `VIDEO_WIDTH`), normalized to `[0, 1]`
- **Frame extraction**: `VideoModel.extract_frames` decodes resized RGB frames and also computes Farneback dense optical flow (`cv2.calcOpticalFlowFarneback`) between consecutive grayscale frames. `VideoModel.predict` passes normalized RGB sequences `(1, T, 224, 224, 3)` into the 3D CNN.

#### Network Architecture (`build_video_model`)
```
Input(shape=(T, 224, 224, 3))
  ├─ Conv3D(32, (3, 3, 3), activation='relu', padding='same')
  ├─ BatchNormalization() → MaxPooling3D((2, 2, 2)) → Dropout(0.25)
  ├─ Conv3D(64, (3, 3, 3), activation='relu', padding='same')
  ├─ BatchNormalization() → MaxPooling3D((2, 2, 2)) → Dropout(0.25)
  ├─ Conv3D(128, (3, 3, 3), activation='relu', padding='same')
  ├─ BatchNormalization() → MaxPooling3D((2, 2, 2)) → Dropout(0.25)
  ├─ GlobalAveragePooling3D()
  ├─ Dense(256, activation='relu') → BatchNormalization() → Dropout(0.5)
  ├─ Dense(128, activation='relu') → BatchNormalization() → Dropout(0.5)
  └─ Dense(7, activation='softmax')
```
- Mirrors `avchon::BackendVideoModel` in `native/include/avchon/neural_net.hpp`.

---

### 3. Sensor Model (`backend/ml_models/sensor_model.py`, `backend/train_sensor_model.py`)

#### Input & Feature Extraction (`17` Features)
- **Sample rate**: `100` Hz (`SENSOR_SAMPLE_RATE`), `3` axes (`x`, `y`, `z`)
- For each axis (`x`, `y`, `z`): `mean`, `std`, `max`, `min`, `median` (`15` features)
- For Euclidean magnitude $m_i = \sqrt{x_i^2 + y_i^2 + z_i^2}$: `mean(m)`, `std(m)` (`2` features)
- **Total input dimension**: `17`

#### Network Architecture (`build_sensor_model`)
```
Input(shape=(17,))
  ├─ Dense(128, activation='relu') → BatchNormalization() → Dropout(0.3)
  ├─ Dense(64,  activation='relu') → BatchNormalization() → Dropout(0.3)
  ├─ Dense(32,  activation='relu') → BatchNormalization() → Dropout(0.3)
  └─ Dense(7,   activation='softmax')
```
- Mirrors `avchon::BackendSensorModel` in `native/include/avchon/neural_net.hpp` (trained in pure C++17 with Adam + cross-entropy and persisted to `.avm` binary format).

---

### 4. Weighted Ensemble (`backend/ml_models/model_manager.py`)

```python
AUDIO_WEIGHT = 0.40
VIDEO_WEIGHT = 0.35
SENSOR_WEIGHT = 0.25
CONFIDENCE_THRESHOLD = 0.60
```

- Active modality probability vectors (`scores` of length 7) are multiplied by their modality weights and divided by `total_weight` (the sum of weights for provided modalities), giving automatic renormalization when 1 or 2 modalities are omitted.
- Output returns `{ condition, confidence, scores, meets_threshold }`.
- When `.h5` weights are not loaded, `AudioModel`, `VideoModel`, and `SensorModel` return fallback `_mock_prediction()` vectors (`"mock": True`).

---

## Part II: Root Multimodal Fusion Engine (`fusion_engine.py` & `native/` — 8 Classes)

The root diagnostic engine (`main.py`, `api.py`, `fusion_engine.py`, and its C11/C++17 mirror in `native/`) extracts **31 clinical & signal features** across three modalities and trains a calibrated Random Forest classifier.

### Target Classes (`conditions.py`)

| Key | Name | Severity |
|-----|------|----------|
| `normal` | Normal | `0` (None) |
| `bronchitis` | Acute Bronchitis | `1` (Mild) |
| `asthma` | Asthma | `2` (Moderate) |
| `pneumonia` | Pneumonia | `3` (Severe) |
| `copd` | COPD / Emphysema | `3` (Severe) |
| `pleural_effusion` | Pleural Effusion | `3` (Severe) |
| `pneumothorax` | Pneumothorax | `4` (Critical) |
| `pulmonary_edema` | Pulmonary Oedema | `4` (Critical) |

### 31-Feature Vector Layout

1. **Audio (`audio_analyzer.py` / `audio_analyzer.c`) — 13 features** (`4000` Hz sample rate):
   - `rms_energy`, `zcr`, `energy_low` (50–200 Hz), `energy_mid` (200–500 Hz), `energy_wheeze` (400–900 Hz), `energy_high` (900–2000 Hz), `spectral_centroid`, `spectral_rolloff` (85%), `energy_variance`, `energy_kurtosis`, `wheeze_periodicity`, `breath_intensity` (90th percentile), `ie_ratio`.
2. **Touch / Palpation (`touch_analyzer.py` / `touch_analyzer.c`) — 9 features**:
   - `percussion_left`, `percussion_right` (1–5 scale), `fremitus_left`, `fremitus_right` (0–3 scale), `expansion_left`, `expansion_right` (cm), `expansion_asymmetry`, `tracheal_deviation` (cm), `chest_rigidity` (0–3).
3. **Video / Chest Motion (`video_analyzer.py` / `video_analyzer.c`) — 9 features** (`30` fps):
   - `respiratory_rate`, `ie_ratio`, `regularity`, `symmetry`, `accessory_muscle`, `cyanosis`, `effort`, `amplitude`, `pattern_code`.
   - Real-video processing applies a 3rd-order Butterworth low-pass filter (`filtfilt`) and peak/trough detection (`find_peaks`) to extract breathing cycles and I:E ratio.

### Classifier Pipeline

- **Python (`fusion_engine.py`)**: `StandardScaler()` → `CalibratedClassifierCV(RandomForestClassifier(n_estimators=300, min_samples_split=4, class_weight="balanced", random_state=42), cv=3, method="sigmoid")`, saved to `model.joblib`.
- **Native C++17 (`native/src/cpp/random_forest.cpp`, `fusion_engine.cpp`)**: `StandardScaler` + 300-tree CART Gini `RandomForestClassifier`, saved to `model.bin`.
- **Training Data**: Uses the Kaggle `Respiratory_Sound_Database` (`patient_diagnosis.csv` + WAV files) if present under `data/Respiratory_Sound_Database/Respiratory_Sound_Database/`, or synthesizes `500` samples per condition (`4,000` total) via the three domain simulators.

---

## Appendix: Configuration Summary (`backend/config.py`)

```python
SAMPLE_RATE = 22050
AUDIO_DURATION = 10
N_MELS = 128
N_FFTX = 2048

VIDEO_FRAME_RATE = 30
VIDEO_DURATION = 10
VIDEO_HEIGHT = 224
VIDEO_WIDTH = 224

SENSOR_SAMPLE_RATE = 100
SENSOR_CHANNELS = 3

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

AUDIO_WEIGHT = 0.4
VIDEO_WEIGHT = 0.35
SENSOR_WEIGHT = 0.25
CONFIDENCE_THRESHOLD = 0.6
```
