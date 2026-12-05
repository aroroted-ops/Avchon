# Avchon — Model Architecture

This document specifies the models in the repository:

1. **Part I: Backend (`backend/`)**
   - **Audio:** trained on real public data, using pretrained PANNs embeddings with linear heads and a log-mel fallback.
   - **Video and sensor:** network definitions that have no real training data yet.
   - **Ensemble:** combines the modalities with fixed weights.
2. **Part II: Root fusion engine (`fusion_engine.py`)**: 31 engineered features with a calibrated Random Forest, over 8 conditions.
3. **Part III: Native engine (`native/`)**: C11/C++17 ports of Part II and of the original 7-class backend.

Results and limitations of the trained audio models are in [backend/ml_models/weights/TRAINING_REPORT.md](backend/ml_models/weights/TRAINING_REPORT.md).

---

## Part I: Backend (`backend/`)

```
 audio_file (+ audio_type)          video_file              sensor_data
        │                                │                        │
 ┌──────┴──────────┐                     │                        │
 │ lung            │ cough               │                        │
 ▼                 ▼                     ▼                        ▼
 Lung-sound model   Cough model          Video 3D CNN             Sensor Dense NN
 (PANNs + heads)    (segment → PANNs     (no real weights:        (no real weights:
  3 classes +        → dry/wet head)      mock, skipped)           mock, skipped)
  crackle/wheeze          │
        │                 └──► findings.cough_type (not part of the diagnosis)
        ▼
 Weighted ensemble (audio 0.40 / video 0.35 / sensor 0.25 over modalities with real weights)
        ▼
 prediction, confidence, class_scores, findings
```

### Classes (`backend/config.py`)

| Index | `RESPIRATORY_CONDITIONS` (lung model, video, sensor, ensemble) |
|---|---|
| 0 | `healthy_lungs` |
| 1 | `chronic_respiratory_disease` (COPD, bronchiectasis, asthma) |
| 2 | `acute_respiratory_infection` (pneumonia, URTI, LRTI, bronchiolitis, bronchitis) |

`COUGH_CLASSES`: `cough_dry`, `cough_wet`.

### 1. Lung-sound model (default: `ml_models/pretrained_heads.py`, `PannsLungModel`)

**Feature extractor**
- **Model:** PANNs Cnn14, 16 kHz version (Kong et al. 2020; AudioSet, 527 sound classes; Zenodo `10.5281/zenodo.3987831`). Used frozen.
- **Implementation:** `ml_models/panns.py` rebuilds the network from the checkpoint's weight shapes. STFT (512-point Hann, hop 160) → the checkpoint's 64-band mel filterbank → log10. It needs no `torchlibrosa`.
- **Loading:** the checkpoint loads with PyTorch's restricted `weights_only` unpickler where available.
- **Windows:** the recording is resampled to 16 kHz and cut into 10 s windows with 50 % overlap, up to 9 at inference.
- **Per window:**
  - Pooled embedding (2048 values): mean over mel bands, then max + mean over time.
  - Frame features: one 2048-value vector per ~0.32 s.

**Heads** (logistic regressions stored as plain arrays in `weights/lung_sound_model_panns.npz`)

| Head | Input | Output |
|---|---|---|
| `crackle`, `wheeze` | max+mean of 8 consecutive frame vectors (~2.6 s), hop 4 frames | probability per segment |
| `diagnosis` | window embedding (standardised) | 3-class softmax, averaged over windows |

**Crackle/wheeze summary**
- **Statistics:** for crackles and for wheezes, the max, the mean, and the fraction of segments above 0.5.
- **Where it goes:** returned as `findings`, marked experimental.
- **Not in the diagnosis:** adding it to the diagnosis head did not improve cross-validated accuracy (`use_detector_features: false`).

**Training** (`train_pretrained_models.py`)
- **Data:**
  - **ICBHI:** 126 patients.
  - **SPRSound:** 710 children, at most 4 recordings each.
  - **KAUH:** 56 adults. Each recording comes in 3 stethoscope-filter versions.
- **Weighting:** class-balanced, with regularisation C = 0.001 chosen by patient-grouped 5-fold CV.
- **Detector:** trained on 10,907 SPRSound breathing-event annotations, with normal events subsampled. Crackle = fine/coarse crackle; wheeze = wheeze/rhonchi/stridor.
- **Evaluation:** patient-grouped CV, per-dataset breakdown, leave-one-dataset-out, and a 4-class (asthma separate) variant.

### 2. Cough model (default: `PannsCoughModel`)

1. **Load:** the first 10 s at 16 kHz.
2. **Segment** (`ml_models/cough_segmentation.py`):
   - Find bursts: 25 ms RMS envelope with hysteresis thresholds, set from the 20th-percentile noise floor and the peak.
   - Clean up: merge gaps under 0.15 s, drop bursts under 0.1 s, pad each 0.15 s.
   - Join the bursts with 0.1 s silences.
3. **Embed:** PANNs embedding of the segmented clip.
4. **Classify:** logistic regression (C = 0.001) → P(wet).
   - **Soft labels:** each clip counts as wet with weight p and dry with weight 1 − p, where p is the fraction of experts who said wet.
   - **Weighting:** classes balanced by total weight.

Segment statistics and questionnaire metadata (age, gender, respiratory condition, fever) were tested and gave no gain. The saved model has `use_segment_stats: false` and `use_metadata: false`.

### 3. Log-mel fallback models (`ml_models/linear_audio.py`, `audio_features.py`)

Used automatically when PyTorch or the PANNs weights are missing. Inference is NumPy only.

- **Input:** 22.05 kHz audio → 10 s windows → 64-band log-mel (n_fft 2048, hop 512, up to 8 kHz) → dB scaled to [0, 1] → a 64 × 431 matrix.
- **Features:** mean and standard deviation per mel band (128 values) → standardise → logistic regression (C = 0.05, class-balanced).
- **Files:** `weights/lung_sound_model.npz` (trained on ICBHI only) and `weights/cough_model.npz` (COUGHVID, hard labels).
- **Optional CNN** (`train_audio_model.py --arch cnn`, `ml_models/audio_networks.py`):
  - **Architecture:** Conv2D(24, 5×5, stride 2) → 4 × [Conv2D(32/64/96/128, 3×3) + BN(momentum 0.9) + ReLU + MaxPool + SpatialDropout] → GlobalAveragePooling → Dense(64) → softmax.
  - **Training:** SpecAugment, patient-balanced weights, label smoothing, cosine learning rate.
  - **Storage:** weights saved as `.npz` and rebuilt in code, so they load on TF 2.14+.
  - **Status:** it did not beat the linear model.

### 4. Video model (`ml_models/video_model.py`, `train_video_model.py`)

| | |
|---|---|
| Status | No real training data. Loaded without weights → mock output, skipped by the ensemble |
| Input | Up to 300 RGB frames (10 s at 30 fps), 224 × 224, scaled to [0, 1]; Farneback optical flow computed during extraction |

```
Input(T, 224, 224, 3)
  ├─ [Conv3D(32) → BN → MaxPool3D(2) → Dropout(0.25)]
  ├─ [Conv3D(64) → BN → MaxPool3D(2) → Dropout(0.25)]
  ├─ [Conv3D(128) → BN → MaxPool3D(2) → Dropout(0.25)]
  ├─ GlobalAveragePooling3D
  ├─ Dense(256) → BN → Dropout(0.5) → Dense(128) → BN → Dropout(0.5)
  └─ Dense(NUM_CLASSES = 3, softmax)
```

Public video datasets carry breathing-rate labels rather than diagnoses, so a breathing-rate estimator is the realistic next step for this modality.

### 5. Sensor model (`ml_models/sensor_model.py`, `train_sensor_model.py`)

| | |
|---|---|
| Status | No real training data. Mock output, skipped by the ensemble |
| Features (17) | per axis x, y, z: mean, std, max, min, median (15) + magnitude mean and std (2) |

```
Input(17) → Dense(128) → BN → Dropout(0.3) → Dense(64) → BN → Dropout(0.3)
          → Dense(32) → BN → Dropout(0.3) → Dense(NUM_CLASSES = 3, softmax)
```

### 6. Ensemble (`ml_models/model_manager.py`)

- **Weights:** `AUDIO_WEIGHT = 0.40`, `VIDEO_WEIGHT = 0.35`, `SENSOR_WEIGHT = 0.25`, `CONFIDENCE_THRESHOLD = 0.60`.
- **Which modalities count:** only those with **real** weights. Mock predictions are excluded and listed in `modalities_skipped`.
- **Combining:** the weights are renormalised over the modalities used.
- **Output:** `condition`, `confidence`, `scores`, `meets_threshold`, `modalities_used`, `modalities_skipped`, `mock`.
- **No trained modality:** the mock scores are averaged and returned with `mock: true`, so the API still answers.
- **Loading:** each model loads independently at startup, so one failing import (for example OpenCV) does not disable the others.

---

## Part II: Root fusion engine (`fusion_engine.py`, 8 classes)

### Classes (`conditions.py`)

| Key | Name | Severity |
|---|---|---|
| `normal` | Normal | 0 |
| `bronchitis` | Acute Bronchitis | 1 |
| `asthma` | Asthma | 2 |
| `pneumonia` | Pneumonia | 3 |
| `copd` | COPD / Emphysema | 3 |
| `pleural_effusion` | Pleural Effusion | 3 |
| `pneumothorax` | Pneumothorax | 4 |
| `pulmonary_edema` | Pulmonary Oedema | 4 |

### 31-feature vector

1. **Audio** (`audio_analyzer.py`, 13 features, 4 kHz):
   - **Energy:** `rms_energy`, `zcr`, `energy_low` (50–200 Hz), `energy_mid` (200–500 Hz), `energy_wheeze` (400–900 Hz), `energy_high` (900–2000 Hz).
   - **Spectrum:** `spectral_centroid`, `spectral_rolloff`.
   - **Dynamics:** `energy_variance`, `energy_kurtosis`, `wheeze_periodicity`, `breath_intensity`, `ie_ratio`.
2. **Touch** (`touch_analyzer.py`, 9 features):
   - **Percussion and fremitus:** `percussion_left/right`, `fremitus_left/right`.
   - **Expansion:** `expansion_left/right`, `expansion_asymmetry`.
   - **Other:** `tracheal_deviation`, `chest_rigidity`.
3. **Video** (`video_analyzer.py`, 9 features, 30 fps):
   - **Features:** `respiratory_rate`, `ie_ratio`, `regularity`, `symmetry`, `accessory_muscle`, `cyanosis`, `effort`, `amplitude`, `pattern_code`.
   - **Breathing cycles:** found with a Butterworth low-pass filter plus peak detection.

### Classifier

`StandardScaler` → `CalibratedClassifierCV(RandomForestClassifier(n_estimators=300, min_samples_split=4, class_weight="balanced"), cv=3, method="sigmoid")`, saved to `model.joblib`.

- **Training data:** 500 synthetic samples per condition from the three simulators.
- **With Kaggle ICBHI:** if the Kaggle ICBHI copy is in `data/`, real audio features are used instead.
- **Caveat:** even then, the touch and video features are still simulated from the label. Its accuracy therefore says little about real-world performance.

---

## Part III: Native engine (`native/`)

- **Root engine port:** `native/src/cpp/fusion_engine.cpp` and `random_forest.cpp` port Part II (300-tree CART forest, `model.bin`).
- **Backend port:** `neural_net.cpp` ports the **original 7-class** backend networks (`BackendAudioModel`, `BackendVideoModel`, `BackendSensorModel`) and the ensemble.
- **Not ported:** the real-data audio models of Part I. Its `/api/diagnose` still uses the 7 original classes.

See [native/README.md](native/README.md).
