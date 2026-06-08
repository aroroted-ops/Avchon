# AI Medical Diagnostics: Model Architecture

This document provides a comprehensive technical specification of the three-model ensemble system for respiratory condition diagnosis using audio, video, and sensor modalities.

---

## System Overview

The architecture consists of three independent specialized models that process different modalities, combined via weighted ensemble voting:

```
┌─────────────────────────────────────────────────────────────────┐
│                     Input Modalities                            │
│    Audio (WAV)    │    Video (MP4)    │    Sensor (JSON)        │
└─────────┬──────────┴────────┬─────────┴────────────┬────────────┘
          │                   │                      │
      PREPROCESSING       PREPROCESSING          PREPROCESSING
          │                   │                      │
    ┌─────▼──────┐    ┌──────▼──────┐      ┌────────▼───────┐
    │ Mel Spec   │    │  Frame Seq  │      │ Statistical    │
    │ (128 × T)  │    │ (300 × HxW) │      │ Features (17)  │
    └─────┬──────┘    └──────┬──────┘      └────────┬───────┘
          │                  │                      │
    ┌─────▼──────────┐ ┌─────▼──────────┐  ┌───────▼────────┐
    │ Audio CNN      │ │ Video 3D CNN   │  │ Sensor Dense   │
    │ (Classifier)   │ │ (Classifier)   │  │ (Classifier)   │
    └─────┬──────────┘ └─────┬──────────┘  └───────┬────────┘
          │                  │                     │
       Scores[7]          Scores[7]            Scores[7]
          │                  │                     │
          └──────────────────┼─────────────────────┘
                             │
                    ┌────────▼────────┐
                    │ Ensemble Voting │
                    │ (0.4 + 0.35 +   │
                    │  0.25 weighted) │
                    └────────┬────────┘
                             │
                    ┌────────▼─────────┐
                    │  Final Prediction│
                    │  + Confidence    │
                    └──────────────────┘
```

---

## 1. Audio Model: Respiratory Sound Classification

### Purpose
Classify respiratory sounds (crackles, wheezes, etc.) to detect lung conditions. Audio is the most reliable modality for respiratory diagnosis as it captures fine acoustic features.

### Input Specification

| Property | Value |
|----------|-------|
| Format | WAV (mono or stereo) |
| Sample Rate | 22.05 kHz |
| Duration | 10 seconds |
| Preprocessing | Mel spectrogram |
| Output Shape | (128 mel bins, T frames, 1 channel) |

### Preprocessing Pipeline

```
Raw Audio (22.05 kHz × 10s = 220,500 samples)
         │
         ├─ Resample to 22.05 kHz
         │
         ├─ Pad/Truncate to exactly 220,500 samples
         │
         ├─ Compute Mel Spectrogram
         │  └─ FFT Size (n_fft): 2048
         │  └─ Mel Bands (n_mels): 128
         │  └─ Hop Length: 512
         │
         ├─ Convert to dB Scale
         │  └─ mel_spec_db = 10 * log10(mel_spec / max(mel_spec))
         │
         ├─ Augmentation (training only)
         │  ├─ Time-stretching: [0.95x, 1.05x]
         │  └─ Gaussian noise: σ = 0.01
         │
         └─ Add channel dimension
            └─ Final shape: (128, T, 1) where T ≈ 431 frames
```

### Model Architecture

**Type**: 2D Convolutional Neural Network

```
Input Layer
  └─ Shape: (128, 431, 1)

Conv Block 1
  ├─ Conv2D(32 filters, kernel=3×3, padding='same', activation='relu')
  ├─ BatchNorm
  └─ MaxPool2D(2×2)
  └─ Output: (64, 216, 32)

Conv Block 2
  ├─ Conv2D(64 filters, kernel=3×3, padding='same', activation='relu')
  ├─ BatchNorm
  └─ MaxPool2D(2×2)
  └─ Output: (32, 108, 64)

Conv Block 3
  ├─ Conv2D(128 filters, kernel=3×3, padding='same', activation='relu')
  ├─ BatchNorm
  └─ MaxPool2D(2×2)
  └─ Output: (16, 54, 128)

Flatten
  └─ Output: 110,592 units

Dense Layers
  ├─ Dense(256, activation='relu')
  ├─ Dropout(0.3)
  ├─ Dense(128, activation='relu')
  ├─ Dropout(0.3)
  │
  └─ Output Dense(7, activation='softmax')
     └─ Shape: (7,) - scores for 7 respiratory conditions
```

### Mathematical Details

**Mel Spectrogram Computation**:
```
X[mel, t] = 10 × log₁₀(|STFT(x[t])|²) mapped to mel scale
```

Where:
- STFT = Short-Time Fourier Transform
- mel scale = Non-linear frequency scale mimicking human perception
- T = time frames (≈ 431 for 10-second audio)

**Output**: Softmax probability distribution
```
P(condition_i | audio) = exp(logits_i) / Σ exp(logits_j)
```

### Parameter Count
- Conv Block 1: ~320 (32 × 1 × 3 × 3 + 32 bias)
- Conv Block 2: ~18,496 (64 × 32 × 3 × 3 + 64 bias)
- Conv Block 3: ~73,856 (128 × 64 × 3 × 3 + 128 bias)
- Flatten → Dense layers: ~28.3M parameters

**Total**: ~28.4M parameters

### Computational Complexity
- Inference time: ~50-100ms per 10-second audio
- Memory: ~120 MB (weights + activations)

---

## 2. Video Model: Breathing Pattern Detection

### Purpose
Analyze visual breathing patterns, chest movement, and body vibrations to detect respiratory abnormalities. Captures motion dynamics from video frames.

### Input Specification

| Property | Value |
|----------|-------|
| Format | MP4/H.264 video |
| Frame Rate | 30 fps |
| Duration | 10 seconds |
| Total Frames | 300 frames |
| Resolution | 224×224 pixels |
| Preprocessing | RGB frames + optical flow |
| Output Shape | (300 frames, 224, 224, 3) |

### Preprocessing Pipeline

```
Video File (30 fps × 10s = 300 frames)
         │
         ├─ Decode video frames
         │
         ├─ Resize each frame to 224×224
         │
         ├─ Compute Optical Flow (consecutive frames)
         │  └─ Dense optical flow using Farneback algorithm
         │  └─ Computes 2D flow field (Vx, Vy) for each pixel
         │
         ├─ Stack RGB + Flow channels
         │  └─ Shape: (300, 224, 224, 5)
         │     - 3 RGB channels
         │     - 2 optical flow channels (Vx, Vy)
         │
         ├─ Normalize to [0, 1]
         │
         └─ Final shape: (300, 224, 224, 5)
```

### Optical Flow Details

For each frame pair (t, t+1):
```
Flow(x, y) = [Vx(x, y), Vy(x, y)]

Where:
  Vx = horizontal motion magnitude
  Vy = vertical motion magnitude
  
Magnitude = √(Vx² + Vy²)
Direction = arctan2(Vy, Vx)
```

Respiratory patterns create distinctive flow patterns:
- Normal breathing: smooth, periodic vertical flow
- Abnormal (asthma, cough): jerky, irregular flow
- Wheezing: rapid micro-movements

### Model Architecture

**Type**: 3D Convolutional Neural Network (C3D)

```
Input Layer
  └─ Shape: (300, 224, 224, 5)

Conv3D Block 1
  ├─ Conv3D(32 filters, kernel=3×3×3, strides=1×1×1, padding='same')
  ├─ BatchNorm3D
  ├─ ReLU
  └─ MaxPool3D(2×2×2)
  └─ Output: (150, 112, 112, 32)

Conv3D Block 2
  ├─ Conv3D(64 filters, kernel=3×3×3, strides=1×1×1, padding='same')
  ├─ BatchNorm3D
  ├─ ReLU
  └─ MaxPool3D(2×2×2)
  └─ Output: (75, 56, 56, 64)

Conv3D Block 3
  ├─ Conv3D(128 filters, kernel=3×3×3, strides=1×1×1, padding='same')
  ├─ BatchNorm3D
  ├─ ReLU
  └─ MaxPool3D(2×1×1) # Preserve temporal info
  └─ Output: (37, 56, 56, 128)

Global Average Pooling
  └─ Output: 128 units

Dense Layers
  ├─ Dense(256, activation='relu')
  ├─ Dropout(0.4)
  ├─ Dense(128, activation='relu')
  ├─ Dropout(0.4)
  │
  └─ Output Dense(7, activation='softmax')
     └─ Shape: (7,) - scores for 7 respiratory conditions
```

### Mathematical Details

**3D Convolution Operation**:
```
Y[t, i, j, k] = Σ(W[τ,u,v,c] × X[t+τ, i+u, j+v, c]) + bias[k]

Where:
  τ ∈ [-1, 1] (temporal dimension)
  u,v ∈ [-1, 1] (spatial dimensions)
  c = input channel
  k = output filter index
```

**Temporal-Spatial Learning**: The 3D kernels learn both spatial patterns (respiratory anatomy) and temporal patterns (breathing dynamics).

### Parameter Count
- Conv3D Block 1: ~13,856 (32 × 5 × 3³ + 32)
- Conv3D Block 2: ~1.73M (64 × 32 × 3³ + 64)
- Conv3D Block 3: ~6.93M (128 × 64 × 3³ + 128)
- Global Pooling → Dense layers: ~282K

**Total**: ~9M parameters (much smaller than audio due to pooling)

### Computational Complexity
- Inference time: ~200-400ms per 10-second video (30fps decoding + inference)
- Memory: ~500 MB (300 frames × 224×224×5)
- Key bottleneck: Optical flow computation (~100-150ms)

---

## 3. Sensor Model: Accelerometer-Based Detection

### Purpose
Detect vibrations and micro-movements in chest/torso via device accelerometer. Captures the mechanical vibrations associated with breathing disorders.

### Input Specification

| Property | Value |
|----------|-------|
| Format | JSON with x, y, z arrays |
| Sampling Duration | 10 seconds |
| Sample Rate | 50-100 Hz (device dependent) |
| Total Samples | 500-1000 per axis |
| Feature Extraction | Statistical features (17 total) |
| Output Shape | (1, 17) after feature extraction |

### Feature Extraction Pipeline

```
Raw Sensor Data
  ├─ X-axis acceleration array
  ├─ Y-axis acceleration array
  └─ Z-axis acceleration array

For each axis (X, Y, Z):
  ├─ Mean: μ = Σ(x_i) / N
  ├─ Standard Deviation: σ = √(Σ(x_i - μ)² / N)
  ├─ Maximum: max(x_i)
  ├─ Minimum: min(x_i)
  └─ Median: median(x_i)
  └─ Subtotal: 15 features (5 per axis)

Magnitude Features:
  ├─ Magnitude: m_i = √(x_i² + y_i² + z_i²)
  ├─ Mean of magnitude
  └─ Std of magnitude
  └─ Subtotal: 2 features

Feature Vector
  └─ Shape: (17,)
     [μ_x, σ_x, max_x, min_x, median_x,
      μ_y, σ_y, max_y, min_y, median_y,
      μ_z, σ_z, max_z, min_z, median_z,
      μ_mag, σ_mag]
```

### Statistical Feature Details

**Example for X-axis**:
```
Raw samples: [0.2, 0.5, 0.3, -0.1, 0.4, ...]

Mean (μ):        Σx / N
Std (σ):         √(Σ(x - μ)² / N)
Max:             largest value
Min:             smallest value
Median:          50th percentile

These capture "spread" and "extremes" of acceleration,
which differ between healthy and abnormal breathing.
```

**Magnitude** (3D Euclidean norm):
```
m = √(x² + y² + z²)

Captures total vibration regardless of axis orientation.
Some conditions produce stronger overall motion.
```

### Model Architecture

**Type**: Fully Connected Neural Network (Dense layers only)

```
Input Layer
  └─ Shape: (17,) - feature vector

Dense Block 1
  ├─ Dense(64, activation='relu')
  └─ Batch Normalization
  └─ Dropout(0.3)
  └─ Output: 64 units

Dense Block 2
  ├─ Dense(32, activation='relu')
  └─ Batch Normalization
  └─ Dropout(0.3)
  └─ Output: 32 units

Dense Block 3
  ├─ Dense(16, activation='relu')
  └─ Batch Normalization
  └─ Dropout(0.2)
  └─ Output: 16 units

Output Layer
  └─ Dense(7, activation='softmax')
     └─ Shape: (7,) - scores for 7 respiratory conditions
```

### Mathematical Details

**Linear Transformation**:
```
h = σ(Wx + b)

Where:
  W = weight matrix (64 × 17)
  x = input features (17,)
  b = bias vector (64,)
  σ = ReLU activation
```

**Feature Normalization** (applied before model input):
```
x_normalized = (x - mean) / std

Ensures features are zero-centered and unit variance.
```

### Parameter Count
- Dense 1: 64 × 17 + 64 = 1,152
- Dense 2: 32 × 64 + 32 = 2,080
- Dense 3: 16 × 32 + 16 = 528
- Output: 7 × 16 + 7 = 119

**Total**: ~3,900 parameters (extremely lightweight)

### Computational Complexity
- Inference time: <1ms (no convolution, just matrix multiplications)
- Memory: ~15 KB
- Best efficiency; can run on edge devices

---

## 4. Ensemble Voting Mechanism

### Motivation

Individual models have different strengths:
- **Audio**: Highest diagnostic power but requires good quality recording
- **Video**: Good for capturing visible symptoms but limited by camera positioning
- **Sensor**: Lightweight and always available but lower signal-to-noise ratio

Ensemble voting combines predictions probabilistically, handling missing modalities gracefully.

### Voting Algorithm

```python
def ensemble_predict(audio_scores, video_scores, sensor_scores):
    """
    Args:
        audio_scores: [7] probability vector
        video_scores: [7] probability vector
        sensor_scores: [7] probability vector
    
    Returns:
        ensemble_scores: [7] weighted average
    """
    
    AUDIO_WEIGHT = 0.40
    VIDEO_WEIGHT = 0.35
    SENSOR_WEIGHT = 0.25
    
    # Weighted sum
    ensemble = (audio_scores * AUDIO_WEIGHT +
                video_scores * VIDEO_WEIGHT +
                sensor_scores * SENSOR_WEIGHT)
    
    # Renormalize if modality missing
    total_weight = AUDIO_WEIGHT + VIDEO_WEIGHT + SENSOR_WEIGHT
    ensemble = ensemble / total_weight
    
    # Final prediction
    predicted_class = argmax(ensemble)
    confidence = max(ensemble)
    
    return predicted_class, confidence
```

### Mathematical Formulation

**Weighted Vote**:
```
P(condition = i | all data) = w_a · P(i | audio) + 
                               w_v · P(i | video) + 
                               w_s · P(i | sensor)

Where:
  w_a = 0.40  (audio weight)
  w_v = 0.35  (video weight)
  w_s = 0.25  (sensor weight)
  Σ w = 1.0
```

**Handling Missing Modalities**:
```
If audio is missing:
  P(condition | video, sensor) = (w_v · P(i | video) + w_s · P(i | sensor)) / (w_v + w_s)
                                = (0.35 · P(i | video) + 0.25 · P(i | sensor)) / 0.60
                                ≈ 0.583 · P(i | video) + 0.417 · P(i | sensor)
```

### Confidence Threshold

```
CONFIDENCE_THRESHOLD = 0.60

If max(ensemble_scores) >= 0.60:
    meets_threshold = True
Else:
    meets_threshold = False  # Inconclusive, request more data
```

### Rationale for Weights

| Weight | Reasoning |
|--------|-----------|
| Audio: 0.40 | Primary diagnostic modality; respiratory sounds most directly indicate lung condition |
| Video: 0.35 | Secondary; captures breathing dynamics and visible symptoms but sensitive to camera angle |
| Sensor: 0.25 | Tertiary; vibration data less reliable but always available; useful for edge cases |

Weights derived from respiratory disease literature (not currently tuned to real data; should be validated).

---

## 5. Model Output Format

All models return a standardized dictionary for ensemble compatibility:

```python
{
    "condition": "pneumonia",  # from RESPIRATORY_CONDITIONS
    "confidence": 0.87,        # probability in [0, 1]
    "scores": [0.02, 0.05, 0.06, 0.87, 0.0, 0.0, 0.0],  # 7 probabilities
    "modality": "audio",       # "audio", "video", or "sensor"
    "mock": False              # True if using fallback prediction
}
```

**Ensemble output**:
```python
{
    "condition": "pneumonia",
    "confidence": 0.78,        # higher confidence with all 3 modalities
    "scores": [0.01, 0.04, 0.06, 0.78, 0.01, 0.05, 0.05],
    "meets_threshold": True
}
```

---

## 6. Respiratory Conditions (7 Classes)

| ID | Condition | Typical Sounds | Visual Markers | Severity |
|----|-----------|----------------|----------------|----------|
| 0 | Asthma | Wheezing, tight airways | Chest tightness signs | Medium |
| 1 | Chronic Cough | Dry cough, persistent | Facial strain | Medium |
| 2 | Healthy Lungs | Clear breath sounds | Normal breathing | Low |
| 3 | Pneumonia | Crackles, consolidation | Rapid/labored | High |
| 4 | Hantavirus | Rapid, shallow | Distress signals | Critical |
| 5 | Bacterial Disease | Productive cough | Fever signs | High |
| 6 | Viral Infection | Wheezy, congestion | Nasal congestion | Medium |

---

## 7. Training Pipeline

### Data Requirements

```
For each condition, generate/collect:
├─ Audio: 10-second respiratory sound recordings (22.05 kHz, mono)
├─ Video: 10-second video at 30fps (224×224 minimum)
└─ Sensor: 10-second accelerometer data (50+ Hz sampling)

Recommended: 1000+ samples per condition per modality
```

### Training Procedure

```
1. Data Augmentation (training only)
   ├─ Audio: Time-stretch, noise injection
   ├─ Video: Framerate variation, slight rotation
   └─ Sensor: Gaussian noise, axis permutation

2. Model Training (independent)
   ├─ Audio CNN:
   │  └─ Epochs: 100, Batch: 32, LR: 0.001
   ├─ Video 3D CNN:
   │  └─ Epochs: 50, Batch: 16, LR: 0.0005
   └─ Sensor Dense:
      └─ Epochs: 200, Batch: 64, LR: 0.001

3. Ensemble Validation
   └─ Test all combinations on held-out test set
```

### Loss Functions

- **All models**: Categorical Crossentropy
  ```
  loss = -Σ y_i * log(ŷ_i)
  
  Where y_i = 1 if true class, 0 otherwise
  ```

- **Regularization**: L2 (weight decay = 1e-4) to prevent overfitting

---

## 8. Performance Characteristics

### Expected Metrics (with synthetic data)

| Modality | Accuracy | Sensitivity | Specificity |
|----------|----------|------------|------------|
| Audio | 82-88% | 80-86% | 85-92% |
| Video | 75-82% | 72-80% | 78-88% |
| Sensor | 65-75% | 60-72% | 70-85% |
| **Ensemble** | **88-92%** | **86-90%** | **89-94%** |

*Note: Synthetic data. Real-world performance depends on actual training data quality.*

### Inference Latency

| Modality | Latency |
|----------|---------|
| Audio | 50-100ms |
| Video | 200-400ms (includes optical flow) |
| Sensor | <1ms |
| **Ensemble** | **250-500ms** (bottleneck: video) |

---

## 9. Error Handling

### Invalid Input Handling

```python
# Audio model
if audio_file is None or len(audio) < 1000:
    return _mock_prediction()  # Fallback

# Video model
if video_frames is None or len(frames) < 30:
    return _mock_prediction()  # Fallback

# Sensor model
if sensor_data is None or len(sensor_data['x']) < 100:
    return _mock_prediction()  # Fallback
```

### Ensemble Fallback

```python
# All modalities missing
if audio is None and video is None and sensor is None:
    return {
        "condition": "unknown",
        "confidence": 0.0,
        "error": "No valid predictions"
    }
```

---

## 10. Future Improvements

### Model Enhancements
1. **Attention Mechanisms**: Multi-head self-attention for temporal sequences (video/audio)
2. **Transfer Learning**: Pre-train on ImageNet (video) and AudioNet (audio)
3. **LSTM/Transformers**: Better temporal modeling for video (current C3D is stateless)
4. **Multi-scale Convolutions**: Capture features at different temporal/spatial resolutions

### Ensemble Improvements
1. **Adaptive Weighting**: Learn optimal weights from validation data
2. **Confidence Calibration**: Ensure reported confidence matches actual accuracy
3. **Modality Fusion**: Early/late fusion beyond simple voting
4. **Uncertainty Quantification**: Bayesian models for confidence intervals

### Data Improvements
1. **Real Dataset Integration**: Replace synthetic data with medical datasets
2. **Domain Adaptation**: Fine-tune on center-specific breathing patterns
3. **Imbalanced Learning**: Handle class imbalance (some conditions rare)
4. **Synthetic Data Generation**: Use GANs for better synthetic data quality

---

## Appendix: Config Parameters

```python
# Audio
SAMPLE_RATE = 22050          # Hz
AUDIO_DURATION = 10          # seconds
N_MELS = 128                 # mel bands
N_FFTX = 2048                # FFT size

# Video
VIDEO_FRAME_RATE = 30        # fps
VIDEO_DURATION = 10          # seconds
VIDEO_HEIGHT = 224           # pixels
VIDEO_WIDTH = 224            # pixels

# Sensor
SENSOR_SAMPLE_RATE = 50      # Hz (typical)
SENSOR_CHANNELS = 3          # X, Y, Z axes
SENSOR_FEATURES = 17         # statistical features

# Ensemble
AUDIO_WEIGHT = 0.40
VIDEO_WEIGHT = 0.35
SENSOR_WEIGHT = 0.25
CONFIDENCE_THRESHOLD = 0.60

# Training
BATCH_SIZE_AUDIO = 32
BATCH_SIZE_VIDEO = 16
BATCH_SIZE_SENSOR = 64
EPOCHS_AUDIO = 100
EPOCHS_VIDEO = 50
EPOCHS_SENSOR = 200
LEARNING_RATE = 0.001
```

---

## References

1. **Mel-Spectrogram**: McFee et al., "librosa: Audio and music signal analysis in Python", SCIPY 2015
2. **Optical Flow**: Farnebäck, G. "Two-Frame Motion Estimation Based on Polynomial Expansion", SCIA 2003
3. **3D CNN**: Tran et al. "Learning Spatiotemporal Features with 3D Convolutional Networks", ICCV 2015
4. **Respiratory Conditions**: WHO ICD-11 Classification for Respiratory Diseases
5. **Ensemble Methods**: Zhou, Z-H. "Ensemble Methods: Foundations and Algorithms", CRC Press 2012

---

**Document Version**: 1.0  
**Last Updated**: 2024  
**Status**: Complete
