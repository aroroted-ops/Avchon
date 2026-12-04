# AI Medical Diagnostics System — Project Summary

## Overview

Avchon is a full-stack multimodal respiratory diagnostics repository built for educational and research exploration. It combines a modern Next.js frontend with both Python and zero-dependency C11/C++17 diagnostic backends.

---

## System Components

### 1. Frontend (`app/`, `components/`, `hooks/`, `lib/`)
- **Framework**: Next.js `16.2.6`, React `19`, TypeScript `5.7.3`, Tailwind CSS v4
- **Primary Diagnostic UI (`RespiAI`)**:
  - `components/medical/AudioRecorder.tsx` + `hooks/useAudioRecorder.ts`
  - `components/medical/VideoRecorder.tsx` + `hooks/useVideoRecorder.ts`
  - `components/medical/SensorRecorder.tsx` + `hooks/useSensorRecorder.ts`
  - `components/medical/DiagnosticSystem.tsx` & `DiagnosisResult.tsx`
  - `lib/config.ts` & `lib/api-client.ts` (multipart submission to `NEXT_PUBLIC_API_BASE_URL`)
- **Supporting Clinical Intake & AI Route**:
  - `app/api/diagnose/route.ts` (Next.js App Router endpoint using Vercel AI SDK `generateText` + Zod schema)
  - `lib/diagnostic-context.tsx`, `lib/types.ts`, and supporting components (`audio-analyzer.tsx`, `video-analyzer.tsx`, `sensor-input.tsx`, `patient-questionnaire.tsx`, `results-dashboard.tsx`)

### 2. Deep Learning Backend (`backend/`)
- **Framework**: FastAPI + Uvicorn + TensorFlow/Keras + Librosa + OpenCV
- **7 Target Classes** (`backend/config.py`): `healthy_lungs`, `asthma`, `pneumonia`, `cough_dry`, `cough_wet`, `hantavirus`, `bacterial_respiratory_disease`
- **Models & Ensemble**:
  - `AudioModel`: Mel-spectrogram 2D CNN with `GlobalAveragePooling2D` (`train_audio_model.py`)
  - `VideoModel`: RGB 3D CNN with `GlobalAveragePooling3D` (`train_video_model.py`) + Farneback optical flow extraction
  - `SensorModel`: 17-feature Dense NN (`128 → 64 → 32 → 7`, `train_sensor_model.py`)
  - `ModelManager`: Weighted ensemble (`0.40` audio, `0.35` video, `0.25` sensor; `CONFIDENCE_THRESHOLD = 0.60`)
- **Tooling**: `setup_data.py` (synthetic generator), `verify_backend.py` (module check), `data_pipeline/*`

### 3. Root Python Fusion Engine & DevOps Stack
- **Files**: `main.py`, `api.py`, `conditions.py`, `config.py`, `audio_analyzer.py`, `touch_analyzer.py`, `video_analyzer.py`, `fusion_engine.py`, `download_dataset.py`
- **8 Target Classes** (`conditions.py`): `normal`, `pneumonia`, `asthma`, `copd`, `pleural_effusion`, `pneumothorax`, `bronchitis`, `pulmonary_edema`
- **Model**: 31 engineered features (`13` audio + `9` touch + `9` video) fed into `StandardScaler` + `CalibratedClassifierCV(RandomForestClassifier(n_estimators=300))`, persisted as `model.joblib`. Supports Kaggle ICBHI data (`download_dataset.py`) or internal synthesis (`500` samples/class).
- **Containerization & Observability**: `pyproject.toml` + `uv.lock`, `Makefile`, `Dockerfile` (`python:3.12-slim`), `docker-compose.yml` (`api`, `nginx`, `prometheus`, `grafana`), `nginx.conf`, `prometheus.yml`

### 4. Native C11 & C++17 Engine (`native/`)
- **Build System**: CMake 3.16+ (`avchon_c` C11 static library, `avchon_cpp` C++17 static library)
- **DSP & Analyzers (C11)**: Radix-2 & Bluestein FFT, 128-band Mel spectrogram, 3rd-order Butterworth `filtfilt`, peak detection, WAV I/O, and audio/touch/video feature extractors
- **ML & Server (C++17)**: Self-contained JSON parser/serializer, 300-tree CART Random Forest (`model.bin`), `FusionEngine`, `Conv2D`/`Conv3D`/`Dense` neural networks with Adam training, `ModelManager`, and portable WinSock2/POSIX `AvchonHttpServer`
- **Executables**: `avchon_cli`, `avchon_server`, `avchon_backend_cli`, and `avchon_tests` (`ctest`)

---

## Documentation Map

| File | Purpose |
|------|---------|
| [README.md](README.md) | High-level overview and quick start |
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Installation, training, Docker, and CMake instructions |
| [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) | Deep learning & 31-feature fusion specifications |
| [FRONTEND.md](FRONTEND.md) | Next.js components, hooks, and API integration |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | Command and endpoint cheat sheet |
| [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md) | Component & feature checklist |
| [backend/README.md](backend/README.md) | Deep learning backend details |
| [native/README.md](native/README.md) | Native C11 & C++17 stack details |

---

## Important Disclaimer

All diagnostic models, synthetic generators, and clinical summaries in this repository are **for educational and research purposes only**. They are not clinically validated and must not be used for medical diagnosis or patient treatment.
