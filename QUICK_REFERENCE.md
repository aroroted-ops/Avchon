# AI Medical Diagnostics System — Quick Reference

## Quick Start Commands

### 1. Frontend (Next.js 16)
```bash
pnpm install        # or: npm install
pnpm dev            # http://localhost:3000
```

### 2. Native C11/C++17 Unified Server (Zero Dependencies)
```bash
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/avchon_server --host 0.0.0.0 --port 8000
```

### 3. Deep Learning Backend (`backend/`)
```bash
cd backend
pip install -r requirements.txt
python setup_data.py
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
python verify_backend.py
python main.py      # http://localhost:8000
```

### 4. Root Python Fusion Engine (`uv` / `Makefile` / Docker)
```bash
uv sync
uv run python main.py demo          # CLI demo across 8 conditions
uv run python main.py accuracy      # Classification report
uv run uvicorn api:app --reload --port 8000

# Docker Compose (api:8000, nginx:80, prometheus:9090, grafana:3000)
docker compose up --build -d
```

---

## Supported Conditions

### `backend/` & Frontend (7 Classes)

| Condition Key | Name | Severity |
|---------------|------|----------|
| `healthy_lungs` | Healthy Lungs | Low |
| `asthma` | Asthma | Medium |
| `pneumonia` | Pneumonia | High |
| `cough_dry` | Dry Cough | Low |
| `cough_wet` | Wet Cough | Medium |
| `hantavirus` | Hantavirus | Critical |
| `bacterial_respiratory_disease` | Bacterial Infection | High |

### Root `conditions.py` & Native `avchon_cli` (8 Classes)

| Condition Key | Name | Severity (0–4) |
|---------------|------|----------------|
| `normal` | Normal | 0 (None) |
| `bronchitis` | Acute Bronchitis | 1 (Mild) |
| `asthma` | Asthma | 2 (Moderate) |
| `pneumonia` | Pneumonia | 3 (Severe) |
| `copd` | COPD / Emphysema | 3 (Severe) |
| `pleural_effusion` | Pleural Effusion | 3 (Severe) |
| `pneumothorax` | Pneumothorax | 4 (Critical) |
| `pulmonary_edema` | Pulmonary Oedema | 4 (Critical) |

---

## Key Files

### Root Python & DevOps
| File | Purpose |
|------|---------|
| `api.py` | Root FastAPI app (8-class `FusionEngine`) |
| `main.py` | Root CLI (`demo`, `accuracy`, `plot`) |
| `conditions.py` | 8-class clinical metadata database |
| `config.py` | Root Pydantic `Settings` |
| `audio_analyzer.py` | 13-feature acoustic analyzer |
| `touch_analyzer.py` | 9-feature touch/percussion analyzer |
| `video_analyzer.py` | 9-feature chest-motion analyzer |
| `fusion_engine.py` | 31-feature calibrated `RandomForestClassifier` |
| `download_dataset.py` | Kaggle ICBHI dataset downloader |
| `pyproject.toml` / `uv.lock` | Python project & lockfile |
| `Dockerfile` / `docker-compose.yml` | Container & monitoring stack |
| `Makefile` | Local, Docker, K8s, and smoke-test targets |

### `backend/` (FastAPI + TensorFlow/Keras)
| File | Purpose |
|------|---------|
| `backend/main.py` | FastAPI server entry point |
| `backend/config.py` | Audio/video/sensor & training config |
| `backend/api/routes/diagnosis.py` | Active `/api/diagnose` route |
| `backend/api/routes.py` | Multimodal & single-modality route definitions |
| `backend/ml_models/model_manager.py` | Weighted ensemble (`0.40` / `0.35` / `0.25`) |
| `backend/ml_models/audio_model.py` | Audio CNN wrapper |
| `backend/ml_models/video_model.py` | Video 3D CNN wrapper |
| `backend/ml_models/sensor_model.py` | Sensor Dense NN wrapper |
| `backend/setup_data.py` | Synthetic dataset generator |
| `backend/train_*.py` | Model training scripts |
| `backend/verify_backend.py` | Import & structure check |

### `native/` (C11 & C++17)
| File / Target | Purpose |
|---------------|---------|
| `native/CMakeLists.txt` | Build configuration (`avchon_c`, `avchon_cpp`) |
| `avchon_cli` | Root CLI (`demo`, `accuracy`, `export`) |
| `avchon_server` | Unified HTTP/1.1 server (`/diagnose*` + `/api/diagnose*`) |
| `avchon_backend_cli` | Backend ML CLI (`setup-data`, `train-sensor`, `verify`) |
| `avchon_tests` | CTest unit & integration suite |

### Frontend (Next.js 16 / React 19)
| File | Purpose |
|------|---------|
| `app/page.tsx` | Main `RespiAI` page |
| `app/api/diagnose/route.ts` | Next.js AI assessment API route |
| `components/medical/DiagnosticSystem.tsx` | Main workflow orchestrator |
| `components/medical/AudioRecorder.tsx` | Audio recording UI |
| `components/medical/VideoRecorder.tsx` | Video recording UI |
| `components/medical/SensorRecorder.tsx` | Accelerometer data UI |
| `components/medical/DiagnosisResult.tsx` | Results display |
| `hooks/useAudioRecorder.ts` | Audio recording hook |
| `hooks/useVideoRecorder.ts` | Video recording hook |
| `hooks/useSensorRecorder.ts` | Sensor recording hook |
| `lib/config.ts` | Condition metadata & API endpoints |
| `lib/api-client.ts` | Multipart API client |

---

## API Endpoints

### Multimodal Backend / Native Server (`/api/*`)
```http
GET  /health
GET  /models/status
GET  /docs                       # FastAPI Swagger UI
POST /api/diagnose               # multipart/form-data: audio_file, video_file, sensor_data
POST /api/diagnose/audio-only    # served by avchon_server (defined in backend/api/routes.py)
POST /api/diagnose/video-only    # served by avchon_server (defined in backend/api/routes.py)
POST /api/diagnose/sensor-only   # served by avchon_server (defined in backend/api/routes.py)
```

### Root Fusion API (`api.py` & `avchon_server`)
```http
GET  /health
GET  /ready
GET  /conditions
POST /diagnose                   # JSON: {"condition_hint": "pneumonia", "touch_sensor": {...}}
POST /diagnose/upload            # multipart: audio_file (required), video_file, touch_sensor_json
GET  /waveform/{condition}?duration_s=3.0
GET  /motion/{condition}
GET  /accuracy
```

---

## Key Configuration

### `backend/config.py`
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

AUDIO_WEIGHT = 0.4
VIDEO_WEIGHT = 0.35
SENSOR_WEIGHT = 0.25
CONFIDENCE_THRESHOLD = 0.6
```

### `.env.local`
```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
```

---

## Testing & Smoke Checks

```bash
# Native C/C++ tests
cd native && ctest --test-dir build --output-on-failure

# Backend imports
cd backend && python verify_backend.py

# Live API checks
curl http://localhost:8000/health
curl http://localhost:8000/models/status

# Frontend checks
pnpm lint && pnpm build
```

---

## Quick Troubleshooting

| Issue | Fix |
|-------|-----|
| TensorFlow install fails on Python 3.12+ | Use Python 3.9–3.11 for `backend/`, or run `uv sync` (`api.py`) / `native/avchon_server` |
| API connection error in frontend | Start `backend/main.py` or `avchon_server` on port `8000`; check `.env.local` |
| Port 3000 conflict with Docker Grafana | Run Next.js on `3001` (`pnpm dev -- -p 3001`) or remap Grafana port in `docker-compose.yml` |
| Mock predictions returned | Train models (`backend/train_*.py`) or pass weights via `avchon_server --weights-dir` |
| No sensor data in desktop browser | `DeviceMotionEvent` requires mobile/sensor hardware and secure context (HTTPS/`localhost`) |

---

## Documentation Files

| File | Content |
|------|---------|
| [README.md](README.md) | Repository overview |
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Detailed installation & deployment guide |
| [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) | Model architectures & feature specs |
| [FRONTEND.md](FRONTEND.md) | Frontend components, hooks & API client |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | Architecture & technology summary |
| [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md) | Feature completion checklist |
| [backend/README.md](backend/README.md) | Python/TensorFlow backend docs |
| [native/README.md](native/README.md) | C11 & C++17 native engine docs |
