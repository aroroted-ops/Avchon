# Avchon — AI Respiratory Diagnostics System

![Status](https://img.shields.io/badge/status-active-brightgreen) ![License](https://img.shields.io/badge/license-MIT-blue)

A full-stack, multi-engine AI system for respiratory condition analysis using **audio** (respiratory sounds), **video** (chest-wall breathing motion), and **touch / accelerometer sensor** data.

The repository includes a **Next.js 16 frontend** (`RespiAI`), a **Python/TensorFlow deep learning backend** (`backend/`), a **root Python Random Forest fusion engine + Docker monitoring stack** (`api.py`, `main.py`, `docker-compose.yml`), and a **zero-dependency C11 & C++17 native implementation** (`native/`).

> **Medical Disclaimer:** This software is strictly for **educational and research purposes only**. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

---

## Architecture Overview

```
┌────────────────────────────────────────────────────────────────────┐
│                   Next.js 16 Frontend (Port 3000)                  │
│  AudioRecorder • VideoRecorder • SensorRecorder • DiagnosisResult  │
│  Optional AI Assessment Route: POST /api/diagnose (app/api/...)    │
└─────────────────────────────────┬──────────────────────────────────┘
                                  │ HTTP / multipart/form-data
          ┌───────────────────────┴───────────────────────┐
          ▼                                               ▼
┌──────────────────────────────────┐   ┌─────────────────────────────┐
│   backend/ (FastAPI + Keras)     │   │ native/ (C11 & C++17)       │
│   7 Respiratory Conditions       │   │ avchon_server (Unified API) │
│   • Audio 2D CNN                 │   │ • Serves /api/diagnose*     │
│   • Video 3D CNN                 │   │ • Serves root 8-class API   │
│   • Sensor Dense NN              │   │ • Zero external deps        │
│   • Weighted Ensemble (40/35/25) │   └─────────────────────────────┘
└──────────────────────────────────┘
          ▲
          │ Alternative 8-class engine
┌────────────────────────────────────────────────────────────────────┐
│        Root Python Engine (api.py / main.py / fusion_engine.py)    │
│  31 Engineered Features (13 Audio + 9 Touch + 9 Video)             │
│  StandardScaler + Calibrated 300-Tree RandomForestClassifier       │
│  Docker Compose / Kubernetes: frontend + backend + monitoring      │
└────────────────────────────────────────────────────────────────────┘
```

---

## Detectable Conditions

Because the repository contains both the **7-class deep learning backend** and the **8-class clinical fusion engine**, each engine classifies its respective condition set:

### 1. `backend/` & Frontend (`7` Classes)
1. **Healthy Lungs** (`healthy_lungs`) — Normal respiratory function
2. **Asthma** (`asthma`) — Chronic inflammatory airway disease
3. **Pneumonia** (`pneumonia`) — Lung infection with inflammation
4. **Dry Cough** (`cough_dry`) — Persistent cough without mucus
5. **Wet Cough** (`cough_wet`) — Cough with mucus/phlegm
6. **Hantavirus** (`hantavirus`) — Severe viral respiratory disease
7. **Bacterial Infection** (`bacterial_respiratory_disease`) — Bacterial respiratory disease

### 2. Root Python Engine (`conditions.py`) & Native `avchon_cli` / `avchon_server` (`8` Classes)
1. **Normal** (`normal`) — Severity 0
2. **Pneumonia** (`pneumonia`) — Severity 3
3. **Asthma** (`asthma`) — Severity 2
4. **COPD / Emphysema** (`copd`) — Severity 3
5. **Pleural Effusion** (`pleural_effusion`) — Severity 3
6. **Pneumothorax** (`pneumothorax`) — Severity 4
7. **Acute Bronchitis** (`bronchitis`) — Severity 1
8. **Pulmonary Oedema** (`pulmonary_edema`) — Severity 4

---

## Quick Start

### 1. Run the Frontend (Next.js 16)

```bash
pnpm install        # or: npm install
pnpm dev            # or: npm run dev
```

Frontend runs at `http://localhost:3000` and reads `NEXT_PUBLIC_API_BASE_URL` from `.env.local` (default: `http://localhost:8000/api`).

### 2. Choose & Start a Backend on Port 8000

#### Option A — Native C11/C++17 Unified Server (Zero Dependencies, Fastest)

```bash
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/avchon_server --host 0.0.0.0 --port 8000
```

#### Option B — Python Deep Learning Backend (`backend/`)

```bash
cd backend
pip install -r requirements.txt
python setup_data.py
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
python main.py
```

#### Option C — Root Python Fusion Engine (`api.py` / `main.py`)

```bash
uv sync
uv run uvicorn api:app --reload --port 8000
# Or CLI demo / evaluation:
uv run python main.py demo
uv run python main.py accuracy
```

#### Option D — Docker Compose (Frontend + Backend + Nginx + Prometheus + Grafana)

```bash
docker compose up --build -d
# or: make compose-up
```

> Open http://localhost (nginx). Grafana is on port `3001`, the backend API on `8000`. Copy `.env.example` to `.env` first. Kubernetes: `make k8s-deploy` with the manifests in `k8s/`; see [DEPLOYMENT.md](DEPLOYMENT.md).

---

## Repository Structure

```
Avchon/
├── README.md                     # Project overview (this file)
├── SETUP_GUIDE.md                # Full setup, training, Docker, and CMake guide
├── MODEL_ARCHITECTURE.md         # Specs for backend CNN/Dense models & 31-feature FusionEngine
├── FRONTEND.md                   # Next.js components, hooks, and API integration
├── QUICK_REFERENCE.md            # Cheat sheet of commands, endpoints, and configs
├── PROJECT_SUMMARY.md            # High-level technical summary
├── PROJECT_COMPLETION.md         # Implementation checklist
│
├── app/                          # Next.js App Router (page.tsx, api/diagnose/route.ts)
├── components/                   # UI primitives, medical/ recorders, diagnostic views
├── hooks/                        # useAudioRecorder, useVideoRecorder, useSensorRecorder
├── lib/                          # config.ts, api-client.ts, diagnostic-context.tsx, types.ts
│
├── backend/                      # FastAPI + TensorFlow/Keras 7-class service
│   ├── main.py                   # Server entry point
│   ├── config.py                 # Parameters & ensemble weights (0.40 / 0.35 / 0.25)
│   ├── api/                      # routes/diagnosis.py & routes.py
│   ├── ml_models/                # model_manager.py, audio_model.py, video_model.py, sensor_model.py
│   ├── data_pipeline/            # data_loader.py, preprocessor.py, dataset_generator.py
│   ├── train_*.py                # Training scripts
│   ├── setup_data.py             # Synthetic data generator
│   ├── verify_backend.py         # Module verification script
│   └── README.md                 # Backend documentation
│
├── native/                       # C11 & C++17 native engine
│   ├── CMakeLists.txt            # Builds avchon_cli, avchon_server, avchon_backend_cli, avchon_tests
│   ├── include/avchon/           # Public C11 & C++17 headers
│   ├── src/c/                    # DSP (FFT, Mel, Butterworth), audio/touch/video analyzers
│   ├── src/cpp/                  # RandomForest, FusionEngine, NeuralNet, JSON, HTTP server
│   ├── tests/test_native.cpp     # Unit & integration tests
│   └── README.md                 # Native engine documentation
│
├── api.py                        # Root FastAPI app (8-class FusionEngine)
├── main.py                       # Root CLI (demo, accuracy, plot)
├── conditions.py                 # 8-class clinical database
├── config.py                     # Root Pydantic settings
├── audio_analyzer.py             # 13-feature acoustic extractor & simulator
├── touch_analyzer.py             # 9-feature percussion/fremitus/expansion analyzer
├── video_analyzer.py             # 9-feature chest-motion analyzer
├── fusion_engine.py              # 31-feature calibrated RandomForest pipeline
├── download_dataset.py           # Kaggle Respiratory Sound Database downloader
├── pyproject.toml & uv.lock      # Python dependency specification
├── Makefile                      # Local, Docker, Kubernetes, and smoke-test targets
├── Dockerfile                    # Root fusion-engine API image
├── Dockerfile.frontend           # Next.js frontend image (standalone)
├── backend/Dockerfile            # Backend API image (trained audio models)
├── docker-compose.yml            # frontend + backend + nginx + prometheus + grafana (+ fusion profile)
├── k8s/                          # Kubernetes manifests (kustomize)
├── DEPLOYMENT.md                 # Docker & Kubernetes guide
├── nginx.conf                    # Reverse proxy configuration
└── prometheus.yml                # Metrics scrape configuration
```

---

## Key API Endpoints

### Multimodal Backend / Native Server (`/api/*`)

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/models/status` | Model load/readiness status |
| `POST` | `/api/diagnose` | Multimodal diagnosis (`audio_file`, `video_file`, `sensor_data`) |
| `POST` | `/api/diagnose/audio-only` | Audio-only diagnosis (served by `avchon_server`; defined in `backend/api/routes.py`) |
| `POST` | `/api/diagnose/video-only` | Video-only diagnosis (served by `avchon_server`; defined in `backend/api/routes.py`) |
| `POST` | `/api/diagnose/sensor-only` | Sensor-only diagnosis (served by `avchon_server`; defined in `backend/api/routes.py`) |

### Root Fusion API (`api.py` & `avchon_server`)

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness probe |
| `GET` | `/ready` | Readiness probe (`503` until trained/loaded) |
| `GET` | `/conditions` | List all 8 conditions and severity metadata |
| `POST` | `/diagnose` | JSON diagnosis (`condition_hint` + optional `touch_sensor` overrides) |
| `POST` | `/diagnose/upload` | Multipart WAV/MP4/touch sensor upload diagnosis |
| `GET` | `/waveform/{condition}` | Simulated audio waveform (`duration_s` query param) |
| `GET` | `/motion/{condition}` | Simulated 30 fps chest-motion signal |
| `GET` | `/accuracy` | Synthetic held-out classification report |

---

## Testing & Verification

```bash
# Native C11/C++17 unit and integration tests
cd native && cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure

# Backend structure check
cd backend && python verify_backend.py

# Root engine CLI evaluation
python main.py accuracy

# Frontend lint & build
pnpm lint && pnpm build
```

---

## Documentation Index

| Document | Focus |
|----------|-------|
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Step-by-step setup across Python, Next.js, Docker, and CMake |
| [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) | Deep learning architectures (`backend/`), C++17 neural nets (`native/`), and 31-feature `FusionEngine` |
| [FRONTEND.md](FRONTEND.md) | Next.js components, custom hooks, AI route, and API integration |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | Command cheat sheet and endpoint reference |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | High-level system architecture and capabilities |
| [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md) | Feature and component completion checklist |
| [backend/README.md](backend/README.md) | Deep learning backend guide |
| [native/README.md](native/README.md) | C11 & C++17 native engine guide |

---

## License

MIT License — provided for educational and research purposes.
