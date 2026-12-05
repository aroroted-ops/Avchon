# AI Medical Diagnostics System — Complete Setup & Usage Guide

## System Overview

Avchon is a multimodal respiratory diagnostics platform combining four complementary layers in one repository:

1. **Next.js Frontend (`app/`, `components/`, `hooks/`, `lib/`)** — Browser UI (`RespiAI`) for microphone audio recording, webcam video capture, device accelerometer collection, and interactive results visualization, plus an optional Next.js AI assessment route (`app/api/diagnose/route.ts`).
2. **Deep Learning Backend (`backend/`)** — Python FastAPI + TensorFlow/Keras service with three modality models (Audio 2D CNN, Video 3D CNN, Sensor Dense NN) and weighted ensemble voting across **7 respiratory conditions** (`healthy_lungs`, `asthma`, `pneumonia`, `cough_dry`, `cough_wet`, `hantavirus`, `bacterial_respiratory_disease`).
3. **Root Multimodal Fusion Engine & Docker Stack (`api.py`, `main.py`, `fusion_engine.py`)** — Self-contained Python 3.9+ CLI and FastAPI service (`31` engineered audio/touch/video features + calibrated 300-tree `RandomForestClassifier`) across **8 respiratory conditions** (`normal`, `pneumonia`, `asthma`, `copd`, `pleural_effusion`, `pneumothorax`, `bronchitis`, `pulmonary_edema`), with optional Kaggle dataset support (`download_dataset.py`), Docker Compose, Nginx, Prometheus, and Grafana.
4. **Native C11 & C++17 Engine (`native/`)** — Zero-dependency C11 + C++17 rewrite built with CMake (`avchon_cli`, `avchon_server`, `avchon_backend_cli`, `avchon_tests`), providing both the 8-class fusion engine and the 7-class neural network backend behind one unified HTTP/1.1 server.

> **Disclaimer:** For educational and research purposes only. Not a medical device and not for clinical diagnosis.

---

## Prerequisites

Depending on which stack(s) you want to run:

| Component | Requirements |
|-----------|--------------|
| **Frontend (Next.js)** | Node.js 18+ (20+ recommended), `pnpm` or `npm` |
| **Deep Learning Backend (`backend/`)** | Python 3.9–3.11 (compatible with `tensorflow==2.14.0` in `backend/requirements.txt`), `pip` |
| **Root Python Engine (`api.py` / `main.py`)** | Python 3.9+ (`uv` or `pip`), optional `kaggle` credentials for real dataset download |
| **Docker Stack** | Docker & Docker Compose v2 |
| **Native C11/C++17 Engine (`native/`)** | CMake 3.16+, C11 & C++17 compiler (GCC, Clang, or MSVC) |

---

## Quick Start Options

Choose the backend option that matches your workflow, then start the Next.js frontend if you want the web UI.

### Option A: Deep Learning Backend (`backend/`) + Next.js Frontend

#### 1. Start the `backend/` FastAPI Server

```bash
cd backend

# Install Python dependencies
pip install -r requirements.txt

# Generate synthetic training data (for testing)
python setup_data.py

# Train the models (writes .h5 weights to backend/ml_models/weights/)
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py

# Verify module imports (optional)
python verify_backend.py

# Start API server on http://localhost:8000
python main.py
```

Endpoints available:
- Root info: `http://localhost:8000/`
- Health check: `http://localhost:8000/health`
- Model status: `http://localhost:8000/models/status`
- Interactive Swagger docs: `http://localhost:8000/docs`
- Diagnosis endpoint: `POST http://localhost:8000/api/diagnose`

#### 2. Start the Next.js Frontend

From the repository root:

```bash
pnpm install
# or: npm install

pnpm dev
# or: npm run dev
```

Open `http://localhost:3000`.

---

### Option B: Native C11/C++17 Engine (`native/`) — Unified Server & CLIs

The native stack builds with zero third-party libraries and exposes **both** the root 8-class endpoints (`/diagnose`, `/diagnose/upload`, `/conditions`, `/waveform/{cond}`, `/motion/{cond}`, `/accuracy`) and the 7-class frontend endpoints (`/api/diagnose`, `/api/diagnose/audio-only`, `/api/diagnose/video-only`, `/api/diagnose/sensor-only`, `/models/status`).

#### Build & Test

```bash
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

*(On Windows with MSVC multi-config generators, pass `--config Release` to `cmake --build` and `-C Release` to `ctest`, and run executables from `build/Release/`.)*

#### Run the Native Server or CLIs

```bash
# Unified HTTP/1.1 REST server (default: 0.0.0.0:8000)
./build/avchon_server --host 0.0.0.0 --port 8000

# Root CLI demo, accuracy report, or CSV waveform/motion export
./build/avchon_cli demo
./build/avchon_cli demo pneumonia
./build/avchon_cli accuracy
./build/avchon_cli export

# Backend ML CLI (synthetic dataset generation, Sensor NN training, verification)
./build/avchon_backend_cli setup-data
./build/avchon_backend_cli train-sensor
./build/avchon_backend_cli verify
```

---

### Option C: Root Python Fusion Engine (`main.py` & `api.py`)

Managed via `pyproject.toml` and `uv.lock`.

```bash
# From repository root (using uv)
uv sync

# Run CLI demo / accuracy / waveform plots
uv run python main.py demo
uv run python main.py demo pneumonia
uv run python main.py accuracy
uv run python main.py plot

# Or start the FastAPI server on http://localhost:8000
uv run uvicorn api:app --reload --port 8000
```

If using `make` on Linux/macOS:
- `make run` — starts `uvicorn api:app --reload --port 8000`
- `make demo` — runs `python main.py demo`
- `make accuracy` — runs `python main.py accuracy`
- `make smoke-test` — verifies `/health`, `/ready`, `/conditions`, and `POST /diagnose`

#### Optional: Download Kaggle Respiratory Sound Database

The root `FusionEngine` automatically uses the Kaggle ICBHI Respiratory Sound Database if present under `data/Respiratory_Sound_Database/Respiratory_Sound_Database/`:

```bash
python download_dataset.py
```

You will need `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables (the script prompts if credentials are missing).

---

### Option D: Docker Compose Stack (Frontend + Backend + Nginx + Prometheus + Grafana)

```bash
cp .env.example .env            # set GRAFANA_ADMIN_PASSWORD
docker compose up --build -d    # or: make compose-up
docker compose --profile fusion up --build -d   # also start the root fusion API

# View logs / stop stack
docker compose logs -f
docker compose down
```

Exposed ports in `docker-compose.yml`:
- **Web app via nginx**: `http://localhost` (`/` -> frontend, `/backend/*` -> backend API)
- **Backend API (`backend`)**: `http://localhost:8000` (`/docs`, `/health`, `/metrics`)
- **Prometheus**: `http://localhost:9090`
- **Grafana**: `http://localhost:3001` (user `admin`, password from `.env`)
- **Fusion API (`fusion-api`, profile `fusion`)**: `http://localhost:8002`

Kubernetes manifests are in `k8s/`. See [DEPLOYMENT.md](DEPLOYMENT.md) for images, Kubernetes and production notes.

---

## Project Structure

```
Avchon/
├── app/                              # Next.js App Router
│   ├── api/diagnose/route.ts         # Optional Vercel AI SDK assessment endpoint
│   ├── globals.css                   # Global styles (Tailwind CSS v4)
│   ├── layout.tsx                    # Root layout
│   └── page.tsx                      # Main RespiAI diagnostic page
│
├── components/
│   ├── medical/                      # Primary RespiAI diagnostic UI
│   │   ├── AudioRecorder.tsx         # Microphone capture & playback
│   │   ├── VideoRecorder.tsx         # Webcam capture & preview
│   │   ├── SensorRecorder.tsx        # Accelerometer capture UI
│   │   ├── DiagnosisResult.tsx       # Multimodal results display
│   │   ├── DiagnosticSystem.tsx      # Main workflow orchestrator
│   │   └── index.ts                  # Barrel exports
│   ├── ui/                           # Radix / shadcn UI primitives
│   ├── audio-analyzer.tsx            # Supporting audio analysis panel
│   ├── video-analyzer.tsx            # Supporting video analysis panel
│   ├── sensor-input.tsx              # Supporting vitals/sensor input panel
│   ├── patient-questionnaire.tsx     # Patient intake questionnaire
│   ├── results-dashboard.tsx         # AI assessment dashboard
│   └── theme-provider.tsx            # Theme provider
│
├── hooks/                            # React custom hooks
│   ├── useAudioRecorder.ts
│   ├── useVideoRecorder.ts
│   ├── useSensorRecorder.ts
│   ├── use-mobile.ts
│   └── use-toast.ts
│
├── lib/                              # Frontend utilities & types
│   ├── config.ts                     # API_ENDPOINTS, RESPIRATORY_CONDITIONS, CONFIDENCE_LEVELS
│   ├── api-client.ts                 # Multipart submission helpers
│   ├── diagnostic-context.tsx        # Session state provider
│   ├── types.ts                      # DiagnosticSession & clinical types
│   └── utils.ts
│
├── backend/                          # Python/TensorFlow deep learning backend (7 classes)
│   ├── main.py                       # FastAPI app (/health, /models/status, /api/diagnose)
│   ├── config.py                     # Audio/video/sensor & training config
│   ├── requirements.txt              # Pinned Python dependencies
│   ├── setup_data.py                 # Synthetic dataset generator runner
│   ├── train_audio_model.py          # Audio 2D CNN trainer
│   ├── train_video_model.py          # Video 3D CNN trainer
│   ├── train_sensor_model.py         # Sensor Dense NN trainer
│   ├── verify_backend.py             # Module import verification script
│   ├── README.md                     # Backend-specific documentation
│   ├── api/
│   │   ├── routes/diagnosis.py       # Active router mounted by backend/main.py
│   │   └── routes.py                 # Additional single-modality route definitions
│   ├── ml_models/
│   │   ├── model_manager.py          # Weighted ensemble (0.40 / 0.35 / 0.25)
│   │   ├── audio_model.py            # AudioModel inference wrapper
│   │   ├── video_model.py            # VideoModel inference wrapper
│   │   └── sensor_model.py           # SensorModel inference wrapper
│   ├── data_pipeline/
│   │   ├── data_loader.py
│   │   ├── preprocessor.py
│   │   └── dataset_generator.py
│   └── utils/logger.py
│
├── native/                           # Zero-dependency C11 & C++17 rewrite
│   ├── CMakeLists.txt                # Builds avchon_c, avchon_cpp, CLIs, server, tests
│   ├── README.md                     # Native stack documentation
│   ├── include/avchon/               # C11 (.h) and C++17 (.hpp) headers
│   ├── src/c/                        # C11 DSP, FFT, Mel, Butterworth, analyzers
│   ├── src/cpp/                      # C++17 JSON, RF, NeuralNet, HTTP server, CLIs
│   └── tests/test_native.cpp         # CTest unit & integration suite
│
├── api.py                            # Root FastAPI service (8-class FusionEngine)
├── main.py                           # Root CLI (demo, accuracy, plot)
├── conditions.py                     # 8-class clinical metadata database
├── config.py                         # Root Pydantic settings (.env)
├── audio_analyzer.py                 # Root 13-feature audio analyzer
├── touch_analyzer.py                 # Root 9-feature touch/percussion analyzer
├── video_analyzer.py                 # Root 9-feature chest-motion analyzer
├── fusion_engine.py                  # 31-feature calibrated RandomForest fusion engine
├── download_dataset.py               # Kaggle ICBHI dataset downloader
├── pyproject.toml & uv.lock          # Root Python project & lockfile
├── Makefile                          # Local, Docker, and smoke-test targets
├── Dockerfile                        # Multi-stage Python 3.12-slim image for api.py
├── docker-compose.yml                # api + nginx + prometheus + grafana
├── nginx.conf                        # Nginx reverse proxy config
├── prometheus.yml                    # Prometheus scrape config
├── package.json & pnpm-lock.yaml     # Frontend dependencies
├── .env.local                        # NEXT_PUBLIC_API_BASE_URL
├── next.config.mjs                   # Next.js configuration
├── postcss.config.mjs                # Tailwind CSS v4 PostCSS config
└── tsconfig.json                     # TypeScript configuration
```

---

## Configuration

### 1. Frontend Environment (`.env.local`)

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
```

For production, point this to your deployed API URL over HTTPS:
```bash
NEXT_PUBLIC_API_BASE_URL=https://api.example.com/api
```

### 2. Deep Learning Backend (`backend/config.py`)

Key constants in `backend/config.py`:

```python
# Audio processing
SAMPLE_RATE = 22050          # Hz
AUDIO_DURATION = 10          # seconds
N_MELS = 128                 # mel spectrogram bands
N_FFTX = 2048                # FFT size

# Video processing
VIDEO_FRAME_RATE = 30        # fps
VIDEO_DURATION = 10          # seconds
VIDEO_HEIGHT = 224           # pixels
VIDEO_WIDTH = 224            # pixels

# Sensor processing
SENSOR_SAMPLE_RATE = 100     # Hz
SENSOR_CHANNELS = 3          # x, y, z axes

# Training
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# Ensemble weights
AUDIO_WEIGHT = 0.4
VIDEO_WEIGHT = 0.35
SENSOR_WEIGHT = 0.25
CONFIDENCE_THRESHOLD = 0.6
```

### 3. Root Python Engine (`config.py`)

Configured via environment variables or a root `.env` file (Pydantic `BaseSettings`):

```python
app_name: str = "AI Respiratory Diagnostics System"
log_level: str = "INFO"
model_path: str = "model.joblib"
data_dir: str = "data"
```

---

## Training with Custom Data (`backend/`)

### 1. Organize Raw Data

```
backend/data/raw/
├── audio/
│   ├── healthy_lungs/
│   │   └── sample_001.wav
│   ├── asthma/
│   ├── pneumonia/
│   ├── cough_dry/
│   ├── cough_wet/
│   ├── hantavirus/
│   └── bacterial_respiratory_disease/
├── video/
│   ├── healthy_lungs/
│   ├── asthma/
│   └── ...
└── sensor/
    └── sensor_data.json
```

### 2. Sensor JSON Format (`backend/data/raw/sensor/sensor_data.json`)

```json
[
  {
    "condition": "asthma",
    "x": [0.1, 0.2, 0.15],
    "y": [-0.05, -0.1, -0.08],
    "z": [9.8, 9.7, 9.75]
  }
]
```

### 3. Run Training Scripts

```bash
cd backend
python setup_data.py          # Optional: generate synthetic data first
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
```

Trained weights are written to `backend/ml_models/weights/` (`audio_model.h5`, `video_model.h5`, `sensor_model.h5`).

---

## API Reference Summary

### `backend/` Service & `native` (`avchon_server`) `/api/*` Endpoints

- `GET /health` — Health status
- `GET /models/status` — Loaded status of audio, video, sensor, and ensemble models
- `POST /api/diagnose` (`multipart/form-data`: optional `audio_file`, `video_file`, `sensor_data` JSON string) — Multimodal ensemble prediction
- `POST /api/diagnose/audio-only`, `/api/diagnose/video-only`, `/api/diagnose/sensor-only` — Served by `avchon_server` (and defined in `backend/api/routes.py`)

### Root `api.py` & `native` (`avchon_server`) Endpoints

- `GET /health` — Liveness probe
- `GET /ready` — Readiness probe (`503` until `FusionEngine` is loaded/trained)
- `GET /conditions` — List all 8 conditions with clinical metadata
- `POST /diagnose` (`application/json`: `{"condition_hint": "pneumonia", "touch_sensor": {...}}`) — 8-class multimodal diagnosis
- `POST /diagnose/upload` (`multipart/form-data`: `audio_file` required, `video_file`, `touch_sensor_json`, `condition_hint`) — Real WAV/MP4/touch upload diagnosis
- `GET /waveform/{condition}?duration_s=3.0` — Simulated audio waveform samples
- `GET /motion/{condition}` — Simulated 30 fps chest-motion samples
- `GET /accuracy` — Per-class precision/recall/F1 on synthetic evaluation set

---

## Testing & Verification

```bash
# 1. Native C11/C++17 test suite
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# 2. Backend structure & imports
cd ../backend
python verify_backend.py

# 3. Root API smoke test (with api.py or avchon_server running on port 8000)
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl http://localhost:8000/conditions

# 4. Frontend lint & production build
cd ..
pnpm lint
pnpm build
```

---

## Troubleshooting

### Backend / API Issues
- **Backend models not loaded / mock predictions:** Run `setup_data.py` and the `train_*.py` scripts inside `backend/`, or inspect `GET /models/status`. Note that `AudioModel`, `VideoModel`, and `SensorModel` fall back to mock predictions when `.h5` weights are not loaded.
- **`backend/requirements.txt` install issues on newer Python:** `tensorflow==2.14.0` requires Python 3.9–3.11. For Python 3.12+, use the root `pyproject.toml` stack (`uv sync`), Docker (`Dockerfile` uses `python:3.12-slim`), or the zero-dependency `native/` C++17 server.
- **Port 8000 already in use:** Stop the conflicting server or pass `--port 8001` to `uvicorn api:app` or `avchon_server --port 8001` (and update `NEXT_PUBLIC_API_BASE_URL` in `.env.local`).
- **Out of memory during TensorFlow training:** Reduce `BATCH_SIZE` in `backend/config.py` and train one modality script at a time.

### Frontend Issues
- **Cannot connect to backend:** Confirm a backend (`backend/main.py` or `avchon_server`) is listening on port `8000` and verify `NEXT_PUBLIC_API_BASE_URL` in `.env.local`.
- **Microphone / camera permission denied:** Grant browser permissions and serve over `localhost` or HTTPS.
- **No accelerometer data:** Desktop browsers and devices without motion hardware do not emit `DeviceMotionEvent` data.
- **Port 3000 conflict with Docker Compose Grafana:** Change Grafana's host port in `docker-compose.yml` or start Next.js with `pnpm dev -- -p 3001`.

---

## Related Documentation

- [README.md](README.md) — Repository overview and quick start
- [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) — Detailed specifications for both the `backend/` neural models and the root `FusionEngine`
- [FRONTEND.md](FRONTEND.md) — Next.js components, hooks, and API client guide
- [QUICK_REFERENCE.md](QUICK_REFERENCE.md) — Command and endpoint cheat sheet
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) — Architecture and technology summary
- [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md) — Implementation checklist
- [backend/README.md](backend/README.md) — Deep learning backend documentation
- [native/README.md](native/README.md) — C11 & C++17 native engine documentation
