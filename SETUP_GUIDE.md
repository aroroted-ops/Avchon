# Avchon — Setup and Usage Guide

## System overview

Avchon combines four layers in one repository:

1. **Next.js frontend** (`app/`, `components/`, `hooks/`, `lib/`): the `RespiAI` web app. It records microphone audio, webcam video and device motion, sends them to the backend and shows the result. It also has an optional AI assessment route (`app/api/diagnose/route.ts`, Vercel AI Gateway).
2. **Backend API** (`backend/`): FastAPI service.
   - **Audio:** trained on real public data. Lung sounds → healthy / chronic / acute; coughs → dry / wet; experimental crackle/wheeze detector. It uses pretrained PANNs embeddings, with NumPy-only log-mel models as a fallback.
   - **Video and sensor:** model wrappers without real training data. The ensemble skips them until they have trained weights.
3. **Root fusion engine** (`api.py`, `main.py`, `fusion_engine.py`): a separate 8-condition engine (31 engineered audio, touch and video features + calibrated Random Forest), trained on synthetic data or the Kaggle ICBHI copy.
4. **Native engine** (`native/`): zero-dependency C11/C++17 port of the root engine and of the original 7-class backend, with one HTTP server.

> **Disclaimer:** for education and research only. Not a medical device and not for clinical diagnosis.

---

## Prerequisites

| Component | Requirements |
|---|---|
| Frontend | Node.js 20+ (Next.js 16), `pnpm` 9 (or `npm`) |
| Backend (`backend/`) | Python 3.9–3.11 (`tensorflow==2.14.0`), `pip`, **ffmpeg on PATH** (decodes webm/ogg/m4a uploads), ~2 GB RAM |
| Root fusion engine | Python 3.9+ with `uv` (or `pip`) |
| Docker stack | Docker with Compose v2; give Docker Desktop at least 4 GB RAM |
| Kubernetes | `kubectl` (kustomize built in), an ingress-nginx controller, a container registry |
| Native engine | CMake 3.16+, a C11 and C++17 compiler (GCC, Clang or MSVC) |

---

## Option A: Docker Compose (whole stack)

```bash
cp .env.example .env            # set GRAFANA_ADMIN_PASSWORD; optionally AI_GATEWAY_API_KEY
docker compose up --build -d    # or: make compose-up
docker compose --profile fusion up --build -d   # also start the root fusion API

docker compose logs -f
docker compose down
```

| URL | Service |
|---|---|
| http://localhost | Web app through nginx (`/` → frontend, `/backend/*` → backend API) |
| http://localhost:8000/docs | Backend API directly |
| http://localhost:9090 | Prometheus |
| http://localhost:3001 | Grafana (user `admin`, password from `.env`) |
| http://localhost:8002 | Root fusion API (profile `fusion` only) |

Use http://localhost rather than :3000. The frontend image is built to call `/backend/api` on the same origin, which only exists behind nginx.

Kubernetes, image details and production notes: [DEPLOYMENT.md](DEPLOYMENT.md).

---

## Option B: Backend and frontend locally

### 1. Backend

```bash
cd backend
pip install -r requirements.txt

# Pretrained PANNs weights (358 MB, checksum-verified). Optional: without them
# (or without PyTorch) the backend uses the log-mel models automatically.
python prepare_datasets.py --download-panns

python verify_backend.py        # optional import check
python main.py                  # http://localhost:8000
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness (models are loaded at startup) |
| `GET /models/status` | Which models have trained weights |
| `GET /docs` | Swagger UI |
| `GET /metrics` | Prometheus metrics |
| `POST /api/diagnose` | Diagnosis (see [API reference](#api-reference)) |

The trained audio heads are already in `backend/ml_models/weights/`, so no training is needed to run the API.

### 2. Frontend

From the repository root:

```bash
pnpm install
pnpm dev                         # http://localhost:3000
```

`.env.local`:

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
AI_GATEWAY_API_KEY=...           # only for the optional AI assessment route
```

The backend allows browser calls from `http://localhost:3000` and `:3001` by default. Change this with the `CORS_ORIGINS` environment variable (comma-separated).

---

## Option C: Native C11/C++17 engine

The native server exposes the root 8-class endpoints (`/diagnose`, `/diagnose/upload`, `/conditions`, `/waveform/{cond}`, `/motion/{cond}`, `/accuracy`). It also serves the original 7-class backend endpoints (`/api/diagnose`, `/api/diagnose/audio-only`, `/api/diagnose/video-only`, `/api/diagnose/sensor-only`, `/models/status`).

It does **not** include the trained real-data audio models of `backend/`.

```bash
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/avchon_server --host 0.0.0.0 --port 8000
./build/avchon_cli demo | demo pneumonia | accuracy | export
./build/avchon_backend_cli setup-data | train-sensor | verify
```

On Windows with MSVC, add `--config Release` to `cmake --build` and `-C Release` to `ctest`, and run executables from `build/Release/`.

---

## Option D: Root fusion engine (Python)

```bash
uv sync
uv run python main.py demo            # all conditions
uv run python main.py demo pneumonia
uv run python main.py accuracy
uv run python main.py plot
uv run uvicorn api:app --reload --port 8002
```

The engine trains itself on first start and saves `model.joblib`.

To use real ICBHI audio features, download the Kaggle copy into `data/` with `python download_dataset.py`. This needs `~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` and `KAGGLE_KEY`.

---

## Training the backend audio models

The weights in the repository were produced by the steps below. Retraining is only needed to change the data or method. Full results are in [backend/ml_models/weights/TRAINING_REPORT.md](backend/ml_models/weights/TRAINING_REPORT.md).

### Pretrained-embedding models (default)

```bash
cd backend
python prepare_datasets.py --download          # ICBHI 2017 + COUGHVID v3 (~3.5 GB)
python prepare_datasets.py --download-extra    # SPRSound (git clone), KAUH, PANNs weights (~5 GB)
python prepare_datasets.py --panns             # PANNs features for all datasets (~1.5 h CPU)
python train_pretrained_models.py              # CV, leave-one-dataset-out, saves *_panns.npz
```

| Dataset | Used for | Licence |
|---|---|---|
| ICBHI 2017 (Hugging Face mirror `CoughMamba/icbhi`) | lung-sound diagnosis | free for research |
| SPRSound (SJTU, GitHub) | lung-sound diagnosis (children) + crackle/wheeze events | CC BY 4.0 |
| KAUH (Mendeley `10.17632/jwyy9np4gv.3`) | lung-sound diagnosis (adults) | CC BY 4.0 |
| COUGHVID v3 (Zenodo `10.5281/zenodo.7024894`) | dry/wet cough | CC BY 4.0 |
| PANNs Cnn14 16 kHz (Zenodo `10.5281/zenodo.3987831`) | pretrained feature extractor | CC BY 4.0 |

Downloads are checksum-verified where the source publishes a checksum.

### Log-mel fallback models

```bash
python prepare_datasets.py --download
python train_audio_model.py --task lung       # linear by default; --arch cnn for the CNN
python train_audio_model.py --task cough
```

### Video and sensor models (synthetic data only)

```bash
python setup_data.py              # synthetic audio/video/sensor samples in data/raw/
python train_video_model.py       # -> ml_models/weights/video_model.h5
python train_sensor_model.py      # -> ml_models/weights/sensor_model.h5
```

`ModelManager` currently loads the video and sensor wrappers without weights. They return mock scores, which the ensemble leaves out.

Custom data layout (folder names = classes in `backend/config.py`):

```
backend/data/raw/
├── video/<class>/*.mp4
└── sensor/sensor_data.json     # [{"condition": "healthy_lungs", "x": [...], "y": [...], "z": [...]}]
```

---

## Configuration

### Backend (`backend/config.py`)

```python
LUNG_SOUND_CLASSES = {0: "healthy_lungs", 1: "chronic_respiratory_disease", 2: "acute_respiratory_infection"}
COUGH_CLASSES      = {0: "cough_dry", 1: "cough_wet"}
RESPIRATORY_CONDITIONS = LUNG_SOUND_CLASSES      # shared by audio, video, sensor and the ensemble

LUNG_SOUND_PANNS_MODEL_PATH = MODELS_DIR / "lung_sound_model_panns.npz"   # preferred
COUGH_PANNS_MODEL_PATH      = MODELS_DIR / "cough_model_panns.npz"
LUNG_SOUND_MODEL_PATH       = MODELS_DIR / "lung_sound_model.npz"         # log-mel fallback
COUGH_MODEL_PATH            = MODELS_DIR / "cough_model.npz"
PANNS_DIR                   = MODELS_DIR / "panns"

SAMPLE_RATE = 22050; AUDIO_DURATION = 10        # log-mel models (64 mel bands, see ml_models/audio_features.py)
VIDEO_FRAME_RATE = 30; VIDEO_HEIGHT = VIDEO_WIDTH = 224
SENSOR_SAMPLE_RATE = 100; SENSOR_CHANNELS = 3
AUDIO_WEIGHT, VIDEO_WEIGHT, SENSOR_WEIGHT = 0.4, 0.35, 0.25
CONFIDENCE_THRESHOLD = 0.6
```

### Backend environment variables

| Variable | Default | Purpose |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:3001` | Allowed browser origins |
| `WORKERS` | `1` | Uvicorn workers (Docker). Each holds the models (~1.3 GB) |
| `LOG_LEVEL` | `info` | Uvicorn log level (Docker) |
| `OMP_NUM_THREADS` | `2` | CPU threads for inference (Docker) |

### Root engine (`config.py`, Pydantic settings / `.env`)

`app_name`, `log_level`, `model_path` (`model.joblib`), `data_dir` (`data`).

---

## API reference

### Backend `POST /api/diagnose` (`multipart/form-data`)

| Field | Type | Notes |
|---|---|---|
| `audio_file` | file | wav, webm, ogg or m4a |
| `audio_type` | `lung` (default) or `cough` | `lung` feeds the diagnosis; `cough` returns the dry/wet finding |
| `video_file` | file | mp4 |
| `sensor_data` | JSON string | `{"x": [...], "y": [...], "z": [...]}` |
| `age`, `gender`, `respiratory_condition`, `fever_muscle_pain` | optional | Used by the cough model only if it was trained with them (the current model does not use them) |

Response (lung recording):

```json
{
  "success": true,
  "prediction": "healthy_lungs",
  "confidence": 0.97,
  "class_scores": {"healthy_lungs": 0.97, "chronic_respiratory_disease": 0.02, "acute_respiratory_infection": 0.01},
  "modalities_used": ["audio"],
  "modalities_skipped": [],
  "mock": false,
  "findings": {
    "crackles": {"max_probability": 0.0, "fraction_of_recording": 0.0},
    "wheezes":  {"max_probability": 0.0, "fraction_of_recording": 0.0},
    "adventitious_sounds_note": "Experimental: ..."
  },
  "scores": {"audio": 0.97, "video": null, "sensor": null}
}
```

A cough-only request returns `prediction: null` and `findings.cough_type` with `type`, `confidence`, `wet_probability` and `coughs_detected`.

### Root `api.py` (and `avchon_server`)

`GET /health`, `GET /ready` (503 until trained), `GET /conditions`, `POST /diagnose` (JSON `{"condition_hint": "pneumonia", "touch_sensor": {...}}`), `POST /diagnose/upload` (multipart), `GET /waveform/{condition}?duration_s=3.0`, `GET /motion/{condition}`, `GET /accuracy`.

---

## Testing and verification

```bash
cd backend && python verify_backend.py
make smoke-test                                   # backend on :8000
make smoke-test API=http://localhost/backend WAV=recording.wav   # through nginx
make smoke-test-fusion                            # root API on :8002
cd native && ctest --test-dir build --output-on-failure
pnpm lint && pnpm build
```

> The `make` targets are in `Makefile.new`. Rename it to `Makefile` to use them.

---

## Troubleshooting

### Backend
- **`"mock": true` in responses.** No trained weights are loaded for the modalities you sent. For audio, check that `ml_models/weights/*.npz` exist. Video and sensor are always mock for now.
- **No `crackles` / `wheezes` in `findings` (log-mel fallback in use).** The startup log shows "Loaded PANNs-based audio model" when the preferred models are active; otherwise a "PANNs model unavailable" line gives the reason. Usually the fix is `python prepare_datasets.py --download-panns` or installing PyTorch.
- **Audio upload fails to decode.** Install ffmpeg and put it on PATH. Browsers record webm/ogg.
- **TensorFlow will not install on Python 3.12+.** `tensorflow==2.14.0` needs Python 3.9–3.11. Use a 3.11 environment or the Docker image.
- **Port 8000 in use.** Stop the other server, or run `uvicorn main:app --port 8001` and update `NEXT_PUBLIC_API_BASE_URL`.

### Frontend
- **Cannot reach the backend.** Check it is running and `NEXT_PUBLIC_API_BASE_URL` is set. In Docker use http://localhost, not :3000.
- **Get Diagnosis is greyed out.** Press Stop after recording, or upload a file. The button stays disabled while a recording is in progress.
- **Cough gives no diagnosis.** That's by design: in Cough mode the result is the cough type only. Switch to Breathing for the diagnosis.
- **Microphone or camera blocked.** Allow permissions and use `localhost` or HTTPS.
- **No accelerometer data.** Desktop browsers have no motion sensor. Test on a phone (HTTPS needed).

### Docker / Kubernetes
See [DEPLOYMENT.md](DEPLOYMENT.md).

---

## Related documentation

[README.md](README.md) · [DEPLOYMENT.md](DEPLOYMENT.md) · [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) · [backend/ml_models/weights/TRAINING_REPORT.md](backend/ml_models/weights/TRAINING_REPORT.md) · [FRONTEND.md](FRONTEND.md) · [QUICK_REFERENCE.md](QUICK_REFERENCE.md) · [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) · [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md) · [backend/README.md](backend/README.md) · [native/README.md](native/README.md)
