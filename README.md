# Avchon — AI Respiratory Diagnostics System

![Status](https://img.shields.io/badge/status-research-orange) ![License](https://img.shields.io/badge/license-MIT-blue)

A full-stack, multi-engine research system for respiratory analysis from **audio** (lung sounds and coughs), **video** (chest-wall motion) and **accelerometer / touch sensor** data.

The repository contains four layers:

| Layer | Where | What it is |
|---|---|---|
| **Frontend** | `app/`, `components/`, `hooks/`, `lib/` | Next.js 16 / React 19 web app (`RespiAI`): records audio, video and motion data and shows results |
| **Backend API** | `backend/` | FastAPI service with the **trained audio models** (lung sounds: healthy / chronic / acute; cough: dry / wet) plus video and sensor model wrappers |
| **Root fusion engine** | `api.py`, `main.py`, `fusion_engine.py` | Separate 8-condition demo engine (31 engineered features + Random Forest), trained on synthetic data |
| **Native engine** | `native/` | Zero-dependency C11/C++17 port of the root engine and of the original 7-class backend |

Deployment: Docker images for each service, Docker Compose (with nginx, Prometheus and Grafana) and Kubernetes manifests (`k8s/`). See [DEPLOYMENT.md](DEPLOYMENT.md).

> **Medical disclaimer:** strictly for **education and research**. Not a medical device. Do not use for diagnosis or treatment decisions.

---

## Architecture

```
                  Browser ── http://localhost (nginx / ingress)
                     │
        ┌────────────┴─────────────┐
        │ /                        │ /backend/*  (prefix stripped)
        ▼                          ▼
┌───────────────────────┐   ┌─────────────────────────────────────────────┐
│ Next.js frontend :3000│   │ backend/  FastAPI :8000                     │
│ Audio/Video/Sensor    │   │  Audio  ─ PANNs Cnn14 embeddings + linear   │
│ recorders, results    │   │           heads (lung 3-class, cough        │
│ POST /api/diagnose    │   │           dry/wet, crackle/wheeze detector) │
│ (optional AI summary, │   │           fallback: log-mel linear models   │
│  Vercel AI Gateway)   │   │  Video  ─ 3D CNN wrapper   (no real weights)│
└───────────────────────┘   │  Sensor ─ Dense NN wrapper (no real weights)│
                            │  Ensemble 0.40/0.35/0.25, untrained         │
                            │  modalities skipped. /metrics -> Prometheus │
                            └─────────────────────────────────────────────┘

  Optional / alternative engines
  ┌───────────────────────────────────┐   ┌────────────────────────────────┐
  │ Root fusion API (api.py) :8002*   │   │ native/ avchon_server :8000    │
  │ 8 conditions, 31 features, RF     │   │ C11/C++17 port of the root     │
  │ synthetic training data           │   │ engine + original 7-class API  │
  └───────────────────────────────────┘   └────────────────────────────────┘
  * port 8002 in Docker Compose (profile "fusion"); 8000 when run alone
```

---

## Conditions per engine

### Backend (`backend/config.py`) — trained on real public data

| Output | Classes | Trained on |
|---|---|---|
| Lung-sound diagnosis | `healthy_lungs`, `chronic_respiratory_disease` (COPD, bronchiectasis, asthma), `acute_respiratory_infection` (pneumonia, URTI, LRTI, bronchiolitis, bronchitis) | ICBHI 2017 + SPRSound + KAUH |
| Cough type (a finding, not a diagnosis) | `cough_dry`, `cough_wet` | COUGHVID v3 (expert-labelled subset) |
| Adventitious sounds (experimental finding) | crackle / wheeze probabilities | SPRSound event annotations |

Hantavirus and "bacterial respiratory disease" were removed: no public recordings exist for them. Results and limitations are in [backend/ml_models/weights/TRAINING_REPORT.md](backend/ml_models/weights/TRAINING_REPORT.md).

The frontend shows these classes and findings, with a Breathing / Cough switch on its Audio tab. **Out of sync:** the native engine still uses the original 7 classes (`healthy_lungs`, `asthma`, `pneumonia`, `cough_dry`, `cough_wet`, `hantavirus`, `bacterial_respiratory_disease`); the frontend keeps their labels so native results still display.

### Root fusion engine (`conditions.py`) and native `avchon_cli` / `avchon_server` — 8 classes

`normal` (severity 0), `bronchitis` (1), `asthma` (2), `pneumonia` (3), `copd` (3), `pleural_effusion` (3), `pneumothorax` (4), `pulmonary_edema` (4).

### How good are the audio models?

From cross-validation on patients or clips the model never saw. Balanced accuracy is the average recall per class: chance is 0.33 for 3 classes and 0.50 for 2.

| Model | Result |
|---|---|
| Lung-sound diagnosis, pooled datasets | 0.60 balanced accuracy |
| Lung-sound diagnosis, **on a dataset it was not trained on** | 0.33–0.41, near chance: does not yet transfer to new hospitals or devices |
| Healthy vs disease, on an unseen dataset | AUC 0.76 (ICBHI), 0.61 (KAUH), 0.53 (SPRSound children) |
| Cough dry vs wet | 0.64 balanced accuracy, AUC 0.69 |

---

## Quick start

### Option A — Docker Compose (everything, recommended)

```bash
cp .env.example .env            # set GRAFANA_ADMIN_PASSWORD
docker compose up --build -d    # or: make compose-up
```

Open **http://localhost**. The backend API is on `:8000`, Prometheus on `:9090` and Grafana on `:3001`. The first build downloads about 2 GB.

### Option B — Backend + frontend locally

```bash
# backend (Python 3.9–3.11; ffmpeg on PATH for webm/ogg/m4a audio)
cd backend
pip install -r requirements.txt
python prepare_datasets.py --download-panns   # 358 MB pretrained weights (optional; log-mel fallback without)
python main.py                                # http://localhost:8000  (docs: /docs)

# frontend (repository root, Node 20+)
pnpm install
pnpm dev                                      # http://localhost:3000
```

The frontend reads `NEXT_PUBLIC_API_BASE_URL` from `.env.local` (default `http://localhost:8000/api`).

### Option C — Native C11/C++17 server (no dependencies)

```bash
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
ctest --test-dir build --output-on-failure
./build/avchon_server --host 0.0.0.0 --port 8000
```

### Option D — Root fusion engine (Python)

```bash
uv sync
uv run python main.py demo
uv run uvicorn api:app --reload --port 8002
```

### Option E — Kubernetes

```bash
make push REGISTRY=ghcr.io/<you> IMAGE_TAG=v1
make k8s-deploy REGISTRY=ghcr.io/<you> IMAGE_TAG=v1
```

Details: [DEPLOYMENT.md](DEPLOYMENT.md).

> The `make` targets above are in `Makefile.new`. Rename it to `Makefile` to use them (the desktop app could not overwrite the old file).

---

## Repository structure

```
Avchon/
├── README.md, SETUP_GUIDE.md, DEPLOYMENT.md, MODEL_ARCHITECTURE.md,
│   FRONTEND.md, QUICK_REFERENCE.md, PROJECT_SUMMARY.md, PROJECT_COMPLETION.md
│
├── app/                       # Next.js App Router (page.tsx, api/diagnose/route.ts)
├── components/                # medical/ recorders + results, ui/ primitives, intake panels
├── hooks/                     # useAudioRecorder, useVideoRecorder, useSensorRecorder
├── lib/                       # config.ts, api-client.ts, diagnostic-context.tsx, types.ts
│
├── backend/                   # FastAPI backend (see backend/README.md)
│   ├── main.py                # app, CORS, /health, /models/status, /metrics
│   ├── config.py              # classes, model paths, signal and training settings
│   ├── api/routes/diagnosis.py# POST /api/diagnose
│   ├── ml_models/             # audio (PANNs + log-mel), cough segmentation, video, sensor, ensemble
│   │   └── weights/           # trained heads (.npz), metrics, TRAINING_REPORT.md, panns/ (git-ignored)
│   ├── data_pipeline/         # loaders, preprocessors, PANNs feature extraction
│   ├── prepare_datasets.py    # downloads ICBHI, COUGHVID, SPRSound, KAUH, PANNs; builds features
│   ├── train_audio_model.py   # log-mel linear / CNN audio models
│   ├── train_pretrained_models.py  # PANNs heads, CV, leave-one-dataset-out
│   ├── train_video_model.py, train_sensor_model.py, setup_data.py, verify_backend.py
│   └── Dockerfile
│
├── native/                    # C11 & C++17 engine (see native/README.md)
│
├── api.py, main.py, fusion_engine.py, conditions.py, config.py,
│   audio_analyzer.py, touch_analyzer.py, video_analyzer.py, download_dataset.py
│                              # root fusion engine
├── pyproject.toml, uv.lock    # root Python dependencies
├── package.json, pnpm-lock.yaml, next.config.mjs, tsconfig.json
│
├── Dockerfile                 # root fusion API image
├── Dockerfile.frontend        # Next.js image (standalone)
├── docker-compose.yml         # frontend + backend + nginx + prometheus + grafana (+ fusion profile)
├── nginx.conf, prometheus.yml, monitoring/   # proxy and monitoring config
├── k8s/                       # Kubernetes manifests (kustomize)
├── .env.example               # docker compose settings
└── Makefile(.new)             # dev, Docker, Kubernetes and smoke-test targets
```

---

## API endpoints

### Backend (`backend/main.py`)

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness (answers once the models are loaded) |
| `GET` | `/models/status` | Which models have trained weights |
| `GET` | `/metrics` | Prometheus metrics (not exposed through nginx or the ingress) |
| `POST` | `/api/diagnose` | `multipart/form-data`: `audio_file`, `audio_type` (`lung` or `cough`), `video_file`, `sensor_data` (JSON), optional `age`, `gender`, `respiratory_condition`, `fever_muscle_pain` |

Through nginx or the ingress these are served under `/backend/…` (for example `/backend/api/diagnose`).

### Native server only

`POST /api/diagnose/audio-only`, `/api/diagnose/video-only` and `/api/diagnose/sensor-only` are served by `avchon_server`. The Python backend does not serve them.

### Root fusion API (`api.py`, also `avchon_server`)

`GET /health`, `GET /ready`, `GET /conditions`, `POST /diagnose` (JSON), `POST /diagnose/upload` (multipart), `GET /waveform/{condition}`, `GET /motion/{condition}`, `GET /accuracy`.

---

## Testing

```bash
cd backend && python verify_backend.py            # backend imports
make smoke-test WAV=path/to/recording.wav         # live backend check
cd native && ctest --test-dir build --output-on-failure
uv run python main.py accuracy                    # root engine
pnpm lint && pnpm build                           # frontend
```

---

## Documentation

| Document | Contents |
|---|---|
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Installation, configuration, training and troubleshooting for every layer |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Docker images, Docker Compose, Kubernetes |
| [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) | Audio, video, sensor and fusion model specifications |
| [backend/ml_models/weights/TRAINING_REPORT.md](backend/ml_models/weights/TRAINING_REPORT.md) | Datasets, method, results and limitations of the trained audio models |
| [FRONTEND.md](FRONTEND.md) | Next.js components, hooks and API integration |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | Commands, ports, endpoints |
| [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) | One-page technical summary |
| [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md) | What is done and what is open |
| [backend/README.md](backend/README.md) | Backend guide |
| [native/README.md](native/README.md) | Native engine guide |

---

## License

Code: MIT. The trained models use COUGHVID, SPRSound, KAUH and the PANNs weights (all CC BY 4.0) and ICBHI 2017 (released freely for research). See the training report for attribution.
