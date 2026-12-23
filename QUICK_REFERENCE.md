# Avchon — Quick Reference

> `make` targets below are in `Makefile.new`. Rename it to `Makefile` to use them.

## Start

```bash
# Everything in Docker  →  http://localhost
cp .env.example .env && docker compose up --build -d          # make compose-up
docker compose --profile fusion up --build -d                 # + root fusion API (:8002)

# Backend locally (Python 3.9–3.11, ffmpeg on PATH)
cd backend && pip install -r requirements.txt
python prepare_datasets.py --download-panns                   # 358 MB, optional
python main.py                                                # :8000

# Frontend locally
pnpm install && pnpm dev                                      # :3000

# Native C11/C++17 server
cd native && cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/avchon_server --port 8000

# Root fusion engine
uv sync && uv run python main.py demo
uv run uvicorn api:app --port 8002
```

## Ports

| Port | Service |
|---|---|
| 80 | nginx (Docker): `/` frontend, `/backend/*` backend |
| 3000 | Next.js |
| 8000 | Backend API (or native `avchon_server`) |
| 8002 | Root fusion API (Docker profile `fusion`) |
| 9090 | Prometheus |
| 3001 | Grafana |

## Conditions

| Engine | Classes |
|---|---|
| Backend lung-sound model | `healthy_lungs`, `chronic_respiratory_disease`, `acute_respiratory_infection` |
| Backend cough model (finding) | `cough_dry`, `cough_wet` |
| Backend adventitious sounds (experimental) | crackle / wheeze probabilities |
| Native backend port (labels kept in `lib/config.ts` → `LEGACY_CONDITIONS`) | legacy 7 classes: `healthy_lungs`, `asthma`, `pneumonia`, `cough_dry`, `cough_wet`, `hantavirus`, `bacterial_respiratory_disease` |
| Root `conditions.py`, native `avchon_cli` | `normal`, `bronchitis`, `asthma`, `pneumonia`, `copd`, `pleural_effusion`, `pneumothorax`, `pulmonary_edema` |

## Model results (unseen patients / clips)

| Model | Score |
|---|---|
| Lung 3-class, pooled CV | 0.60 balanced accuracy (chance 0.33) |
| Lung 3-class, unseen dataset | 0.33–0.41 |
| Cough dry/wet | 0.64 balanced accuracy, AUC 0.69 |
| Crackle / wheeze detector (SPRSound) | AUC 0.78 / 0.86 (0.49 / 0.64 on KAUH) |

Full details: `backend/ml_models/weights/TRAINING_REPORT.md`.

## Endpoints

```http
# Backend (behind nginx/ingress: prefix /backend)
GET  /health
GET  /models/status
GET  /metrics                    # Prometheus; internal only
GET  /docs
POST /api/diagnose               # multipart: audio_file, audio_type=lung|cough, video_file, sensor_data,
                                 #            optional age, gender, respiratory_condition, fever_muscle_pain

# Native avchon_server only
POST /api/diagnose/audio-only | /video-only | /sensor-only

# Root fusion API (api.py, avchon_server)
GET  /health   GET /ready   GET /conditions   GET /accuracy
POST /diagnose                   # JSON {"condition_hint": "pneumonia", "touch_sensor": {...}}
POST /diagnose/upload            # multipart audio_file (+ video_file, touch_sensor_json)
GET  /waveform/{condition}?duration_s=3.0
GET  /motion/{condition}

# Frontend (Next.js)
POST /api/diagnose               # optional AI assessment (needs AI_GATEWAY_API_KEY)
```

Example:

```bash
curl -F audio_file=@breath.wav http://localhost:8000/api/diagnose
curl -F audio_type=cough -F audio_file=@cough.webm http://localhost/backend/api/diagnose
```

## Training (backend)

```bash
cd backend
python prepare_datasets.py --download --download-extra   # ICBHI, COUGHVID, SPRSound, KAUH, PANNs
python prepare_datasets.py --panns                       # PANNs features (~1.5 h CPU)
python train_pretrained_models.py                        # default models (*_panns.npz)
python train_audio_model.py --task lung|cough [--arch cnn]   # log-mel fallback models
python setup_data.py && python train_video_model.py && python train_sensor_model.py   # synthetic only
```

## Key files

| File | Purpose |
|---|---|
| `backend/main.py` | FastAPI app, CORS (`CORS_ORIGINS`), `/metrics`, model loading at startup |
| `backend/config.py` | Classes, model paths, signal settings, ensemble weights |
| `backend/api/routes/diagnosis.py` | `POST /api/diagnose` |
| `backend/ml_models/pretrained_heads.py` | PANNs lung + cough models, crackle/wheeze detector |
| `backend/ml_models/panns.py` | PANNs Cnn14 feature extractor |
| `backend/ml_models/cough_segmentation.py` | Cough burst detection |
| `backend/ml_models/linear_audio.py`, `audio_features.py` | Log-mel fallback models |
| `backend/ml_models/model_manager.py` | Ensemble (skips untrained modalities) |
| `backend/prepare_datasets.py` | Dataset + PANNs downloads, feature building |
| `backend/train_pretrained_models.py` | Train/evaluate default audio models |
| `lib/config.ts`, `lib/api-client.ts` | Frontend API base URL, labels, client |
| `app/api/diagnose/route.ts` | AI assessment route |
| `api.py`, `fusion_engine.py`, `conditions.py` | Root fusion engine |
| `backend/Dockerfile`, `Dockerfile.frontend`, `Dockerfile` | Backend, frontend, fusion images |
| `docker-compose.yml`, `nginx.conf`, `prometheus.yml`, `monitoring/` | Local stack |
| `k8s/` | Kubernetes manifests |

## Configuration

```bash
# .env.local (frontend dev)
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
AI_GATEWAY_API_KEY=

# .env (docker compose; see .env.example)
GRAFANA_ADMIN_PASSWORD=...
AI_GATEWAY_API_KEY=
INCLUDE_PANNS=1        # 0 = smaller backend image, log-mel models
REGISTRY=local
IMAGE_TAG=latest
```

Backend environment: `CORS_ORIGINS`, `WORKERS` (1), `LOG_LEVEL`, `OMP_NUM_THREADS`.

## Docker and Kubernetes

```bash
make build                        # backend + frontend images
make push REGISTRY=ghcr.io/<you> IMAGE_TAG=v1
make k8s-deploy REGISTRY=ghcr.io/<you> IMAGE_TAG=v1
make k8s-status | k8s-logs | k8s-port-forward | k8s-rollout | k8s-delete
```

## Testing

```bash
cd backend && python verify_backend.py
make smoke-test [API=http://localhost/backend] [WAV=file.wav]
make smoke-test-fusion
cd native && ctest --test-dir build --output-on-failure
pnpm lint && pnpm build
```

## Troubleshooting

| Issue | Fix |
|---|---|
| `"mock": true` | No trained weights for that modality (video/sensor always mock for now) |
| No crackle/wheeze findings | PANNs not loaded: `python prepare_datasets.py --download-panns`, install PyTorch |
| Audio upload fails | Install ffmpeg |
| TensorFlow install fails | Use Python 3.9–3.11 or Docker |
| Get Diagnosis stays greyed out | Finish recording (press Stop) or upload a file first |
| Docker frontend can't reach API | Open http://localhost (nginx), not :3000 |
| Grafana refuses to start | Set `GRAFANA_ADMIN_PASSWORD` in `.env` |

## Documentation

[README](README.md) · [SETUP_GUIDE](SETUP_GUIDE.md) · [DEPLOYMENT](DEPLOYMENT.md) · [MODEL_ARCHITECTURE](MODEL_ARCHITECTURE.md) · [TRAINING_REPORT](backend/ml_models/weights/TRAINING_REPORT.md) · [FRONTEND](FRONTEND.md) · [PROJECT_SUMMARY](PROJECT_SUMMARY.md) · [PROJECT_COMPLETION](PROJECT_COMPLETION.md) · [backend/README](backend/README.md) · [native/README](native/README.md)
