# Avchon — Project Summary

## Overview

Avchon is a full-stack research system for respiratory analysis from audio, video and motion-sensor data. Its main components:

- **Next.js frontend.**
- **Python backend:** audio models trained on real public data.
- **Root fusion engine:** a separate 8-condition demo engine.
- **Native engine:** a zero-dependency C11/C++17 port.
- **Deployment:** Docker images, Docker Compose with monitoring, and Kubernetes manifests.

> For education and research only. Not clinically validated; not a medical device.

---

## Components

### 1. Frontend (`app/`, `components/`, `hooks/`, `lib/`)
- **Stack:** Next.js 16.2.6, React 19, TypeScript 5.7.3, Tailwind CSS v4, Radix/shadcn UI.
- **Diagnostic UI:**
  - **Recorders:** audio, video and sensor (`components/medical/*`, `hooks/use*Recorder.ts`).
  - **Workflow:** `DiagnosticSystem` sends the recordings to the backend's `POST /api/diagnose` and shows the result in `DiagnosisResult`.
- **Optional AI assessment:** `app/api/diagnose/route.ts` (Vercel AI SDK + Zod, via the AI Gateway).
- **Audio input:** Breathing / Cough switch, microphone or file upload; results show class scores, cough type and crackle/wheeze findings.

### 2. Backend (`backend/`)
- **Stack:** FastAPI, Uvicorn, PyTorch (PANNs), TensorFlow/Keras (video, sensor, optional CNN), librosa, scikit-learn, ffmpeg.
- **Lung-sound model:**
  - **Method:** frozen PANNs Cnn14 embeddings → linear head.
  - **Classes:** `healthy_lungs` / `chronic_respiratory_disease` / `acute_respiratory_infection`.
  - **Data:** ICBHI 2017 + SPRSound + KAUH.
  - **Findings:** an experimental crackle/wheeze detector, trained on SPRSound events.
- **Cough model:** segments the coughs, then PANNs → dry/wet head trained on COUGHVID v3 with soft expert labels.
- **Fallback:** NumPy-only log-mel linear models when PyTorch or the PANNs weights are absent.
- **Video and sensor models:** network definitions only. There is no suitable public data, so the ensemble skips them while they are untrained.
- **Ensemble:** 0.40 / 0.35 / 0.25 over modalities with real weights. It reports `modalities_used` and `modalities_skipped`.
- **Ops:**
  - **Startup:** loads the models before `/health` answers.
  - **Monitoring:** Prometheus `/metrics`.
  - **Config:** `CORS_ORIGINS` environment variable.
  - **Tools:** reproducible downloads with checksums (`prepare_datasets.py`) and training/evaluation scripts.

**Honest status of the audio models** (unseen patients or clips):
- **Lung diagnosis:** 0.60 balanced accuracy pooled, but near chance (0.33–0.41) on a dataset it wasn't trained on.
- **Cough:** dry/wet 0.64.
- **Healthy vs disease:** partly transfers with pretrained features (AUC 0.76 on unseen ICBHI).

See `backend/ml_models/weights/TRAINING_REPORT.md`.

### 3. Root fusion engine (`api.py`, `main.py`, `fusion_engine.py`, …)
- **Classes:** 8 (`normal`, `bronchitis`, `asthma`, `pneumonia`, `copd`, `pleural_effusion`, `pneumothorax`, `pulmonary_edema`).
- **Features:** 31 (13 audio + 9 touch + 9 video).
- **Model:** `StandardScaler` → calibrated 300-tree Random Forest, saved as `model.joblib`.
- **Training data:** synthetic. Real ICBHI audio features are used if the Kaggle copy is present.
- **Interfaces:** CLI (`demo`, `accuracy`, `plot`) and a FastAPI REST API.

### 4. Native engine (`native/`)
- **Build:** CMake.
- **C11 layer:** DSP (FFT, Bluestein, mel spectrogram, Butterworth `filtfilt`, WAV I/O) and the analyzers.
- **C++17 layer:** JSON, Random Forest, the fusion engine, neural networks with Adam, and a WinSock2/POSIX HTTP server.
- **Executables:** `avchon_cli`, `avchon_server`, `avchon_backend_cli`, `avchon_tests`.
- **Scope:** ports the root engine and the **original 7-class** backend, not the new real-data audio models.

### 5. Deployment (`Dockerfile*`, `docker-compose.yml`, `k8s/`)
- **Images:**
  - **`avchon-backend`:** CPU-only TF/PyTorch, PANNs weights baked in and checksum-verified, ffmpeg, non-root, read-only filesystem.
  - **`avchon-frontend`:** Next.js standalone.
  - **`avchon-fusion`:** the root API.
- **Compose:** nginx (`/` → frontend, `/backend/*` → backend), Prometheus and Grafana (datasource pre-provisioned). The fusion API is an optional profile.
- **Kubernetes:**
  - **Workloads:** backend and frontend Deployments/Services, HPA (2–6 backend pods), PodDisruptionBudgets.
  - **Ingress:** ingress-nginx with the same routing as nginx.
  - **Security:** namespace enforces the restricted Pod Security Standard.

---

## Documentation map

| File | Purpose |
|---|---|
| [README.md](README.md) | Overview and quick start |
| [SETUP_GUIDE.md](SETUP_GUIDE.md) | Installation, configuration, training, troubleshooting |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Docker and Kubernetes |
| [MODEL_ARCHITECTURE.md](MODEL_ARCHITECTURE.md) | Model specifications |
| [backend/ml_models/weights/TRAINING_REPORT.md](backend/ml_models/weights/TRAINING_REPORT.md) | Datasets, results, limitations |
| [FRONTEND.md](FRONTEND.md) | Frontend guide |
| [QUICK_REFERENCE.md](QUICK_REFERENCE.md) | Cheat sheet |
| [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md) | Done / open checklist |
| [backend/README.md](backend/README.md) | Backend guide |
| [native/README.md](native/README.md) | Native engine guide |
