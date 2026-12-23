# Avchon — Implementation Checklist

Status of the repository across its layers. Last updated 5 December 2026.

---

## 1. Frontend (Next.js 16 + React 19)

- [x] Main page, layout and styles (`app/`)
- [x] Recorders: `AudioRecorder` / `VideoRecorder` / `SensorRecorder` + hooks
- [x] `DiagnosticSystem` workflow and `DiagnosisResult`
- [x] Intake and AI assessment views (`patient-questionnaire`, `results-dashboard`, …) and `app/api/diagnose/route.ts`
- [x] API client and config (`lib/api-client.ts`, `lib/config.ts`)
- [x] Docker image (`Dockerfile.frontend`, standalone output)
- [x] `RESPIRATORY_CONDITIONS` updated to the backend's 3 lung classes (legacy 7 kept for the native server)
- [x] `DiagnosisResult` shows class scores, cough type, crackle/wheeze findings, skipped inputs and `mock` warnings
- [x] Breathing / Cough switch (`audio_type`) and audio file upload on the Audio tab
- [x] Fixed: recorder components used their own hook copies, so **Get Diagnosis** never saw a recording
- [x] Recordings sent with their real format (webm/ogg) instead of a mislabelled `audio/wav`; video falls back to webm where MP4 recording is unsupported
- [ ] Add an ESLint config (`pnpm lint` fails: no config file)
- [ ] Remove or reroute the single-modality calls (`/api/diagnose/audio-only` etc. exist only in the native server)

## 2. Backend (`backend/`)

- [x] FastAPI app: `/health`, `/models/status`, `/docs`, `/metrics`, `POST /api/diagnose`
- [x] Models load once at startup, each independently; untrained modalities are left out of the ensemble
- [x] Configurable CORS (`CORS_ORIGINS`)
- [x] **Lung-sound model on real data**: PANNs Cnn14 embeddings + linear head, ICBHI 2017 + SPRSound + KAUH
- [x] **Cough model on real data**: cough segmentation + PANNs + soft expert labels (COUGHVID v3)
- [x] Crackle/wheeze detector (SPRSound events), returned as an experimental finding
- [x] Log-mel NumPy-only fallback models
- [x] Reproducible data pipeline: checksummed downloads (`prepare_datasets.py`), PANNs feature extraction
- [x] Evaluation: patient-grouped CV, per-dataset results, leave-one-dataset-out (`TRAINING_REPORT.md`, `pretrained_metrics.json`)
- [x] Portable weights (`.npz`), verified on the pinned stack (TF 2.14, PyTorch 2.1.1, NumPy 1.24)
- [x] Docker image (`backend/Dockerfile`)
- [ ] Lung diagnosis that generalises to new hospitals/devices (currently near chance on an unseen dataset)
- [ ] ICBHI per-cycle crackle/wheeze labels in the detector (needs the Kaggle/official copy with `.txt` annotations)
- [ ] HF_Lung V1 in the detector (downloaded, not used)
- [ ] Video model on real data (public data has breathing-rate labels, not diagnoses: retarget to breathing rate)
- [ ] Sensor model on real data (same)
- [ ] Phone-recorded audio with clinician-confirmed diagnoses (the deployment domain)
- [ ] Root endpoint `/` lists `/diagnose`; the route is `/api/diagnose`

## 3. Root fusion engine (8 classes)

- [x] Conditions database, analyzers, 31-feature calibrated Random Forest, CLI and REST API
- [x] Kaggle ICBHI downloader (`download_dataset.py`)
- [x] Fixed missing `numpy` import in `fusion_engine.py` (the API crashed on startup)
- [x] Docker image (`Dockerfile`), pinned from `uv.lock`
- [ ] Real touch/video data (touch and video features are simulated from the label)

## 4. Native C11 & C++17 engine (`native/`)

- [x] C11 DSP and analyzers; C++17 JSON, Random Forest, fusion engine, neural networks, HTTP server
- [x] `avchon_cli`, `avchon_server`, `avchon_backend_cli`, `avchon_tests`
- [ ] Port of the new backend classes / real-data audio models

## 5. Deployment and operations

- [x] Docker Compose: frontend, backend, nginx, Prometheus, Grafana (+ optional fusion API)
- [x] nginx routing `/` → frontend, `/backend/*` → backend; `/metrics` kept internal
- [x] Grafana datasource provisioning; password from `.env`
- [x] Kubernetes manifests (kustomize): Deployments, Services, HPA, PDBs, Ingress, restricted Pod Security
- [x] Manifests validated against Kubernetes 1.28 and 1.31 schemas; containers tested with the pod security settings
- [x] `.gitattributes` keeps container/config files on LF line endings
- [ ] Swap `Makefile.new` → `Makefile`
- [ ] Deploy to a real cluster (not yet tested end to end on Kubernetes)
- [ ] HTTPS (TLS blocks in the ingress), NetworkPolicy, CI pipeline for image builds

## 6. Documentation

- [x] README, SETUP_GUIDE, DEPLOYMENT, MODEL_ARCHITECTURE, FRONTEND, QUICK_REFERENCE, PROJECT_SUMMARY, PROJECT_COMPLETION
- [x] backend/README, native/README, TRAINING_REPORT

## 7. Clinical and regulatory (not started)

- [ ] Authentication, authorisation, encrypted storage of patient data
- [ ] Clinical study with ethics approval (UK: HRA/REC) and clinician-labelled data
- [ ] Clinical validation and regulatory work (UK MHRA / UKCA, EU MDR, FDA). Strictly research software until then
