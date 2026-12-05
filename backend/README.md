# Avchon Backend (FastAPI)

The backend API of Avchon:

- **Audio:** models trained on real public lung-sound and cough data.
- **Video and sensor:** model wrappers without training data yet.
- **Ensemble:** combines the modalities that have trained weights.

> Research software, not a medical device. Read [ml_models/weights/TRAINING_REPORT.md](ml_models/weights/TRAINING_REPORT.md) before relying on any output.

## What it predicts

| Output | Values | Model |
|---|---|---|
| `prediction` | `healthy_lungs`, `chronic_respiratory_disease` (COPD, bronchiectasis, asthma), `acute_respiratory_infection` (pneumonia, URTI, LRTI, bronchiolitis, bronchitis) | Lung-sound model (ICBHI 2017 + SPRSound + KAUH) |
| `findings.cough_type` | `cough_dry` / `cough_wet` + `wet_probability`, `coughs_detected` | Cough model (COUGHVID v3), when `audio_type=cough` |
| `findings.crackles`, `findings.wheezes` | max probability, fraction of recording | Crackle/wheeze detector (SPRSound events), experimental |

Cross-validated results on unseen patients:

| Model | Result |
|---|---|
| Lung 3-class, pooled | 0.60 balanced accuracy |
| Lung 3-class, on a dataset it was not trained on | 0.33–0.41 (chance 0.33) |
| Cough dry/wet | 0.64 |
| Detector on SPRSound | AUC 0.78 crackle / 0.86 wheeze |

## Quick start

```bash
cd backend
pip install -r requirements.txt               # Python 3.9–3.11; ffmpeg must be on PATH
python prepare_datasets.py --download-panns   # 358 MB PANNs weights (optional, see below)
python main.py                                # http://localhost:8000, docs at /docs
```

The trained model heads are already in `ml_models/weights/`.

**PANNs weights:**
- **Default models:** with PyTorch and the weights in `ml_models/weights/panns/`, the backend uses the pretrained-embedding models.
- **Fallback:** without them it falls back to the NumPy-only log-mel models automatically, with no crackle/wheeze findings.

Docker: `docker build -t avchon-backend .` (see [../DEPLOYMENT.md](../DEPLOYMENT.md)).

## Structure

```
backend/
├── main.py                     # FastAPI app: CORS (CORS_ORIGINS), /health, /models/status, /metrics; loads models at startup
├── config.py                   # classes, model paths, signal/training settings, ensemble weights
├── requirements.txt
├── Dockerfile, .dockerignore
├── api/routes/diagnosis.py     # POST /api/diagnose
├── ml_models/
│   ├── model_manager.py        # loads all models; weighted ensemble over trained modalities
│   ├── audio_model.py          # AudioModel (lung) / CoughModel: PANNs first, log-mel fallback, mock last
│   ├── pretrained_heads.py     # PannsLungModel, PannsCoughModel, crackle/wheeze detector, LinearHead
│   ├── panns.py                # PANNs Cnn14 feature extractor (torch.stft front end)
│   ├── cough_segmentation.py   # cough burst detection
│   ├── audio_features.py       # audio loading (ffmpeg for webm/m4a), 10 s windows, 64-band log-mel
│   ├── linear_audio.py         # log-mel linear models (NumPy inference)
│   ├── audio_networks.py       # optional audio CNN + portable .npz weights
│   ├── video_model.py, sensor_model.py
│   └── weights/                # *.npz heads, *_metrics.json, pretrained_metrics.json,
│                               # TRAINING_REPORT.md, panns/ (git-ignored, 358 MB)
├── data_pipeline/
│   ├── panns_features.py       # PANNs feature extraction for all datasets
│   ├── data_loader.py, preprocessor.py, dataset_generator.py
├── prepare_datasets.py         # downloads + feature building
├── train_pretrained_models.py  # default audio models: CV, leave-one-dataset-out, final heads
├── train_audio_model.py        # log-mel models (--task lung|cough, --arch linear|cnn)
├── train_video_model.py, train_sensor_model.py, setup_data.py   # synthetic-data pipeline
├── verify_backend.py
└── utils/logger.py
```

## API

### `GET /health`
`{"status": "healthy", "version": "1.0.0"}`. Answers once the models are loaded.

### `GET /models/status`
`audio_model_loaded`, `cough_model_loaded`, `video_model_loaded`, `sensor_model_loaded` and `ensemble_ready`. Each is true only when **trained** weights are loaded.

### `GET /metrics`
Prometheus metrics (`prometheus-fastapi-instrumentator`).

### `POST /api/diagnose` (`multipart/form-data`)

| Field | Notes |
|---|---|
| `audio_file` | wav / webm / ogg / m4a |
| `audio_type` | `lung` (default): breath/stethoscope recording, feeds the diagnosis. `cough`: returns the dry/wet finding only |
| `video_file` | mp4 |
| `sensor_data` | JSON string `{"x": [...], "y": [...], "z": [...]}` |
| `age`, `gender`, `respiratory_condition`, `fever_muscle_pain` | Optional; used by the cough model only if trained with them (the current one is not) |

Response:

```json
{
  "success": true,
  "prediction": "chronic_respiratory_disease",
  "confidence": 0.87,
  "class_scores": {"healthy_lungs": 0.05, "chronic_respiratory_disease": 0.87, "acute_respiratory_infection": 0.08},
  "modalities_used": ["audio"],
  "modalities_skipped": ["video"],
  "mock": false,
  "findings": {
    "crackles": {"max_probability": 0.12, "fraction_of_recording": 0.0},
    "wheezes": {"max_probability": 0.91, "fraction_of_recording": 0.4},
    "adventitious_sounds_note": "Experimental: ..."
  },
  "scores": {"audio": 0.87, "video": null, "sensor": null}
}
```

- **Cough-only requests:** return `"prediction": null` with `findings.cough_type`.
- **Mock scores:** `"mock": true` means no trained model was available for any submitted modality, so the scores are random placeholders.

## Models

| Model | How it works | File |
|---|---|---|
| Lung (default) | 16 kHz, 10 s windows → frozen PANNs Cnn14 → logistic regression; window scores averaged | `weights/lung_sound_model_panns.npz` |
| Crackle/wheeze | logistic regressions on ~2.6 s groups of PANNs frame features | same file |
| Cough (default) | segment coughs → PANNs → logistic regression trained on soft expert labels | `weights/cough_model_panns.npz` |
| Lung / cough fallback | 64-band log-mel mean/std → logistic regression, NumPy only | `weights/lung_sound_model.npz`, `weights/cough_model.npz` |
| Video, sensor | 3D CNN / dense network, no real training data | none (mock, skipped) |

Full specifications: [../MODEL_ARCHITECTURE.md](../MODEL_ARCHITECTURE.md).

## Retraining

```bash
# default (pretrained-embedding) models
python prepare_datasets.py --download          # ICBHI 2017 + COUGHVID v3 (~3.5 GB)
python prepare_datasets.py --download-extra    # SPRSound, KAUH, PANNs weights (~5 GB)
python prepare_datasets.py --panns             # PANNs features (~1.5 h on CPU)
python train_pretrained_models.py              # -> weights/*_panns.npz + pretrained_metrics.json

# log-mel fallback models
python train_audio_model.py --task lung        # --arch cnn for the CNN
python train_audio_model.py --task cough

# video / sensor (synthetic data only)
python setup_data.py
python train_video_model.py
python train_sensor_model.py
```

**Data sources:**
- **ICBHI 2017:** `CoughMamba/icbhi` mirror.
- **COUGHVID v3:** Zenodo `10.5281/zenodo.7024894`, MD5-verified.
- **SPRSound:** GitHub, CC BY 4.0.
- **KAUH:** Mendeley `10.17632/jwyy9np4gv.3`, SHA-256-verified.
- **PANNs:** Zenodo `10.5281/zenodo.3987831`, MD5-verified.

Datasets and features go to `data/` (git-ignored).

### Custom data for the video / sensor pipeline

```
data/raw/video/<class>/*.mp4
data/raw/sensor/sensor_data.json   # [{"condition": "healthy_lungs", "x": [...], "y": [...], "z": [...]}]
```

Class folder names must match `config.RESPIRATORY_CONDITIONS`.

## Configuration

| Setting | Where | Default |
|---|---|---|
| Classes, model paths | `config.py` | see file |
| `CORS_ORIGINS` | env | `http://localhost:3000,http://localhost:3001` |
| `WORKERS`, `LOG_LEVEL`, `OMP_NUM_THREADS` | env (Docker) | `1`, `info`, `2` |
| Ensemble weights | `config.py` | audio 0.40, video 0.35, sensor 0.25; threshold 0.6 |

Memory: about 0.9 GB idle and 1.3 GB while scoring audio with the PANNs models.

## Next steps

1. **Phone recordings:** collect phone-recorded breathing and cough audio with clinician-confirmed diagnoses (the domain the app will see).
2. **Breathing rate:** retarget the video and sensor models to breathing-rate estimation, where public data exists.
3. **Detector data:** add ICBHI per-cycle and HF_Lung event labels to the crackle/wheeze detector.
4. **Frontend:** update its labels to the 3 classes and show `findings`.
5. **Before any real patient use:** authentication, storage and a clinical study.

## License

MIT (code).

- **Datasets:** COUGHVID, SPRSound and KAUH are CC BY 4.0; ICBHI 2017 was released for research.
- **PANNs weights:** CC BY 4.0.
