# Avchon Native (C11 & C++17)

Zero-dependency C11 + C++17 rewrite of:
- the root respiratory diagnostics engine: `main.py`, `api.py`, `audio_analyzer.py`, `touch_analyzer.py`, `video_analyzer.py`, `fusion_engine.py`, `conditions.py`;
- the **original 7-class** version of the `backend/` service: `backend/main.py`, `backend/api/routes.py`, `backend/ml_models/*`, `backend/data_pipeline/*`, `backend/train_*.py`.

> **Scope note:** the Python backend has since moved to 3 lung-sound classes (`healthy_lungs`, `chronic_respiratory_disease`, `acute_respiratory_infection`), with models trained on real data, a cough model and a crackle/wheeze detector (see `../backend/README.md`). This native port does **not** include those. Its `/api/diagnose*` endpoints still use the 7 original classes (`healthy_lungs`, `asthma`, `pneumonia`, `cough_dry`, `cough_wet`, `hantavirus`, `bacterial_respiratory_disease`) with synthetic or untrained models.

## Architecture

### C11 core (`include/avchon/*.h`, `src/c/*.c`)
- **`common`:** deterministic `xoshiro256**` PRNG, normal and Dirichlet samplers, percentile and clamping helpers.
- **`conditions`:** root 8-class metadata (`normal`, `pneumonia`, `asthma`, `copd`, `pleural_effusion`, `pneumothorax`, `bronchitis`, `pulmonary_edema`), the original backend's 7 classes and its ensemble weights.
- **`dsp`:**
  - **Transforms:** radix-2 Cooley-Tukey FFT, arbitrary-length Bluestein FFT, 128-band mel spectrogram (`power_to_db`).
  - **Filtering:** 3rd-order Butterworth low-pass (`avchon_filtfilt`), `avchon_find_peaks`.
  - **I/O:** PCM/IEEE-float WAV reader and writer.
- **`audio_analyzer`:** 13-feature spectral/time-domain extraction, waveform simulation, findings.
- **`touch_analyzer`:**
  - **Tactile:** 9 features covering percussion, fremitus and expansion.
  - **Accelerometer:** a 17-feature 3-axis extractor.
- **`video_analyzer`:**
  - **Chest-wall motion:** 9 features (filtering + peak/trough I:E ratio, regularity, effort).
  - **Motion estimate:** a grayscale vertical-gradient motion estimator.

### C++17 ML, server and CLIs (`include/avchon/*.hpp`, `src/cpp/*.cpp`)
- **`json`:** self-contained JSON parser and serializer.
- **`random_forest`:** `StandardScaler`, CART Gini decision trees, 300-tree `RandomForestClassifier` with binary persistence (`model.bin`), `ClassificationReport`.
- **`fusion_engine`:** 31-feature multimodal `FusionEngine` (Kaggle `Respiratory_Sound_Database` WAV + CSV, or synthetic data).
- **`neural_net`:**
  - **Layers:** `Conv2D`, `Conv3D`, `Dense`, trained with Adam (`BackendSensorModel`, `BackendAudioModel`, `BackendVideoModel`).
  - **Ensemble:** `ModelManager` weighted ensemble (0.40 / 0.35 / 0.25).
  - **Data:** `DatasetGenerator`.
- **`http_server`:** portable WinSock2/POSIX HTTP/1.1 server with CORS and `multipart/form-data`. Serves `/health`, `/ready`, `/conditions`, `/diagnose`, `/diagnose/upload`, `/waveform/{cond}`, `/motion/{cond}`, `/accuracy`, `/models/status` and `/api/diagnose` (+ `/audio-only`, `/video-only`, `/sensor-only`).

## Building and running

```bash
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

On Windows with MSVC, add `--config Release` to `cmake --build` and `-C Release` to `ctest`, and run executables from `build/Release/`.

### Executables
- `avchon_cli [demo [condition] | accuracy | export]`: CLI demo, accuracy report, CSV waveform/motion export.
- `avchon_server [--host 0.0.0.0] [--port 8000] [--model model.bin] [--data-dir data] [--weights-dir ml_models/weights]`: unified HTTP server.
- `avchon_backend_cli [setup-data | train-sensor | verify]`: synthetic dataset setup, sensor network training, ensemble check.

The native server can replace the Python backend for the frontend on port 8000, with the 7-class behaviour above.
