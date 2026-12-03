# Avchon Native (C11 & C++17)

Zero-dependency C11 + C++17 rewrite of both the root respiratory diagnostics engine (`main.py`, `api.py`, `audio_analyzer.py`, `touch_analyzer.py`, `video_analyzer.py`, `fusion_engine.py`, `conditions.py`) and the `backend/` multimodal ML service (`backend/main.py`, `backend/api/routes.py`, `backend/ml_models/*`, `backend/data_pipeline/*`, `backend/train_*.py`).

## Architecture

### C11 Core (`include/avchon/*.h`, `src/c/*.c`)
- **`common.h` / `common.c`**: Deterministic `xoshiro256**` PRNG, normal & Dirichlet samplers, percentile & clamping helpers.
- **`conditions.h` / `conditions.c`**: Root 8-class respiratory condition metadata (`normal`, `pneumonia`, `asthma`, `copd`, `pleural_effusion`, `pneumothorax`, `bronchitis`, `pulmonary_edema`) and backend 7-class definitions & ensemble weights.
- **`dsp.h` / `dsp.c`**: Radix-2 Cooley-Tukey FFT, exact arbitrary-length Bluestein FFT, 128-band Mel spectrogram (`power_to_db`), 3rd-order Butterworth low-pass filter (`avchon_filtfilt`), `avchon_find_peaks`, and PCM/IEEE-float WAV reader & writer.
- **`audio_analyzer.h` / `audio_analyzer.c`**: 13-feature spectral/time-domain extraction, waveform simulation, and clinical findings interpretation.
- **`touch_analyzer.h` / `touch_analyzer.c`**: 9-feature tactile/percussion/fremitus/expansion analyzer + 17-feature 3-axis accelerometer extractor.
- **`video_analyzer.h` / `video_analyzer.c`**: 9-feature chest-wall motion analyzer (Butterworth `filtfilt` + peak/trough I:E ratio, regularity, effort) and grayscale vertical gradient motion estimator.

### C++17 ML, Server & CLIs (`include/avchon/*.hpp`, `src/cpp/*.cpp`)
- **`json.hpp` / `json.cpp`**: Self-contained JSON parser and serializer.
- **`random_forest.hpp` / `random_forest.cpp`**: `StandardScaler`, CART Gini `DecisionTreeClassifier`, 300-tree `RandomForestClassifier` with binary persistence (`model.bin`), and `ClassificationReport`.
- **`fusion_engine.hpp` / `fusion_engine.cpp`**: 31-feature multimodal `FusionEngine` (supports Kaggle `Respiratory_Sound_Database` WAV+CSV or synthetic generation).
- **`neural_net.hpp` / `neural_net.cpp`**: Pure C++17 `Conv2D`, `Conv3D`, `Dense`, `Adam` training (`BackendSensorModel`, `BackendAudioModel`, `BackendVideoModel`), `ModelManager` weighted ensemble (`0.40` / `0.35` / `0.25`), and `DatasetGenerator`.
- **`http_server.hpp` / `http_server.cpp`**: Portable WinSock2/POSIX HTTP/1.1 server with CORS and `multipart/form-data` support exposing `/health`, `/ready`, `/conditions`, `/diagnose`, `/diagnose/upload`, `/waveform/{cond}`, `/motion/{cond}`, `/accuracy`, `/models/status`, and `/api/diagnose*`.

## Building & Running

```bash
cd native
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Executables
- `avchon_cli [demo [condition] | accuracy | export]` — CLI demo, accuracy report, and CSV waveform/motion export.
- `avchon_server [--host 0.0.0.0] [--port 8000] [--model model.bin] [--data-dir data] [--weights-dir ml_models/weights]` — Unified HTTP REST server.
- `avchon_backend_cli [setup-data | train-sensor | verify]` — Synthetic dataset setup, Sensor Dense NN training, and ensemble verification.
