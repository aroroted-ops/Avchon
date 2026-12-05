import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from config import (
    LUNG_SOUND_MODEL_PATH, COUGH_MODEL_PATH, LUNG_SOUND_CLASSES, COUGH_CLASSES,
    LUNG_SOUND_PANNS_MODEL_PATH, COUGH_PANNS_MODEL_PATH, PANNS_DIR,
)

logger = logging.getLogger(__name__)

# Long recordings are scored on at most this many 10 s windows (≈ 50 s of audio)
MAX_INFERENCE_WINDOWS = 9


@lru_cache(maxsize=4)
def _load(path_str):
    """Load a trained model (linear or CNN) once per process (requests reuse it)."""
    with np.load(path_str, allow_pickle=False) as d:
        is_linear = "coef" in d.files
    if is_linear:
        from ml_models.linear_audio import LinearAudioClassifier

        model = LinearAudioClassifier.load(path_str)
        meta = model.metadata
    else:
        from ml_models.audio_networks import load_model_npz

        model, meta = load_model_npz(path_str)
    logger.info("Loaded %s model from %s", meta.get("task"), path_str)
    return model, meta


class AudioModel:
    """
    Lung-sound classifier (stethoscope / chest recordings).

    Trained on ICBHI 2017 (see weights/TRAINING_REPORT.md); predicts
    healthy_lungs / chronic_respiratory_disease / acute_respiratory_infection.
    The weights file may hold a linear model (default, best in patient-level
    cross-validation) or a CNN; both are loaded transparently. The recording is
    cut into 10 s windows and the window probabilities are averaged, so any
    recording length works.
    """

    default_path = LUNG_SOUND_MODEL_PATH
    pretrained_path = LUNG_SOUND_PANNS_MODEL_PATH
    classes = LUNG_SOUND_CLASSES
    modality = "audio"

    def __init__(self, model_path=None):
        self.model = None
        self.pretrained = None
        self.metadata = {}
        # 1st choice: PANNs-embedding model (needs torch + PANNs weights)
        if model_path is None and self.pretrained_path.exists():
            self._load_pretrained()
        if self.pretrained is not None:
            return
        # fallback: NumPy-only log-mel model
        path = Path(model_path) if model_path else self.default_path
        if path.exists():
            self.load(path)
        else:
            logger.warning("No trained weights at %s - predictions will be mocked. "
                           "Run prepare_datasets.py and train_audio_model.py.", path)

    def _load_pretrained(self):
        try:
            from ml_models.pretrained_heads import PannsLungModel
            self.pretrained = PannsLungModel(self.pretrained_path, PANNS_DIR)
            self.metadata = self.pretrained.metadata
            self.model = self.pretrained  # marks the model as trained for status checks
            logger.info("Loaded PANNs-based %s model", self.modality)
        except Exception as e:
            logger.warning("PANNs model unavailable (%s); using the log-mel fallback", e)
            self.pretrained = None

    def load(self, model_path):
        try:
            self.model, self.metadata = _load(str(model_path))
        except Exception as e:
            logger.error(f"Error loading audio model: {str(e)}")
            self.model = None

    def preprocess_audio(self, audio_path):
        from ml_models.audio_features import features_from_file

        return features_from_file(audio_path, max_windows=MAX_INFERENCE_WINDOWS)

    def predict(self, audio_path, info=None):
        if self.model is None:
            return self._mock_prediction()
        if self.pretrained is not None:
            try:
                return self._predict_pretrained(audio_path, info)
            except Exception as e:
                logger.error(f"Pretrained audio prediction error: {str(e)}")
                return self._mock_prediction()
        try:
            feats = self.preprocess_audio(audio_path).astype(np.float32)
            window_scores = self.model.predict(feats, verbose=0)
            scores = window_scores.mean(axis=0)
            idx = int(np.argmax(scores))
            return {
                "condition": self.classes[idx],
                "confidence": float(scores[idx]),
                "scores": scores.tolist(),
                "labels": [self.classes[i] for i in range(len(self.classes))],
                "windows": int(len(feats)),
                "modality": self.modality,
                "mock": False,
            }
        except Exception as e:
            logger.error(f"Audio prediction error: {str(e)}")
            return self._mock_prediction()

    def _predict_pretrained(self, audio_path, info=None):
        scores, n_windows, findings = self.pretrained.predict_file(audio_path)
        idx = int(np.argmax(scores))
        return {
            "condition": self.classes[idx],
            "confidence": float(scores[idx]),
            "scores": scores.tolist(),
            "labels": [self.classes[i] for i in range(len(self.classes))],
            "windows": int(n_windows),
            "findings": findings,
            "model": "panns",
            "modality": self.modality,
            "mock": False,
        }

    def _mock_prediction(self):
        """Random scores, clearly flagged, used only when no trained model is present."""
        scores = np.random.dirichlet(np.ones(len(self.classes)))
        idx = int(np.argmax(scores))
        return {
            "condition": self.classes[idx],
            "confidence": float(scores[idx]),
            "scores": scores.tolist(),
            "labels": [self.classes[i] for i in range(len(self.classes))],
            "modality": self.modality,
            "mock": True,
        }


class CoughModel(AudioModel):
    """
    Cough-type classifier (dry vs wet), trained on the expert-labelled part of
    COUGHVID v3. It describes the cough; it is not a diagnosis, so its output
    is reported as a finding and not fused into the condition ensemble.
    """

    default_path = COUGH_MODEL_PATH
    pretrained_path = COUGH_PANNS_MODEL_PATH
    classes = COUGH_CLASSES
    modality = "cough"

    def _load_pretrained(self):
        try:
            from ml_models.pretrained_heads import PannsCoughModel
            self.pretrained = PannsCoughModel(self.pretrained_path, PANNS_DIR)
            self.metadata = self.pretrained.metadata
            self.model = self.pretrained
            logger.info("Loaded PANNs-based cough model")
        except Exception as e:
            logger.warning("PANNs cough model unavailable (%s); using the log-mel fallback", e)
            self.pretrained = None

    def _predict_pretrained(self, audio_path, info=None):
        p, n_coughs = self.pretrained.predict_file(audio_path, info)
        idx = int(np.argmax(p))
        return {
            "condition": self.classes[idx],
            "confidence": float(p[idx]),
            "scores": p.tolist(),
            "labels": [self.classes[i] for i in range(len(self.classes))],
            "wet_probability": float(p[1]),
            "coughs_detected": int(n_coughs),
            "model": "panns",
            "modality": self.modality,
            "mock": False,
        }

    def preprocess_audio(self, audio_path):
        from ml_models.audio_features import features_from_file

        # cough clips are short; score the first 10 s like in training
        return features_from_file(audio_path, max_windows=1)
