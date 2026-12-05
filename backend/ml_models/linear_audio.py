"""
Linear audio classifier: logistic regression on per-band log-mel statistics.

On ICBHI's 126 patients this beat the CNN in patient-grouped cross-validation
(see weights/lung_metrics.json): with this little data a small, regularised
model generalises to new patients better than a deep one.

Inference is pure NumPy (standardise -> linear -> softmax/sigmoid), and the
parameters are stored in a plain .npz, so loading needs neither TensorFlow nor
a matching scikit-learn version.
"""

import json
from pathlib import Path

import numpy as np


def mel_stats(specs):
    """(n, n_mels, n_frames[, 1]) spectrograms in [0, 1] -> (n, 2*n_mels) mean/std per band."""
    s = np.asarray(specs, dtype=np.float32)
    if s.ndim == 4:
        s = s[..., 0]
    return np.concatenate([s.mean(axis=2), s.std(axis=2)], axis=1)


class LinearAudioClassifier:
    def __init__(self, mean=None, scale=None, coef=None, intercept=None, metadata=None):
        self.mean, self.scale = mean, scale
        self.coef, self.intercept = coef, intercept
        self.metadata = metadata or {}

    # ── training (needs scikit-learn) ───────────────────────────────────────
    @classmethod
    def fit(cls, specs, y, C=0.05, metadata=None):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        F = mel_stats(specs)
        scaler = StandardScaler().fit(F)
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
        clf.fit(scaler.transform(F), y)
        meta = dict(metadata or {}, arch="linear", C=C)
        return cls(scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32),
                   clf.coef_.astype(np.float32), clf.intercept_.astype(np.float32), meta)

    # ── inference (NumPy only) ──────────────────────────────────────────────
    def predict(self, specs, verbose=0):
        """Same call signature as a Keras model: returns per-window class probabilities."""
        z = (mel_stats(specs) - self.mean) / self.scale
        logits = z @ self.coef.T + self.intercept
        if logits.shape[1] == 1:  # binary logistic regression
            p1 = 1.0 / (1.0 + np.exp(-logits[:, 0]))
            return np.stack([1.0 - p1, p1], axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mean=self.mean, scale=self.scale, coef=self.coef,
                            intercept=self.intercept,
                            metadata=np.array(json.dumps(self.metadata)))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        return cls(d["mean"], d["scale"], d["coef"], d["intercept"],
                   json.loads(str(d["metadata"])))
