"""
Respiratory models built on frozen PANNs embeddings + small linear heads.

Lung model  (lung_sound_model_panns.npz)
    - crackle / wheeze detectors: logistic regression on pooled PANNs frame
      features (~2.6 s), trained on SPRSound event annotations
    - diagnosis head: logistic regression on the 10 s window embedding,
      optionally plus 6 detector summary features of the whole recording
Cough model (cough_model_panns.npz)
    - cough segmentation -> PANNs embedding (+ segment stats, + optional
      questionnaire metadata) -> dry / wet probability

Heads are plain arrays in .npz files (no pickles), inference is NumPy + the
PANNs network (PyTorch).
"""

import json
from pathlib import Path

import numpy as np

SR = 16000
WIN, HOP = 10 * SR, 5 * SR
SLIDE, STEP = 8, 4           # detector: 8 frames (~2.6 s), hop 4 frames
DET_SCALE = 10.0             # detector features are multiplied by this before the diagnosis head


class LinearHead:
    def __init__(self, mean, scale, coef, intercept):
        self.mean, self.scale = np.asarray(mean, np.float32), np.asarray(scale, np.float32)
        self.coef, self.intercept = np.asarray(coef, np.float32), np.asarray(intercept, np.float32)

    @classmethod
    def from_sklearn(cls, scaler, clf):
        return cls(scaler.mean_, scaler.scale_, clf.coef_, clf.intercept_)

    def predict_proba(self, X):
        z = (np.asarray(X, np.float32) - self.mean) / self.scale
        logits = z @ self.coef.T + self.intercept
        if logits.shape[1] == 1:
            p1 = 1.0 / (1.0 + np.exp(-logits[:, 0]))
            return np.stack([1 - p1, p1], axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def arrays(self, prefix):
        return {f"{prefix}__mean": self.mean, f"{prefix}__scale": self.scale,
                f"{prefix}__coef": self.coef, f"{prefix}__intercept": self.intercept}

    @classmethod
    def from_arrays(cls, d, prefix):
        return cls(*(d[f"{prefix}__{k}"] for k in ("mean", "scale", "coef", "intercept")))


def save_heads(path, heads, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, h in heads.items():
        arrays.update(h.arrays(name))
    arrays["metadata"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **arrays)


def load_heads(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["metadata"]))
    names = sorted({k.split("__")[0] for k in d.files if "__" in k})
    return {n: LinearHead.from_arrays(d, n) for n in names}, meta


def window_starts_16k(n_samples, max_windows=6):
    """Start samples of the 10 s windows (50 % overlap, tail kept if > 5 s unseen)."""
    if n_samples <= WIN:
        return [0]
    starts = list(range(0, n_samples - WIN + 1, HOP))
    if n_samples - (starts[-1] + WIN) > SR * 5:
        starts.append(n_samples - WIN)
    return starts[:max_windows]


def split_windows_16k(y, max_windows=6):
    return [y[s:s + WIN] for s in window_starts_16k(len(y), max_windows)]


def sliding_pooled(frames):
    """(T, C) frame features -> (n, C) max+mean pooled groups of SLIDE frames."""
    starts = range(0, max(1, len(frames) - SLIDE + 1), STEP)
    return np.stack([frames[a:a + SLIDE].max(0) + frames[a:a + SLIDE].mean(0) for a in starts])


def detector_summary(p_crackle, p_wheeze):
    c, w = np.asarray(p_crackle), np.asarray(p_wheeze)
    return np.array([c.max(), c.mean(), (c > .5).mean(), w.max(), w.mean(), (w > .5).mean()], np.float32)


_EXTRACTORS = {}


def get_extractor(name, weights_dir):
    from ml_models.panns import PannsFeatureExtractor
    key = (name, str(weights_dir))
    if key not in _EXTRACTORS:
        _EXTRACTORS[key] = PannsFeatureExtractor(name, weights_dir)
    return _EXTRACTORS[key]


class PannsLungModel:
    def __init__(self, path, panns_dir):
        self.heads, self.metadata = load_heads(path)
        self.ext = get_extractor(self.metadata.get("panns", "cnn14_16k"), panns_dir)

    def predict_file(self, audio_path, max_windows=9):
        from ml_models.audio_features import load_audio
        y = load_audio(audio_path, sr=SR)
        embs, pc, pw = [], [], []
        for w in split_windows_16k(y, max_windows):
            pooled, frames = self.ext.embed_with_frames(w)
            embs.append(pooled)
            if "crackle" in self.heads:
                v = sliding_pooled(frames)
                pc.append(self.heads["crackle"].predict_proba(v)[:, 1])
                pw.append(self.heads["wheeze"].predict_proba(v)[:, 1])
        X = np.stack(embs)
        findings = {}
        if pc:
            det = detector_summary(np.concatenate(pc), np.concatenate(pw))
            findings = {"crackles": {"max_probability": round(float(det[0]), 3),
                                     "fraction_of_recording": round(float(det[2]), 3)},
                        "wheezes": {"max_probability": round(float(det[3]), 3),
                                    "fraction_of_recording": round(float(det[5]), 3)},
                        "adventitious_sounds_note": (
                            "Experimental: detector trained on paediatric SPRSound recordings "
                            "(AUC crackle 0.78 / wheeze 0.86 there) but weak on other devices "
                            "(KAUH AUC 0.49 / 0.64); treat as a hint, not a finding.")}
            if self.metadata.get("use_detector_features"):
                X = np.hstack([X, np.repeat(DET_SCALE * det[None], len(X), axis=0)])
        probs = self.heads["diagnosis"].predict_proba(X).mean(axis=0)
        return probs, len(embs), findings


class PannsCoughModel:
    def __init__(self, path, panns_dir):
        self.heads, self.metadata = load_heads(path)
        self.ext = get_extractor(self.metadata.get("panns", "cnn14_16k"), panns_dir)

    def metadata_vector(self, info):
        """Optional questionnaire answers -> the 8 metadata features used in training."""
        info = info or {}
        age = info.get("age")
        try:
            age = float(age)
        except (TypeError, ValueError):
            age = None
        g = str(info.get("gender", "")).lower()
        rc, fv = info.get("respiratory_condition"), info.get("fever_muscle_pain")
        tf = lambda v: 1.0 if str(v).lower() in ("true", "1", "yes") else 0.0
        default_age = self.metadata.get("age_median", 35.0)
        return np.array([(age if age is not None else default_age) / 100, float(age is None),
                         float(g == "male"), float(g == "female"),
                         tf(rc), float(rc is None), tf(fv), float(fv is None)], np.float32)

    def predict_file(self, audio_path, info=None):
        from ml_models.audio_features import load_audio
        from ml_models.cough_segmentation import segment_coughs
        y = load_audio(audio_path, sr=SR)[:10 * SR]
        seg, segs = segment_coughs(y, SR)
        clip = seg[:10 * SR] if self.metadata.get("segmented", True) else y
        x = self.ext.embed([clip])[0]
        if self.metadata.get("use_segment_stats"):
            durs = [b - a for a, b in segs]
            x = np.concatenate([x, [len(segs), np.mean(durs) if durs else 0.0, sum(durs), len(y) / SR]])
        if self.metadata.get("use_metadata"):
            x = np.concatenate([x, self.metadata_vector(info)])
        p = self.heads["cough"].predict_proba(x[None].astype(np.float32))[0]
        return p, len(segs)
