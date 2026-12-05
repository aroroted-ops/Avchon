"""
Multi-modal fusion engine.

Combines audio (13), touch (9), and video (9) feature vectors → 31 features
and trains a Random Forest classifier that outputs per-condition probabilities.

The engine is self-contained: calling `train()` generates synthetic training
data internally via the three simulators and fits the model in seconds.

Usage
-----
    engine = FusionEngine()
    engine.train()                       # one-time training
    result = engine.diagnose(a_feat, t_feat, v_feat,
                             a_find, t_find, v_find)
    print(result["primary_condition"])
"""

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV

from config import settings
from conditions import CONDITION_KEYS, CONDITIONS, SEVERITY_LABELS
import audio_analyzer as _audio
import touch_analyzer as _touch
import video_analyzer as _video

SAMPLES_PER_CLASS = 500  # synthetic samples per condition


class FusionEngine:
    """
    Multi-modal respiratory diagnostics classifier.

    After calling `train()` the engine can classify any combination of
    the three sensor modalities.
    """

    def __init__(self):
        base = RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", CalibratedClassifierCV(base, cv=3, method="sigmoid")),
        ])
        self.classes_ = CONDITION_KEYS
        self._trained = False
        self.model_path = settings.model_path

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self):
        if self._trained:
            joblib.dump((self.pipeline, self.classes_), self.model_path)
            print(f"Model saved to {self.model_path}")

    def load(self) -> bool:
        if os.path.exists(self.model_path):
            self.pipeline, self.classes_ = joblib.load(self.model_path)
            self._trained = True
            print(f"Model loaded from {self.model_path}")
            return True
        return False

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, verbose: bool = True) -> None:
        """
        Generate synthetic multi-modal training data and fit the classifier.
        Typical runtime: 3–8 seconds on a modern CPU.
        """
        if verbose:
            print("  Generating synthetic training data ...", flush=True)

        rng = np.random.default_rng(0)
        X, y = [], []

        # Check for Kaggle dataset
        kaggle_dir = Path(settings.data_dir) / "Respiratory_Sound_Database" / "Respiratory_Sound_Database"
        diagnosis_csv = kaggle_dir / "patient_diagnosis.csv"
        audio_dir = kaggle_dir / "audio_and_txt_files"
        
        has_kaggle = diagnosis_csv.exists() and audio_dir.exists()

        if has_kaggle:
            if verbose:
                print("  Found Kaggle dataset. Parsing real audio features ...", flush=True)
            diagnoses = pd.read_csv(diagnosis_csv, names=["patient_id", "diagnosis"])
            diag_map = dict(zip(diagnoses["patient_id"], diagnoses["diagnosis"]))
            
            # Map Kaggle diagnosis to our condition keys
            kaggle_to_key = {
                "COPD": "copd",
                "Healthy": "normal",
                "Pneumonia": "pneumonia",
                "Asthma": "asthma",
                "Bronchiectasis": "bronchitis", # Approximation for demo
                "Bronchiolitis": "bronchitis",
                "URTI": "bronchitis",
                "LRTI": "bronchitis"
            }
            
            audio_analyzer = _audio.AudioAnalyzer()
            for audio_file in audio_dir.glob("*.wav"):
                pid = int(audio_file.name.split("_")[0])
                diag = diag_map.get(pid, "Healthy")
                cond = kaggle_to_key.get(diag, "normal")
                
                if cond not in CONDITION_KEYS:
                    cond = "normal"
                
                try:
                    # Extract real audio features
                    a_feat, _ = audio_analyzer.analyze(source=str(audio_file))
                    # Still need touch and video features (simulate them based on the true condition)
                    tf = _touch.simulate_features(cond, rng)
                    vf = _video.simulate_features(cond, rng)
                    
                    X.append(np.concatenate([a_feat, tf, vf]))
                    y.append(cond)
                except Exception as e:
                    # Skip files that fail to load
                    continue
        else:
            if verbose:
                print("  No Kaggle dataset found. Generating synthetic data ...", flush=True)
            for cond in CONDITION_KEYS:
                for _ in range(SAMPLES_PER_CLASS):
                    af = _audio.simulate_features(cond, rng)
                    tf = _touch.simulate_features(cond, rng)
                    vf = _video.simulate_features(cond, rng)
                    X.append(np.concatenate([af, tf, vf]))
                    y.append(cond)

        X = np.array(X, dtype=np.float32)
        y = np.array(y)

        if verbose:
            print(f"  Training on {len(y)} samples x {X.shape[1]} features ...", flush=True)

        self.pipeline.fit(X, y)
        self._trained = True
        self.save()

        if verbose:
            print("  Classifier ready.\n")

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, audio_feat, touch_feat, video_feat) -> dict:
        """
        Return a dict of condition → probability (0–1).
        """
        if not self._trained:
            raise RuntimeError("Call train() before predict().")
        combined = np.concatenate([audio_feat, touch_feat, video_feat]).reshape(1, -1)
        probs = self.pipeline.predict_proba(combined)[0]
        classes = self.pipeline.classes_
        return {c: float(p) for c, p in zip(classes, probs)}

    # ── Full diagnostic report ────────────────────────────────────────────────

    def diagnose(
        self,
        audio_feat, touch_feat, video_feat,
        audio_findings: dict, touch_findings: dict, video_findings: dict,
    ) -> dict:
        """
        Combine sensor readings into a structured diagnostic report.

        Returns
        -------
        dict with keys:
            primary_condition, primary_confidence, differential,
            severity, severity_label, recommendations,
            audio_findings, touch_findings, video_findings,
            probabilities
        """
        probs = self.predict(audio_feat, touch_feat, video_feat)

        # Sort by probability descending
        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        primary_key, primary_conf = ranked[0]
        primary = CONDITIONS[primary_key]

        # Differential: top-3 excluding primary if conf < 0.5
        differential = []
        for k, p in ranked[1:4]:
            if p > 0.05:
                differential.append({
                    "condition": CONDITIONS[k]["name"],
                    "key": k,
                    "confidence": p,
                })

        return {
            "primary_condition": primary["name"],
            "primary_key": primary_key,
            "primary_confidence": primary_conf,
            "description": primary["description"],
            "severity": primary["severity"],
            "severity_label": SEVERITY_LABELS[primary["severity"]],
            "recommendations": primary["recommendations"],
            "differential": differential,
            "audio_findings": audio_findings,
            "touch_findings": touch_findings,
            "video_findings": video_findings,
            "probabilities": dict(ranked),
        }
