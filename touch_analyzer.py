"""
Touch / tactile analysis module.

Simulates or processes data from chest-contact sensors that replicate
clinical percussion, tactile fremitus palpation, and chest-expansion
measurement.

Real-world hardware integration:
  - Microphone array (contact microphones) for percussion analysis.
  - Force-sensitive resistors on both hemithoraces for fremitus.
  - Stretch sensors or IMUs on a chest belt for expansion.
  - Pass measured values as a dict to `analyze(sensor_data=...)`.

Feature vector layout (9 float32 elements):
  [0]  percussion_left     — 1 (flat) … 5 (hyperresonant)
  [1]  percussion_right    — same scale
  [2]  fremitus_left       — 0 (absent) … 3 (increased)
  [3]  fremitus_right      — same scale
  [4]  expansion_left      — chest excursion in normalised cm (0–5)
  [5]  expansion_right     — same
  [6]  expansion_asymmetry — |left − right| / max(left, right)
  [7]  tracheal_deviation  — cm from midline (negative = left, positive = right)
  [8]  chest_rigidity      — 0 (soft) … 3 (rigid / splinting)
"""

import numpy as np

FEATURE_NAMES = [
    "percussion_left", "percussion_right",
    "fremitus_left", "fremitus_right",
    "expansion_left", "expansion_right",
    "expansion_asymmetry", "tracheal_deviation",
    "chest_rigidity",
]

# Percussion: 1=flat 2=stony_dull 3=dull 4=resonant 5=hyperresonant
_PERC = {"flat": 1, "stony_dull": 2, "dull": 3, "resonant": 4, "hyperresonant": 5}

# Per-condition base parameters ------------------------------------------------
# (perc_L, perc_R, frem_L, frem_R, exp_L, exp_R, tracheal_dev, rigidity)
_PARAMS: dict = {
    "normal":           (4.0, 4.0, 2.0, 2.0, 3.5, 3.5, 0.0, 0.3),
    "pneumonia":        (3.0, 2.8, 2.8, 2.6, 2.5, 2.0, 0.1, 0.8),  # right lobe typical
    "asthma":           (4.8, 4.8, 1.2, 1.2, 1.8, 1.8, 0.0, 1.5),
    "copd":             (4.9, 4.9, 1.0, 1.0, 1.5, 1.5, 0.0, 0.8),
    "pleural_effusion": (2.0, 4.0, 0.8, 2.0, 1.2, 3.2, 0.2, 1.2),  # left-sided effusion
    "pneumothorax":     (5.0, 4.0, 0.2, 2.0, 0.5, 3.4, 0.4, 0.5),  # left-sided ptx
    "bronchitis":       (4.0, 4.0, 2.0, 2.0, 3.2, 3.2, 0.0, 0.5),
    "pulmonary_edema":  (3.0, 3.0, 2.7, 2.7, 1.6, 1.6, 0.0, 1.8),
}

_NOISE = np.array([0.20, 0.20, 0.20, 0.20, 0.25, 0.25, 0.08, 0.15])


def simulate_features(condition: str, rng=None) -> np.ndarray:
    """
    Return a 9-element touch feature vector for the given condition.
    Used for rapid training-data synthesis.
    """
    if rng is None:
        rng = np.random.default_rng()
    params = np.array(_PARAMS.get(condition, _PARAMS["normal"]), dtype=np.float32)
    noise = (rng.standard_normal(len(params)) * _NOISE).astype(np.float32)
    values = np.clip(params + noise, 0, None)
    # Enforce scale caps
    values[:2] = np.clip(values[:2], 1, 5)    # percussion 1–5
    values[2:4] = np.clip(values[2:4], 0, 3)  # fremitus 0–3
    values[4:6] = np.clip(values[4:6], 0, 5)  # expansion 0–5 cm
    values[7] = np.clip(values[7], 0, 3)       # rigidity 0–3

    exp_asym = float(abs(values[4] - values[5]) / (max(values[4], values[5]) + 1e-6))
    return np.concatenate([values[:6], [exp_asym], values[6:]])


class TouchAnalyzer:
    """High-level interface for chest tactile analysis."""

    def analyze(self, condition_hint: str = "normal", sensor_data: dict = None) -> tuple:
        """
        Analyse tactile data and return (feature_vector, findings_dict).

        Parameters
        ----------
        condition_hint : str
            Used only in simulation mode (sensor_data is None).
        sensor_data : dict, optional
            Keys matching FEATURE_NAMES with float values from real sensors.
        """
        rng = np.random.default_rng()
        if sensor_data is None:
            features = simulate_features(condition_hint, rng)
        else:
            features = np.array(
                [sensor_data.get(k, 0.0) for k in FEATURE_NAMES], dtype=np.float32
            )
            # Compute expansion asymmetry if raw L/R supplied
            if "expansion_left" in sensor_data and "expansion_right" in sensor_data:
                el = sensor_data["expansion_left"]
                er = sensor_data["expansion_right"]
                features[6] = abs(el - er) / (max(el, er) + 1e-6)

        findings = _interpret(features)
        return features, findings


def _interpret(f: np.ndarray) -> dict:
    perc_L, perc_R, frem_L, frem_R, exp_L, exp_R, asym, trachea, rigidity = f

    _perc_name = {1: "flat", 2: "stony dull", 3: "dull", 4: "resonant", 5: "hyperresonant"}
    _frem_name = {0: "absent", 1: "decreased", 2: "normal", 3: "increased"}

    def _pname(v):
        return _perc_name[max(1, min(5, int(round(v))))]

    def _fname(v):
        return _frem_name[max(0, min(3, int(round(v))))]

    # Tracheal position
    if trachea < -0.3:
        trachea_str = f"deviated left ({trachea:.1f} cm)"
    elif trachea > 0.3:
        trachea_str = f"deviated right (+{trachea:.1f} cm)"
    else:
        trachea_str = "central"

    # Expansion
    avg_exp = (exp_L + exp_R) / 2
    if avg_exp < 1.0:
        exp_qual = "markedly reduced"
    elif avg_exp < 2.5:
        exp_qual = "reduced"
    else:
        exp_qual = "normal"
    exp_sym = "asymmetric" if asym > 0.25 else "symmetric"

    return {
        "percussion_left": _pname(perc_L),
        "percussion_right": _pname(perc_R),
        "fremitus_left": _fname(frem_L),
        "fremitus_right": _fname(frem_R),
        "expansion": f"{exp_qual}, {exp_sym} ({exp_L:.1f} / {exp_R:.1f} cm)",
        "trachea": trachea_str,
        "chest_rigidity": float(rigidity),
    }
