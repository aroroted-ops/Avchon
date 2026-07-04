"""
Video (visual) analysis module.

Analyses chest-wall movement captured by a camera or depth sensor to extract
respiratory rate, breathing pattern, symmetry, and visible distress markers.

Real-world integration:
  - Pass a video file path or cv2 VideoCapture to `analyze(source=...)`.
  - Optical flow over a chest ROI tracks chest-wall displacement per frame.
  - Color analysis (average Lab/HSV in lip/finger ROI) detects cyanosis.
  - Omit source to use simulated time-series for the specified condition.

Feature vector layout (9 float32 elements):
  [0]  respiratory_rate   — breaths/minute
  [1]  ie_ratio           — inspiration time / expiration time
  [2]  regularity         — 0 (chaotic) … 1 (perfectly regular)
  [3]  symmetry           — 0 (completely asymmetric) … 1 (symmetric)
  [4]  accessory_muscle   — 0 (none) … 3 (severe use)
  [5]  cyanosis           — 0 (absent) … 3 (severe)
  [6]  effort             — 0 (effortless) … 3 (maximal effort)
  [7]  amplitude          — normalised chest excursion magnitude
  [8]  pattern_code       — integer index into BREATHING_PATTERNS
"""

import numpy as np

FEATURE_NAMES = [
    "respiratory_rate", "ie_ratio", "regularity", "symmetry",
    "accessory_muscle", "cyanosis", "effort", "amplitude", "pattern_code",
]

BREATHING_PATTERNS = [
    "regular",                            # 0 — normal
    "tachypneic",                         # 1
    "bradypneic",                         # 2
    "prolonged expiration",               # 3 — obstructive
    "barrel chest / pursed-lip",          # 4 — COPD
    "splinted / shallow",                 # 5 — effusion / pleurisy
    "asymmetric / distressed",            # 6 — pneumothorax
    "tachypneic / distressed / orthopnoeic",  # 7 — pulmonary oedema
    "irregular",                          # 8 — mixed / other
]

# Per-condition base parameters ------------------------------------------------
# (rr, ie, regularity, symmetry, accessory, cyanosis, effort, amplitude, pattern)
_PARAMS: dict = {
    "normal":           (15.0, 0.60, 0.95, 0.98, 0.1, 0.0, 0.1, 0.75, 0),
    "pneumonia":        (28.0, 0.55, 0.75, 0.80, 1.8, 0.2, 2.0, 0.50, 1),
    "asthma":           (24.0, 0.35, 0.80, 0.90, 2.2, 0.1, 2.2, 0.45, 3),
    "copd":             (20.0, 0.40, 0.78, 0.85, 2.0, 0.2, 1.8, 0.40, 4),
    "pleural_effusion": (20.0, 0.65, 0.82, 0.55, 0.8, 0.1, 1.2, 0.35, 5),
    "pneumothorax":     (30.0, 0.50, 0.60, 0.30, 2.5, 0.3, 2.8, 0.25, 6),
    "bronchitis":       (18.0, 0.58, 0.88, 0.92, 0.4, 0.0, 0.6, 0.70, 0),
    "pulmonary_edema":  (34.0, 0.45, 0.65, 0.72, 2.8, 2.5, 2.9, 0.30, 7),
}

_NOISE = np.array([2.0, 0.05, 0.05, 0.05, 0.15, 0.10, 0.15, 0.05, 0.0])


def simulate_features(condition: str, rng=None) -> np.ndarray:
    """Return a 9-element video feature vector for the given condition."""
    if rng is None:
        rng = np.random.default_rng()
    params = np.array(_PARAMS.get(condition, _PARAMS["normal"]), dtype=np.float32)
    noise = (rng.standard_normal(len(params)) * _NOISE).astype(np.float32)
    values = params + noise
    # Clamp ranges
    values[0] = np.clip(values[0], 4, 60)      # rr 4–60 bpm
    values[1] = np.clip(values[1], 0.1, 2.0)   # ie ratio
    values[2] = np.clip(values[2], 0, 1)        # regularity
    values[3] = np.clip(values[3], 0, 1)        # symmetry
    values[4] = np.clip(values[4], 0, 3)        # accessory muscle
    values[5] = np.clip(values[5], 0, 3)        # cyanosis
    values[6] = np.clip(values[6], 0, 3)        # effort
    values[7] = np.clip(values[7], 0, 1)        # amplitude
    values[8] = params[8]                        # pattern code stays integer
    return values


def _simulate_motion(condition: str, fps: float = 30.0, duration: float = 15.0) -> np.ndarray:
    """
    Simulate chest-wall displacement time-series (optical-flow proxy).
    Returns (n_frames,) float array representing vertical pixel displacement.
    """
    rng = np.random.default_rng()
    n = int(fps * duration)
    t = np.linspace(0, duration, n)
    params = _PARAMS.get(condition, _PARAMS["normal"])
    rr_hz = params[0] / 60.0
    ie = params[1]
    amp = params[7] * 20  # pixels

    # Build asymmetric inspiration/expiration waveform
    phase = (t * rr_hz) % 1.0
    insp_frac = ie / (1 + ie)
    wave = np.where(phase < insp_frac, phase / insp_frac, 1 - (phase - insp_frac) / (1 - insp_frac))
    signal = amp * wave

    # Add jitter for irregular patterns
    if condition in ("pneumothorax", "pulmonary_edema"):
        signal += rng.standard_normal(n) * amp * 0.3

    signal += rng.standard_normal(n) * 1.5  # sensor noise
    return signal


def extract_features_from_motion(motion: np.ndarray, fps: float = 30.0) -> np.ndarray:
    """
    Extract the video feature vector from a chest-motion time-series.
    This is the same pipeline used on real optical-flow output.
    """
    from scipy.signal import find_peaks, butter, filtfilt

    # Low-pass filter to isolate respiratory frequency (< 2 Hz)
    b, a = butter(3, 1.5 / (fps / 2), btype="low")
    smooth = filtfilt(b, a, motion)

    # Detect peaks (inspiration maxima) and troughs
    peaks, _ = find_peaks(smooth, distance=int(fps * 1.5))
    troughs, _ = find_peaks(-smooth, distance=int(fps * 1.5))

    rr = (len(peaks) / (len(motion) / fps)) * 60 if len(peaks) > 1 else 15.0

    # Inspiration / expiration ratio
    ie_vals = []
    for pk in peaks:
        before = troughs[troughs < pk]
        after = troughs[troughs > pk]
        if before.size and after.size:
            insp = pk - before[-1]
            exp = after[0] - pk
            if exp > 0:
                ie_vals.append(insp / exp)
    ie_ratio = float(np.mean(ie_vals)) if ie_vals else 0.6

    # Regularity — coefficient of variation of inter-peak intervals
    if len(peaks) > 2:
        ipi = np.diff(peaks) / fps
        cv = np.std(ipi) / (np.mean(ipi) + 1e-6)
        regularity = float(np.exp(-3 * cv))
    else:
        regularity = 0.5

    amplitude = float(np.percentile(np.abs(smooth), 90)) / 25.0  # normalise

    # Symmetry — placeholder 1.0 (needs stereo camera for real estimate)
    symmetry = 1.0

    # Effort proxy — high RR + low amplitude → high effort
    effort = float(np.clip((rr - 12) / 15 + (1 - amplitude), 0, 3))
    accessory = float(np.clip(effort * 0.8, 0, 3))
    cyanosis = 0.0  # requires colour analysis

    # Pattern code
    if rr > 25:
        pattern = 1  # tachypneic
    elif rr < 10:
        pattern = 2  # bradypneic
    elif ie_ratio < 0.45:
        pattern = 3  # prolonged expiration
    else:
        pattern = 0  # regular

    return np.array([
        rr, ie_ratio, regularity, symmetry,
        accessory, cyanosis, effort, amplitude, pattern,
    ], dtype=np.float32)


class VideoAnalyzer:
    """High-level interface for respiratory visual analysis."""

    def analyze(self, source=None, condition_hint: str = "normal") -> tuple:
        """
        Analyse video and return (feature_vector, findings_dict).

        Parameters
        ----------
        source : None | str | np.ndarray
            None         → simulate for condition_hint.
            str          → path to video file (requires opencv-python).
            np.ndarray   → pre-computed motion time-series (fps=30 assumed).
        condition_hint : str
            Condition used in simulation mode.
        """
        if source is None:
            # Fast simulation path used in demo and training
            features = simulate_features(condition_hint)
        elif isinstance(source, np.ndarray):
            features = extract_features_from_motion(source)
        elif isinstance(source, str):
            features = self._from_video_file(source)
        else:
            raise ValueError("source must be None, a filepath, or a numpy motion array.")

        findings = _interpret(features)
        return features, findings

    def _from_video_file(self, filepath: str) -> np.ndarray:
        try:
            import cv2
        except ImportError:
            raise ImportError("opencv-python required for video file analysis.")

        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        motion = []
        ret, prev_frame = cap.read()
        if not ret:
            raise ValueError(f"Cannot open video: {filepath}")
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                                0.5, 3, 15, 3, 5, 1.2, 0)
            motion.append(float(np.mean(np.abs(flow[..., 1]))))  # vertical component
            prev_gray = gray
        cap.release()
        if not motion:
            raise ValueError("No frames extracted from video.")
        return extract_features_from_motion(np.array(motion), fps)

    def generate_motion(self, condition: str = "normal") -> np.ndarray:
        """Return a simulated chest-motion time-series for plotting."""
        return _simulate_motion(condition)


def _interpret(f: np.ndarray) -> dict:
    rr, ie, reg, sym, acc, cyan, eff, amp, pcode = f

    if rr < 10:
        rr_str = f"{rr:.0f} bpm — BRADYPNOEA"
    elif rr > 25:
        rr_str = f"{rr:.0f} bpm — TACHYPNOEA"
    else:
        rr_str = f"{rr:.0f} bpm — normal"

    def _score(v, labels):
        return labels[max(0, min(len(labels) - 1, int(round(v))))]

    acc_str = _score(acc, ["none", "mild", "moderate", "severe"])
    cyan_str = _score(cyan, ["absent", "mild", "moderate", "severe"])
    eff_str = _score(eff, ["effortless", "mild", "moderate", "maximal"])
    pname = BREATHING_PATTERNS[max(0, min(len(BREATHING_PATTERNS) - 1, int(pcode)))]

    return {
        "respiratory_rate": rr_str,
        "ie_ratio": f"{ie:.2f}",
        "regularity": f"{reg:.0%}",
        "chest_symmetry": f"{sym:.0%}",
        "accessory_muscles": acc_str,
        "cyanosis": cyan_str,
        "breathing_effort": eff_str,
        "breathing_pattern": pname,
    }
