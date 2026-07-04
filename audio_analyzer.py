"""
Audio (auscultation) analysis module.

Processes lung sound recordings or synthetic waveforms and returns a 13-element
feature vector together with human-readable clinical findings.

Real-world integration:
  - Pass a WAV file path to `analyze(source=filepath)`.
  - Pass a (sample_rate, numpy_array) tuple for streaming audio.
  - Omit source to get a simulated waveform for the specified condition.

Feature vector layout (all float32, 13 elements):
  [0]  rms_energy          — overall loudness
  [1]  zcr                 — zero-crossing rate (correlates with crackles)
  [2]  energy_low          — fraction of energy in 50–200 Hz
  [3]  energy_mid          — fraction of energy in 200–500 Hz (normal breath range)
  [4]  energy_wheeze       — fraction of energy in 400–900 Hz (wheeze range)
  [5]  energy_high         — fraction of energy in 900–2000 Hz (crackles / stridor)
  [6]  spectral_centroid   — normalised centre of mass of spectrum
  [7]  spectral_rolloff    — normalised 85 % energy rolloff frequency
  [8]  energy_variance     — frame-level energy variance (crackle burstiness)
  [9]  energy_kurtosis     — frame-level energy kurtosis (crackle sharpness)
  [10] wheeze_periodicity  — peak-to-mean ratio in wheeze band (>5 → wheeze)
  [11] breath_intensity    — 90th-percentile amplitude
  [12] ie_ratio            — inspiration/expiration amplitude ratio
"""

import numpy as np
from scipy.fft import fft, fftfreq

try:
    from scipy.io import wavfile as _wavfile
    _SCIPY_IO = True
except ImportError:
    _SCIPY_IO = False


FEATURE_NAMES = [
    "rms_energy", "zcr", "energy_low", "energy_mid",
    "energy_wheeze", "energy_high", "spectral_centroid",
    "spectral_rolloff", "energy_variance", "energy_kurtosis",
    "wheeze_periodicity", "breath_intensity", "ie_ratio",
]

SAMPLE_RATE = 4000  # Hz — adequate for lung sounds (< 2 kHz content)


# ── Waveform simulation ───────────────────────────────────────────────────────

def _simulate_waveform(condition: str, duration: float = 6.0, noise: float = 0.08) -> tuple:
    """Return (sample_rate, audio_array) for the requested condition."""
    rng = np.random.default_rng()
    sr = SAMPLE_RATE
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    audio = np.zeros(len(t), dtype=np.float32)

    breath_hz = 15 / 60  # 15 breaths/min
    # Inspire on positive half, expire on negative half
    envelope = np.abs(np.sin(2 * np.pi * breath_hz * t))
    insp_mask = np.sin(2 * np.pi * breath_hz * t) > 0

    # Vesicular base (normal)
    for f in (120, 250, 380):
        audio += 0.08 * envelope * np.sin(2 * np.pi * f * t).astype(np.float32)

    cond = condition.lower()

    if cond in ("asthma", "copd"):
        # Continuous expiratory wheeze (polyphonic for asthma)
        exp_mask = ~insp_mask
        freqs = [580, 660] if cond == "asthma" else [520]
        for wf in freqs:
            audio += 0.35 * exp_mask * np.sin(2 * np.pi * wf * t)
        audio[insp_mask] *= 0.5  # prolonged expiration dominates

    if cond in ("pneumonia", "pulmonary_edema"):
        # Discontinuous crackles (transient bursts)
        n_crackles = 80 if cond == "pulmonary_edema" else 50
        crack_times = rng.uniform(0, duration, n_crackles)
        w = int(0.012 * sr)  # 12 ms burst
        for ct in crack_times:
            idx = int(ct * sr)
            if idx + w < len(audio):
                burst = rng.standard_normal(w).astype(np.float32)
                burst *= np.hanning(w).astype(np.float32) * 0.6
                audio[idx : idx + w] += burst
        if cond == "pulmonary_edema":
            # Also add wheeze
            audio += 0.15 * envelope * np.sin(2 * np.pi * 520 * t)

    if cond == "bronchitis":
        # Low-pitched rhonchi (large airway secretions)
        audio += 0.25 * envelope * np.sin(2 * np.pi * 180 * t)
        audio += 0.12 * envelope * np.sin(2 * np.pi * 260 * t)

    if cond in ("pleural_effusion", "pneumothorax"):
        audio *= 0.15  # severely diminished / absent

    if cond == "pleural_effusion":
        # Pleural friction rub (creaking quality)
        rub_times = rng.uniform(0, duration, 20)
        w = int(0.04 * sr)
        for rt in rub_times:
            idx = int(rt * sr)
            if idx + w < len(audio):
                rub = rng.standard_normal(w).astype(np.float32) * 0.2
                audio[idx : idx + w] += rub

    # Background noise
    audio += (rng.standard_normal(len(t)) * noise).astype(np.float32)

    # Normalise to [-1, 1]
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio /= peak
    return sr, audio


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features(sr: int, audio: np.ndarray) -> np.ndarray:
    """
    Compute the 13-element feature vector from a raw audio array.
    Works purely with numpy / scipy — no librosa required.
    """
    audio = audio.astype(np.float64)

    # 1. RMS energy
    rms = float(np.sqrt(np.mean(audio ** 2)))

    # 2. Zero-crossing rate
    zcr = float(np.mean(np.abs(np.diff(np.sign(audio)))) / 2)

    # 3–6. Band energies via FFT
    N = len(audio)
    fft_mag = np.abs(fft(audio))[:N // 2]
    freqs = fftfreq(N, 1.0 / sr)[:N // 2]
    total_pwr = np.dot(fft_mag, fft_mag) + 1e-12

    def _band(lo, hi):
        m = (freqs >= lo) & (freqs <= hi)
        return float(np.dot(fft_mag[m], fft_mag[m]) / total_pwr)

    e_low = _band(50, 200)
    e_mid = _band(200, 500)
    e_wheeze = _band(400, 900)
    e_high = _band(900, 2000)

    # 7. Spectral centroid (normalised 0–1)
    s_cent = float(np.dot(freqs, fft_mag) / (np.sum(fft_mag) + 1e-12)) / (sr / 2)

    # 8. Spectral rolloff at 85 %
    cumsum = np.cumsum(fft_mag)
    thresh = 0.85 * cumsum[-1]
    idx = int(np.searchsorted(cumsum, thresh))
    s_roll = float(freqs[min(idx, len(freqs) - 1)]) / (sr / 2)

    # 9–10. Frame-level energy variance & kurtosis (crackle detection)
    frame = max(1, int(0.01 * sr))  # 10 ms frames
    n_frames = len(audio) // frame
    fe = np.array([np.mean(audio[i * frame : (i + 1) * frame] ** 2)
                   for i in range(n_frames)])
    e_var = float(np.var(fe))
    mu, sigma = fe.mean(), fe.std()
    e_kurt = float(np.mean(((fe - mu) / (sigma + 1e-12)) ** 4)) if sigma > 0 else 0.0

    # 11. Wheeze periodicity — peak-to-mean in wheeze band
    wm = (freqs >= 400) & (freqs <= 900)
    wband = fft_mag[wm] if wm.any() else np.array([1.0])
    wheeze_p = float(np.max(wband) / (np.mean(wband) + 1e-12))

    # 12. Breath intensity (90th percentile amplitude)
    b_int = float(np.percentile(np.abs(audio), 90))

    # 13. Inspiration / expiration amplitude ratio
    half = len(audio) // 2
    ie = float(np.mean(np.abs(audio[:half])) / (np.mean(np.abs(audio[half:])) + 1e-12))

    return np.array([
        rms, zcr, e_low, e_mid, e_wheeze, e_high,
        s_cent, s_roll, e_var, e_kurt,
        wheeze_p, b_int, ie,
    ], dtype=np.float32)


# ── Fast simulation (for ML training, no waveform) ───────────────────────────

_CONDITION_AUDIO_PARAMS: dict = {
    # (rms, zcr, e_low, e_mid, e_wheeze, e_high, centroid, rolloff,
    #  e_var, e_kurt, wheeze_p, b_int, ie_ratio)
    "normal":           (0.40, 0.05, 0.15, 0.52, 0.06, 0.02, 0.15, 0.20, 0.010, 2.5, 1.8, 0.45, 0.60),
    "pneumonia":        (0.60, 0.10, 0.10, 0.40, 0.08, 0.12, 0.22, 0.30, 0.060, 9.0, 2.1, 0.65, 0.55),
    "asthma":           (0.42, 0.06, 0.08, 0.30, 0.38, 0.05, 0.25, 0.38, 0.015, 3.0, 8.5, 0.46, 0.35),
    "copd":             (0.28, 0.07, 0.10, 0.35, 0.28, 0.07, 0.22, 0.32, 0.018, 3.2, 6.5, 0.30, 0.38),
    "pleural_effusion": (0.12, 0.04, 0.12, 0.48, 0.05, 0.02, 0.14, 0.18, 0.005, 2.2, 1.6, 0.14, 0.62),
    "pneumothorax":     (0.08, 0.03, 0.10, 0.50, 0.04, 0.01, 0.12, 0.16, 0.003, 2.0, 1.5, 0.09, 0.63),
    "bronchitis":       (0.44, 0.06, 0.38, 0.36, 0.15, 0.04, 0.18, 0.24, 0.012, 2.8, 3.0, 0.48, 0.58),
    "pulmonary_edema":  (0.65, 0.12, 0.08, 0.35, 0.22, 0.18, 0.28, 0.36, 0.080, 11.0, 5.5, 0.70, 0.52),
}

_NOISE_SCALES = np.array([0.04, 0.008, 0.02, 0.04, 0.03, 0.015, 0.02, 0.025,
                           0.004, 0.8, 0.8, 0.04, 0.06])


def simulate_features(condition: str, rng=None) -> np.ndarray:
    """
    Return a realistic 13-element audio feature vector without generating
    an actual waveform.  Used for rapid ML training-set synthesis.
    """
    if rng is None:
        rng = np.random.default_rng()
    params = _CONDITION_AUDIO_PARAMS.get(condition, _CONDITION_AUDIO_PARAMS["normal"])
    base = np.array(params, dtype=np.float32)
    noise = (rng.standard_normal(len(base)) * _NOISE_SCALES).astype(np.float32)
    return np.clip(base + noise, 0, None)


# ── Main analyser class ───────────────────────────────────────────────────────

class AudioAnalyzer:
    """High-level interface for respiratory audio analysis."""

    def analyze(self, source=None, condition_hint: str = "normal") -> tuple:
        """
        Analyse audio and return (feature_vector, findings_dict).

        Parameters
        ----------
        source : None | str | tuple(int, ndarray)
            None → simulate a waveform for condition_hint.
            str  → path to a WAV file.
            tuple → (sample_rate, audio_array).
        condition_hint : str
            Only used when source is None (simulation mode).
        """
        if source is None:
            sr, audio = _simulate_waveform(condition_hint)
            features = extract_features(sr, audio)
        elif isinstance(source, str):
            if not _SCIPY_IO:
                raise ImportError("scipy.io.wavfile required for WAV loading.")
            sr, raw = _wavfile.read(source)
            if raw.ndim > 1:
                raw = raw[:, 0]
            audio = raw.astype(np.float32)
            if audio.dtype.kind == 'i':
                audio /= float(np.iinfo(raw.dtype).max)
            features = extract_features(sr, audio)
        else:
            sr, audio = source
            features = extract_features(sr, np.asarray(audio, dtype=np.float32))

        findings = _interpret(features)
        return features, findings

    def generate_waveform(self, condition: str = "normal") -> tuple:
        """Return (sample_rate, waveform) for plotting or playback."""
        return _simulate_waveform(condition)


def _interpret(f: np.ndarray) -> dict:
    """Map feature vector → human-readable clinical findings dict."""
    rms, zcr, e_low, e_mid, e_wheeze, e_high, \
    centroid, rolloff, e_var, e_kurt, wheeze_p, b_int, ie = f

    # Breath sound intensity
    if b_int < 0.12:
        intensity, breath_sounds = "absent", "absent"
    elif b_int < 0.28:
        intensity, breath_sounds = "diminished", "diminished vesicular"
    elif rms > 0.55 and centroid > 0.20:
        intensity, breath_sounds = "increased / harsh", "bronchial"
    else:
        intensity, breath_sounds = "normal", "vesicular"

    # Adventitious sounds
    adv = []
    if e_wheeze > 0.20 and wheeze_p > 4.5:
        adv.append("wheeze")
    if e_high > 0.10 and e_kurt > 6.0:
        adv.append("crackles")
    elif e_high > 0.06 and e_kurt > 4.5:
        adv.append("fine crackles")
    if e_low > 0.30:
        adv.append("rhonchi")
    if e_var > 0.05:
        adv.append("coarse crackles")

    return {
        "breath_sounds": breath_sounds,
        "adventitious": adv if adv else ["none"],
        "intensity": intensity,
        "wheeze_score": float(wheeze_p),
        "crackle_score": float(e_kurt),
        "ie_ratio": float(ie),
    }
