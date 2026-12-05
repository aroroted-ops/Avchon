"""
Shared audio feature extraction for the lung-sound and cough models.

Training (prepare_datasets.py / train_audio_model.py) and inference
(audio_model.py) both import from here, so the spectrograms the models
see in production are computed exactly the way they were during training.
"""

import shutil
import subprocess

import numpy as np

from config import SAMPLE_RATE, AUDIO_DURATION, N_FFTX

HOP_LENGTH = 512
N_MELS = 64                                            # 64 mel bands keep CPU training practical
FMAX = 8000                                            # respiratory/cough energy sits below 8 kHz
WINDOW_SAMPLES = SAMPLE_RATE * AUDIO_DURATION          # 10 s @ 22.05 kHz
WINDOW_HOP_SAMPLES = WINDOW_SAMPLES // 2               # 50 % overlap
N_FRAMES = 1 + WINDOW_SAMPLES // HOP_LENGTH            # 431 frames
TOP_DB = 80.0


def _decode_with_ffmpeg(path, sr):
    """Decode any container ffmpeg understands (webm/ogg/m4a/wav) to mono float32."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sr), "-",
    ]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


def load_audio(path, sr=SAMPLE_RATE):
    """Load an audio file as mono float32 at `sr`."""
    import librosa
    from pathlib import Path

    # Compressed browser/phone formats are decoded with ffmpeg directly, the same
    # way the COUGHVID training clips were, so features match across librosa versions.
    if Path(str(path)).suffix.lower() in (".webm", ".m4a", ".mp4", ".mp3", ".aac") \
            and shutil.which("ffmpeg"):
        return _decode_with_ffmpeg(path, sr)
    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception:
        if shutil.which("ffmpeg") is None:
            raise
        y = _decode_with_ffmpeg(path, sr)
    return y.astype(np.float32)


def resample(y, orig_sr, sr=SAMPLE_RATE):
    import librosa

    if orig_sr == sr:
        return y.astype(np.float32)
    return librosa.resample(y.astype(np.float32), orig_sr=orig_sr, target_sr=sr)


def split_windows(y, max_windows=None):
    """Cut a waveform into fixed 10 s windows (50 % overlap), zero-padding the tail."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) <= WINDOW_SAMPLES:
        return [np.pad(y, (0, WINDOW_SAMPLES - len(y)))]
    windows = []
    for start in range(0, len(y) - WINDOW_SAMPLES + 1, WINDOW_HOP_SAMPLES):
        windows.append(y[start:start + WINDOW_SAMPLES])
    # keep the tail if it holds more than half a window of unseen audio
    tail_start = len(windows) * WINDOW_HOP_SAMPLES
    if len(y) - (tail_start + WINDOW_HOP_SAMPLES) > WINDOW_SAMPLES // 2:
        tail = y[-WINDOW_SAMPLES:]
        windows.append(tail)
    if max_windows:
        windows = windows[:max_windows]
    return windows


def mel_spectrogram(window):
    """10 s window -> (N_MELS, N_FRAMES) log-mel scaled to [0, 1]."""
    import librosa

    mel = librosa.feature.melspectrogram(
        y=window, sr=SAMPLE_RATE, n_fft=N_FFTX, hop_length=HOP_LENGTH, n_mels=N_MELS, fmax=FMAX,
    )
    db = librosa.power_to_db(mel, ref=np.max, top_db=TOP_DB)
    return ((db + TOP_DB) / TOP_DB).astype(np.float32)


def features_from_waveform(y, max_windows=None):
    """Waveform at SAMPLE_RATE -> array (n_windows, N_MELS, N_FRAMES, 1)."""
    specs = [mel_spectrogram(w) for w in split_windows(y, max_windows=max_windows)]
    return np.stack(specs)[..., np.newaxis]


def features_from_file(path, max_windows=None):
    return features_from_waveform(load_audio(path), max_windows=max_windows)
