"""
Cough segmentation: keep only the cough bursts in a recording.

Crowdsourced cough clips are mostly silence, speech or background noise with
a few short coughs. Energy-envelope hysteresis (in the spirit of the
COUGHVID authors' segment_cough) finds the bursts, which are then joined
with short gaps so the classifier sees coughs rather than room noise.
"""

import numpy as np


def segment_coughs(y, sr, frame_ms=25, hop_ms=10, min_cough_s=0.1, pad_s=0.15,
                   merge_gap_s=0.15, gap_s=0.1):
    """Return (cough_audio, segments[(start_s, end_s)]). Falls back to the input if nothing is found."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) < sr * 0.2 or not np.any(y):
        return y, []
    frame, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    n = 1 + max(0, (len(y) - frame) // hop)
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(y[idx] ** 2, axis=1) + 1e-12)
    rms = np.convolve(rms, np.ones(5) / 5, mode="same")
    noise = np.percentile(rms, 20)
    high = max(noise * 4, 0.15 * rms.max())
    low = max(noise * 2, 0.5 * high)

    segs, active, start = [], False, 0
    for i, v in enumerate(rms):
        if not active and v > high:
            active, start = True, i
            while start > 0 and rms[start - 1] > low:
                start -= 1
        elif active and v < low:
            active = False
            segs.append([start, i])
    if active:
        segs.append([start, n - 1])

    to_s = lambda f: f * hop / sr
    segs = [[to_s(a), to_s(b) + frame / sr] for a, b in segs]
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < merge_gap_s:
            merged[-1][1] = s[1]
        else:
            merged.append(s)
    merged = [s for s in merged if s[1] - s[0] >= min_cough_s]
    if not merged:
        return y, []

    gap = np.zeros(int(sr * gap_s), dtype=np.float32)
    parts, out_segs = [], []
    for a, b in merged:
        a, b = max(0.0, a - pad_s), min(len(y) / sr, b + pad_s)
        parts += [y[int(a * sr):int(b * sr)], gap]
        out_segs.append((round(a, 3), round(b, 3)))
    return np.concatenate(parts[:-1]), out_segs
