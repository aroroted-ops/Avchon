"""
PANNs (Kong et al., 2020) pretrained audio CNNs used as frozen feature extractors.

Weights: Zenodo 10.5281/zenodo.3987831 (CC BY 4.0), trained on AudioSet
(2M YouTube clips, 527 sound classes incl. breathing, cough, wheeze).
We only use the network up to its pooled embedding; a small linear head on
top is trained on the respiratory datasets (see train_audio_model.py).

The STFT and log-mel front end is re-implemented with torch.stft and the
mel filterbank stored in the checkpoint, so no torchlibrosa dependency.
"""

from pathlib import Path

import numpy as np

PANNS_CONFIGS = {
    # name: (file, sample_rate, n_fft, hop, n_blocks, embedding size)
    "cnn14_16k": ("Cnn14_16k_mAP=0.438.pth", 16000, 512, 160, 6, 2048),
    "cnn10": ("Cnn10_mAP=0.380.pth", 32000, 1024, 320, 4, 512),
}
PANNS_URL = "https://zenodo.org/records/3987831/files/{}?download=1"


def _build(n_blocks):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class ConvBlock(nn.Module):
        def __init__(self, cin, cout):
            super().__init__()
            self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
            self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(cout)
            self.bn2 = nn.BatchNorm2d(cout)

        def forward(self, x, pool):
            x = F.relu_(self.bn1(self.conv1(x)))
            x = F.relu_(self.bn2(self.conv2(x)))
            return F.avg_pool2d(x, pool) if pool != (1, 1) else x

    class PannsEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            chans = [1, 64, 128, 256, 512, 1024, 2048][: n_blocks + 1]
            self.bn0 = nn.BatchNorm2d(64)
            for i in range(n_blocks):
                setattr(self, f"conv_block{i + 1}", ConvBlock(chans[i], chans[i + 1]))
            self.n_blocks = n_blocks

        def frames(self, logmel):                       # (batch, time, mel)
            x = logmel.unsqueeze(1).transpose(1, 3)     # (b, mel, time, 1)
            x = self.bn0(x).transpose(1, 3)             # (b, 1, time, mel)
            for i in range(self.n_blocks):
                last = i == self.n_blocks - 1 and self.n_blocks == 6
                x = getattr(self, f"conv_block{i + 1}")(x, (1, 1) if last else (2, 2))
            return x.mean(dim=3)                        # (b, C, T): one vector per ~0.32 s

        def forward(self, logmel):
            x = self.frames(logmel)
            return x.max(dim=2).values + x.mean(dim=2)  # pooled over time -> (b, C)

    return PannsEmbedder()


def load_checkpoint_state(path):
    """Load a PANNs .pth with torch's restricted (weights_only) unpickler."""
    import torch
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # numpy < 2
        from numpy.core.multiarray import _reconstruct
    safe = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
            (np.ndarray, "numpy.ndarray"), (np.dtype, "numpy.dtype")]
    safe += [type(np.dtype(t)) for t in ("float64", "float32", "int64", "int32")]
    if hasattr(torch.serialization, "safe_globals"):
        with torch.serialization.safe_globals(safe):
            ck = torch.load(path, map_location="cpu", weights_only=True)
    else:  # torch < 2.4: plain load of the official checkpoint
        ck = torch.load(path, map_location="cpu")
    return ck["model"] if "model" in ck else ck


class PannsFeatureExtractor:
    """Waveform (any sr) -> fixed-size pretrained embedding per clip."""

    def __init__(self, name="cnn14_16k", weights_dir=None):
        import torch

        file, self.sr, self.n_fft, self.hop, n_blocks, self.dim = PANNS_CONFIGS[name]
        self.name = name
        weights_dir = Path(weights_dir) if weights_dir else Path(__file__).parent / "weights" / "panns"
        path = weights_dir / file
        if not path.exists():
            raise FileNotFoundError(
                f"PANNs weights not found at {path}. Download {PANNS_URL.format(file)} "
                f"or run: python prepare_datasets.py --download-panns")
        state = load_checkpoint_state(path)
        self.melW = state["logmel_extractor.melW"].float()            # (n_fft/2+1, 64)
        self.model = _build(n_blocks)
        own = {k: v for k, v in state.items() if k.split(".")[0] in
               {"bn0"} | {f"conv_block{i + 1}" for i in range(n_blocks)}}
        missing, unexpected = self.model.load_state_dict(own, strict=False)
        if missing:
            raise RuntimeError(f"PANNs weights missing keys: {missing[:5]}")
        self.model.eval()
        self.window = torch.hann_window(self.n_fft, periodic=True)
        torch.set_grad_enabled(False)

    def logmel(self, wave):
        import torch
        x = torch.as_tensor(np.asarray(wave, dtype=np.float32))
        if x.ndim == 1:
            x = x.unsqueeze(0)
        spec = torch.stft(x, self.n_fft, self.hop, window=self.window, center=True,
                          pad_mode="reflect", return_complex=True).abs() ** 2  # (b, f, t)
        mel = torch.matmul(spec.transpose(1, 2), self.melW)                    # (b, t, 64)
        return 10.0 * torch.log10(torch.clamp(mel, min=1e-10))

    @property
    def frame_seconds(self):
        """Duration covered by one frame vector (time axis is downsampled 32x)."""
        return self.hop * 32 / self.sr

    def embed_with_frames(self, wave):
        """One clip -> (pooled embedding (C,), frame vectors (T, C))."""
        import torch
        with torch.inference_mode():
            f = self.model.frames(self.logmel(wave))[0]          # (C, T)
            pooled = f.max(dim=1).values + f.mean(dim=1)
        return pooled.numpy(), f.T.numpy()

    def embed(self, waves, batch_size=8):
        """waves: list of 1-D arrays at self.sr (equal length within a batch)."""
        import torch
        out = []
        for i in range(0, len(waves), batch_size):
            batch = np.stack(waves[i:i + batch_size]).astype(np.float32)
            with torch.inference_mode():
                out.append(self.model(self.logmel(batch)).numpy())
        return np.concatenate(out) if out else np.zeros((0, self.dim), np.float32)
