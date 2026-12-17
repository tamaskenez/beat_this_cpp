"""
Checks python/logmel.py against the original torchaudio-based LogMelSpect settings.

Needs an environment with torch + torchaudio <= 2.11 (torchaudio is not released for
newer torch). It does not need beat_this or executorch, e.g.:

    python3 -m venv /tmp/ta_venv
    /tmp/ta_venv/bin/pip install "torch==2.11.*" "torchaudio==2.11.*" numpy \
        --index-url https://download.pytorch.org/whl/cpu
    /tmp/ta_venv/bin/python python/check_logmel.py [signal_22050.npy]

The optional .npy is a mono 22050 Hz float32 signal (export_executorch.py writes one).
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).parent))
import logmel  # noqa: E402


def reference(x: torch.Tensor) -> torch.Tensor:
    # identical to beat_this.preprocessing.LogMelSpect
    t = torchaudio.transforms.MelSpectrogram(
        sample_rate=22050,
        n_fft=1024,
        hop_length=441,
        f_min=30,
        f_max=11000,
        n_mels=128,
        mel_scale="slaney",
        normalized="frame_length",
        power=1,
    )
    return torch.log1p(1000 * t(x).T)


def main():
    signals = {}
    g = torch.Generator().manual_seed(0)
    n = 22050 * 20
    tt = torch.arange(n) / 22050
    signals["noise+chirp"] = (
        0.1 * torch.randn(n, generator=g) + 0.5 * torch.sin(2 * torch.pi * (50 + 200 * tt) * tt)
    ).float()
    signals["short (3000 samples)"] = signals["noise+chirp"][:3000].clone()
    if len(sys.argv) > 1:
        signals[sys.argv[1]] = torch.from_numpy(np.load(sys.argv[1]).astype(np.float32))

    fb_diff = (
        logmel.mel_filterbank()
        - torchaudio.functional.melscale_fbanks(513, 30, 11000, 128, 22050, None, "slaney")
    ).abs().max().item()
    print(f"filterbank max abs diff: {fb_diff:.3g}")

    mine = logmel.LogMelSpect()
    ok = fb_diff < 1e-6
    for name, x in signals.items():
        a, b = mine(x), reference(x)
        assert a.shape == b.shape, (a.shape, b.shape)
        d = (a - b).abs().max().item()
        print(f"{name}: shape {tuple(a.shape)}, max abs diff {d:.3g} (values up to {b.max():.2f})")
        ok &= d < 1e-3
    print("OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
