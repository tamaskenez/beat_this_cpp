"""
Pure-torch replica of beat_this.preprocessing.LogMelSpect, without torchaudio.

torchaudio stopped at 2.11 and is no longer released for current torch versions,
so this reimplements torchaudio.transforms.MelSpectrogram with the exact settings
Beat This! uses. It also serves as the reference for the C++ port:

  - waveform: mono float32 at 22050 Hz
  - STFT: n_fft=1024, hop=441 (50 fps), periodic Hann window of length 1024,
    center=True with reflect padding (n_fft // 2 on each side), onesided
  - normalized="frame_length": divide the complex STFT by sqrt(n_fft) = 32
    (that is torch.stft(normalized=True); NOT the window norm, which is "window")
  - power=1: magnitude
  - mel filterbank: 128 bands, 30..11000 Hz, Slaney mel scale, no area normalization
    (torchaudio's norm=None), frequencies of the FFT bins are linspace(0, sr // 2, 513)
  - output: log1p(1000 * mel), shape (frames, 128)

check_logmel.py verifies it against torchaudio.
"""

import math

import torch

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 441
F_MIN = 30.0
F_MAX = 11000.0
N_MELS = 128
LOG_MULTIPLIER = 1000.0


def _hz_to_mel_slaney(freq: float) -> float:
    f_sp = 200.0 / 3
    mels = freq / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    if freq >= min_log_hz:
        mels = min_log_mel + math.log(freq / min_log_hz) / logstep
    return mels


def _mel_to_hz_slaney(mels: torch.Tensor) -> torch.Tensor:
    f_sp = 200.0 / 3
    freqs = f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    log_t = mels >= min_log_mel
    freqs[log_t] = min_log_hz * torch.exp(logstep * (mels[log_t] - min_log_mel))
    return freqs


def mel_filterbank(
    n_freqs: int = N_FFT // 2 + 1,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
    n_mels: int = N_MELS,
    sample_rate: int = SAMPLE_RATE,
) -> torch.Tensor:
    """Returns the (n_freqs, n_mels) filterbank, same as torchaudio.functional.melscale_fbanks(
    ..., norm=None, mel_scale="slaney")."""
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    m_pts = torch.linspace(_hz_to_mel_slaney(f_min), _hz_to_mel_slaney(f_max), n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    return torch.clamp(torch.min(down_slopes, up_slopes), min=0.0)


class LogMelSpect(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.register_buffer("fb", mel_filterbank(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: 1D float32 waveform at 22050 Hz. Returns (frames, 128)."""
        spec = torch.stft(
            x,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            win_length=N_FFT,
            window=self.window,
            center=True,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
        spec = spec / math.sqrt(N_FFT)
        mag = spec.abs()  # (513, frames)
        mel = torch.matmul(mag.T, self.fb)  # (frames, 128)
        return torch.log1p(LOG_MULTIPLIER * mel)
