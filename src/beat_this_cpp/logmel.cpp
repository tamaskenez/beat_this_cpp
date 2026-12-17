#include "logmel.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>

#include <pocketfft_hdronly.h>

namespace beat_this::internal {

namespace {

constexpr int num_bins = fft_size / 2 + 1;

// Slaney mel scale: linear below 1 kHz, logarithmic above (torchaudio's mel_scale="slaney").
constexpr double slaney_f_sp = 200.0 / 3.0;
constexpr double slaney_min_log_hz = 1000.0;
constexpr double slaney_min_log_mel = slaney_min_log_hz / slaney_f_sp;
const double slaney_logstep = std::log(6.4) / 27.0;

double hz_to_mel(double hz) {
  if (hz < slaney_min_log_hz) {
    return hz / slaney_f_sp;
  }
  return slaney_min_log_mel + std::log(hz / slaney_min_log_hz) / slaney_logstep;
}

double mel_to_hz(double mel) {
  if (mel < slaney_min_log_mel) {
    return slaney_f_sp * mel;
  }
  return slaney_min_log_hz * std::exp(slaney_logstep * (mel - slaney_min_log_mel));
}

// torchaudio.functional.melscale_fbanks(513, 30, 11000, 128, 22050, norm=None, mel_scale="slaney")
std::vector<float> make_filterbank() {
  const double m_min = hz_to_mel(mel_f_min);
  const double m_max = hz_to_mel(mel_f_max);
  std::vector<double> f_pts(num_mels + 2);
  for (int i = 0; i < num_mels + 2; ++i) {
    f_pts[i] = mel_to_hz(m_min + (m_max - m_min) * i / (num_mels + 1));
  }
  // FFT bin frequencies: linspace(0, sample_rate // 2, num_bins), as torchaudio does.
  const double nyquist = std::floor(model_sample_rate / 2);
  std::vector<float> fb(static_cast<size_t>(num_bins) * num_mels);
  for (int k = 0; k < num_bins; ++k) {
    const double f = nyquist * k / (num_bins - 1);
    for (int m = 0; m < num_mels; ++m) {
      const double down = (f - f_pts[m]) / (f_pts[m + 1] - f_pts[m]);
      const double up = (f_pts[m + 2] - f) / (f_pts[m + 2] - f_pts[m + 1]);
      fb[static_cast<size_t>(k) * num_mels + m] = static_cast<float>(std::max(0.0, std::min(down, up)));
    }
  }
  return fb;
}

// Index into the signal padded by reflection (numpy/torch "reflect": the edge sample is not
// repeated). Folds repeatedly, so it also works for signals shorter than the padding, where
// torch.stft would fail.
int64_t reflect_index(int64_t i, int64_t n) {
  if (n == 1) {
    return 0;
  }
  while (i < 0 || i >= n) {
    i = i < 0 ? -i : 2 * (n - 1) - i;
  }
  return i;
}

}  // namespace

LogMelSpectrogram::LogMelSpectrogram() : window_(fft_size), filterbank_(make_filterbank()) {
  // Periodic Hann window (torch.hann_window default).
  for (int i = 0; i < fft_size; ++i) {
    window_[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / fft_size));
  }
}

Spectrogram LogMelSpectrogram::compute(const std::vector<float>& signal) const {
  Spectrogram spect;
  const auto n = static_cast<int64_t>(signal.size());
  if (n == 0) {
    return spect;
  }
  spect.num_frames = 1 + n / hop_length;
  spect.data.resize(static_cast<size_t>(spect.num_frames) * num_mels);

  // FFT a block of frames per pocketfft call.
  constexpr int64_t block = 64;
  std::vector<float> frames(static_cast<size_t>(block) * fft_size);
  std::vector<std::complex<float>> bins(static_cast<size_t>(block) * num_bins);
  const float scale = 1.0f / std::sqrt(static_cast<float>(fft_size));  // normalized="frame_length"
  constexpr int64_t pad = fft_size / 2;

  for (int64_t first = 0; first < spect.num_frames; first += block) {
    const int64_t count = std::min(block, spect.num_frames - first);
    for (int64_t j = 0; j < count; ++j) {
      const int64_t start = (first + j) * hop_length - pad;
      float* frame = frames.data() + j * fft_size;
      for (int64_t k = 0; k < fft_size; ++k) {
        const int64_t i = start + k;
        const float x = (i >= 0 && i < n) ? signal[i] : signal[reflect_index(i, n)];
        frame[k] = x * window_[k];
      }
    }
    const pocketfft::shape_t shape{static_cast<size_t>(count), static_cast<size_t>(fft_size)};
    const pocketfft::stride_t stride_in{static_cast<ptrdiff_t>(fft_size * sizeof(float)), sizeof(float)};
    const pocketfft::stride_t stride_out{static_cast<ptrdiff_t>(num_bins * sizeof(std::complex<float>)),
                                         sizeof(std::complex<float>)};
    pocketfft::r2c(shape, stride_in, stride_out, /*axis=*/1, pocketfft::FORWARD, frames.data(),
                   bins.data(), scale);

    for (int64_t j = 0; j < count; ++j) {
      const std::complex<float>* b = bins.data() + j * num_bins;
      float* out = spect.data.data() + (first + j) * num_mels;
      double mel[num_mels] = {};
      for (int k = 0; k < num_bins; ++k) {
        const double magnitude = std::abs(b[k]);
        const float* fb_row = filterbank_.data() + static_cast<size_t>(k) * num_mels;
        for (int m = 0; m < num_mels; ++m) {
          mel[m] += magnitude * fb_row[m];
        }
      }
      for (int m = 0; m < num_mels; ++m) {
        out[m] = std::log1p(log_multiplier * static_cast<float>(mel[m]));
      }
    }
  }
  return spect;
}

}  // namespace beat_this::internal
