#include "resample.h"

#include <algorithm>
#include <climits>
#include <stdexcept>

#include <CDSPResampler.h>

namespace beat_this::internal {

std::vector<float> downmix_to_mono(const float* interleaved, size_t num_frames, int num_channels) {
  if (num_channels < 1) {
    throw std::invalid_argument("num_channels must be at least 1");
  }
  std::vector<float> mono(num_frames);
  if (num_channels == 1) {
    std::copy(interleaved, interleaved + num_frames, mono.begin());
    return mono;
  }
  for (size_t i = 0; i < num_frames; ++i) {
    const float* frame = interleaved + i * static_cast<size_t>(num_channels);
    double sum = 0.0;
    for (int c = 0; c < num_channels; ++c) {
      sum += frame[c];
    }
    mono[i] = static_cast<float>(sum / num_channels);
  }
  return mono;
}

std::vector<float> resample(std::vector<float> mono, double in_rate, double out_rate) {
  if (!(in_rate > 0.0) || !(out_rate > 0.0)) {
    throw std::invalid_argument("sample rates must be positive");
  }
  if (in_rate == out_rate || mono.empty()) {
    return mono;
  }
  // Same output length as python-soxr.
  const auto out_len = static_cast<size_t>(static_cast<double>(mono.size()) * out_rate / in_rate + 0.5);
  if (mono.size() > INT_MAX || out_len > INT_MAX) {  // r8brain counts samples in int
    throw std::invalid_argument("the audio is too long");
  }
  // soxr HQ (20-bit precision) has its passband to 91.3% of the Nyquist frequency and its stopband
  // from it. These parameters match its response best: chosen by comparing the outputs of the two
  // at several input rates (16 to 96 kHz) on music, also through the whole pipeline.
  constexpr double transition_band_percent = 4.95;
  constexpr double stopband_attenuation_db = 130.0;
  constexpr int block_size = 1 << 14;
  r8b::CDSPResampler resampler(in_rate, out_rate, block_size, transition_band_percent,
                               stopband_attenuation_db, r8b::fprLinearPhase);
  std::vector<float> out(out_len);
  // One-shot mode: the latency of the filter is removed, and the input is followed by zeros.
  resampler.oneshot(mono.data(), static_cast<int>(mono.size()), out.data(), static_cast<int>(out.size()));
  return out;
}

}  // namespace beat_this::internal
