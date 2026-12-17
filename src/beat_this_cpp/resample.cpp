#include "resample.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <soxr.h>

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
  std::vector<float> out(out_len);
  const soxr_io_spec_t io_spec = soxr_io_spec(SOXR_FLOAT32_I, SOXR_FLOAT32_I);
  const soxr_quality_spec_t quality_spec = soxr_quality_spec(SOXR_HQ, 0);
  size_t out_done = 0;
  const soxr_error_t error = soxr_oneshot(in_rate, out_rate, 1, mono.data(), mono.size(), nullptr,
                                          out.data(), out.size(), &out_done, &io_spec,
                                          &quality_spec, nullptr);
  if (error) {
    throw std::runtime_error(std::string("soxr: ") + error);
  }
  out.resize(out_done);
  return out;
}

}  // namespace beat_this::internal
