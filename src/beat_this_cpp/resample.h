#pragma once

#include <cstddef>
#include <vector>

namespace beat_this::internal {

// Averages the channels of interleaved audio (num_frames * num_channels samples).
std::vector<float> downmix_to_mono(const float* interleaved, size_t num_frames, int num_channels);

// Resamples mono audio with libsoxr's high quality setting, like python-soxr's
// soxr.resample(x, in_rate, out_rate) (quality "HQ"). The output has
// round(size * out_rate / in_rate) samples, rounding halves up. Returns the input unchanged if
// the rates are equal. Throws std::runtime_error on failure.
std::vector<float> resample(std::vector<float> mono, double in_rate, double out_rate);

}  // namespace beat_this::internal
