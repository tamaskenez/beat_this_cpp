#pragma once

#include <cstddef>
#include <vector>

namespace beat_this::internal {

// Averages the channels of interleaved audio (num_frames * num_channels samples).
std::vector<float> downmix_to_mono(const float* interleaved, size_t num_frames, int num_channels);

// Resamples mono audio like python-soxr's soxr.resample(x, in_rate, out_rate) (quality "HQ"),
// which the Python implementation of Beat This! uses, with r8brain-free-src (MIT; libsoxr is LGPL).
// Its linear-phase filter is set up to match soxr HQ's response: the output differs from soxr's by
// about 1e-5 RMS, a tenth of what soxr's own VHQ setting differs by. The output has
// round(size * out_rate / in_rate) samples, rounding halves up, like python-soxr. Returns the input
// unchanged if the rates are equal.
std::vector<float> resample(std::vector<float> mono, double in_rate, double out_rate);

}  // namespace beat_this::internal
