#pragma once

#include <cstdint>
#include <vector>

namespace beat_this::internal {

struct Beats {
  std::vector<double> beats;      // seconds
  std::vector<double> downbeats;  // seconds, each one also in beats, unless beats is empty
};

// Port of beat_this.model.postprocessor.Postprocessor(type="minimal"):
//   - a frame is a peak if its logit is the maximum within +-3 frames (+-70 ms) and above 0
//     (probability 0.5),
//   - runs of adjacent peak frames are replaced by their mean (deduplicate_peaks, width 1),
//   - frames are converted to seconds (50 fps),
//   - each downbeat is moved to the nearest beat, then duplicate downbeats are removed; if there
//     are no beats, the downbeats are left as they are.
Beats postprocess_minimal(const std::vector<float>& beat_logits, const std::vector<float>& downbeat_logits);

// Exposed for tests.
std::vector<int64_t> pick_peaks(const std::vector<float>& logits);
std::vector<double> deduplicate_peaks(const std::vector<int64_t>& peaks, int64_t width = 1);

}  // namespace beat_this::internal
