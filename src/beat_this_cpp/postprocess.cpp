#include "postprocess.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "constants.h"

namespace beat_this::internal {

std::vector<int64_t> pick_peaks(const std::vector<float>& logits) {
  // F.max_pool1d(x, kernel_size=7, stride=1, padding=3): the window is clipped at the ends.
  constexpr int64_t radius = 3;
  const auto n = static_cast<int64_t>(logits.size());
  std::vector<int64_t> peaks;
  for (int64_t t = 0; t < n; ++t) {
    const float x = logits[t];
    if (!(x > 0.0f)) {
      continue;
    }
    const auto lo = logits.begin() + std::max<int64_t>(0, t - radius);
    const auto hi = logits.begin() + std::min(n, t + radius + 1);
    if (x == *std::max_element(lo, hi)) {
      peaks.push_back(t);
    }
  }
  return peaks;
}

std::vector<double> deduplicate_peaks(const std::vector<int64_t>& peaks, int64_t width) {
  // Same arithmetic as the Python: a running mean that the next peak is compared to.
  std::vector<double> result;
  if (peaks.empty()) {
    return result;
  }
  double p = static_cast<double>(peaks[0]);
  int64_t c = 1;
  for (size_t i = 1; i < peaks.size(); ++i) {
    const auto p2 = static_cast<double>(peaks[i]);
    if (p2 - p <= static_cast<double>(width)) {
      c += 1;
      p += (p2 - p) / static_cast<double>(c);
    } else {
      result.push_back(p);
      p = p2;
      c = 1;
    }
  }
  result.push_back(p);
  return result;
}

Beats postprocess_minimal(const std::vector<float>& beat_logits, const std::vector<float>& downbeat_logits) {
  Beats out;
  out.beats = deduplicate_peaks(pick_peaks(beat_logits));
  out.downbeats = deduplicate_peaks(pick_peaks(downbeat_logits));
  for (double& t : out.beats) {
    t /= frames_per_second;
  }
  for (double& t : out.downbeats) {
    t /= frames_per_second;
  }
  if (!out.beats.empty()) {
    for (double& d : out.downbeats) {
      // np.argmin: the first of equally near beats
      size_t best = 0;
      for (size_t i = 1; i < out.beats.size(); ++i) {
        if (std::abs(out.beats[i] - d) < std::abs(out.beats[best] - d)) {
          best = i;
        }
      }
      d = out.beats[best];
    }
  }
  // np.unique
  std::ranges::sort(out.downbeats);
  out.downbeats.erase(std::ranges::unique(out.downbeats).begin(), out.downbeats.end());
  return out;
}

}  // namespace beat_this::internal
