#include "logmel.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <gtest/gtest.h>

#include "test_data.h"

using namespace beat_this::internal;
namespace bt = beat_this::test;

TEST(LogMel, FrameCount) {
  const LogMelSpectrogram logmel;
  EXPECT_EQ(logmel.compute({}).num_frames, 0);
  // 1 + num_samples / 441, frames centered on multiples of 441 samples
  for (size_t n : {1u, 100u, 440u, 441u, 513u, 22050u}) {
    const Spectrogram s = logmel.compute(std::vector<float>(n, 0.25f));
    EXPECT_EQ(s.num_frames, static_cast<int64_t>(1 + n / 441)) << n;
    EXPECT_EQ(s.data.size(), static_cast<size_t>(s.num_frames) * num_mels);
    EXPECT_TRUE(std::ranges::all_of(s.data, [](float x) { return std::isfinite(x) && x >= 0.0f; }));
  }
}

TEST(LogMel, SilenceIsZero) {
  const Spectrogram s = LogMelSpectrogram().compute(std::vector<float>(5000, 0.0f));
  EXPECT_TRUE(std::ranges::all_of(s.data, [](float x) { return x == 0.0f; }));
}

TEST(LogMel, MatchesPython) {
  const auto signal_path = bt::export_dir() / "signal_22050.npy";
  BEAT_THIS_SKIP_IF_MISSING(signal_path);
  const bt::NpyArray signal = bt::load_npy_f32(signal_path);
  const bt::NpyArray expected = bt::load_npy_f32(bt::export_dir() / "spect.npy");

  const Spectrogram s = LogMelSpectrogram().compute(signal.data);
  ASSERT_EQ(expected.shape, (std::vector<int64_t>{s.num_frames, num_mels}));
  float max_diff = 0.0f;
  for (size_t i = 0; i < s.data.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(s.data[i] - expected.data[i]));
  }
  std::printf("log-mel spectrogram: max abs diff vs Python %.2e (values up to %.2f)\n", max_diff,
              *std::ranges::max_element(expected.data));
  EXPECT_LT(max_diff, 1e-3f);
}
