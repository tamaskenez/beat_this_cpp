#include "resample.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <gtest/gtest.h>

#include "test_data.h"

using namespace beat_this::internal;
namespace bt = beat_this::test;

TEST(Resample, DownmixAveragesChannels) {
  const std::vector<float> stereo{1.0f, 3.0f, -1.0f, 0.0f};
  EXPECT_EQ(downmix_to_mono(stereo.data(), 2, 2), (std::vector<float>{2.0f, -0.5f}));
  EXPECT_EQ(downmix_to_mono(stereo.data(), 4, 1), stereo);
  EXPECT_THROW(downmix_to_mono(stereo.data(), 1, 0), std::invalid_argument);
}

TEST(Resample, OutputLengthLikePythonSoxr) {
  // python-soxr: round(n * out_rate / in_rate), halves rounded up
  EXPECT_EQ(resample(std::vector<float>(44101, 0.1f), 44100, 22050).size(), 22051u);
  EXPECT_EQ(resample(std::vector<float>(44099, 0.1f), 44100, 22050).size(), 22050u);
  EXPECT_EQ(resample(std::vector<float>(3, 0.1f), 44100, 22050).size(), 2u);
  EXPECT_EQ(resample(std::vector<float>(1000, 0.1f), 48000, 22050).size(), 459u);
  EXPECT_EQ(resample(std::vector<float>(1000, 0.1f), 22050, 22050).size(), 1000u);
  EXPECT_TRUE(resample({}, 44100, 22050).empty());
  EXPECT_THROW(resample({1.0f}, 0, 22050), std::invalid_argument);
}

TEST(Resample, MatchesPython) {
  const auto audio_path = bt::export_dir() / "audio.npy";
  BEAT_THIS_SKIP_IF_MISSING(audio_path);
  const bt::NpyArray audio = bt::load_npy_f32(audio_path);
  const double sample_rate = bt::load_txt(bt::export_dir() / "audio_sample_rate.txt").at(0);
  const bt::NpyArray expected = bt::load_npy_f32(bt::export_dir() / "signal_22050.npy");
  ASSERT_EQ(audio.shape.size(), 2u);

  const auto mono = downmix_to_mono(audio.data.data(), audio.shape[0], static_cast<int>(audio.shape[1]));
  const auto signal = resample(mono, sample_rate, 22050);
  ASSERT_EQ(signal.size(), expected.data.size());
  float max_diff = 0.0f;
  for (size_t i = 0; i < signal.size(); ++i) {
    max_diff = std::max(max_diff, std::abs(signal[i] - expected.data[i]));
  }
  std::printf("resampled signal: max abs diff vs Python %.2e\n", max_diff);
  // python-soxr gets float64 input and soxr's HQ setting is accurate to ~20 bits.
  EXPECT_LT(max_diff, 1e-4f);
}
