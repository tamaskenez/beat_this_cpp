#include "postprocess.h"

#include <cmath>

#include <gtest/gtest.h>

#include "test_data.h"

using namespace beat_this::internal;
namespace bt = beat_this::test;

TEST(Postprocess, DeduplicatePeaks) {
  EXPECT_TRUE(deduplicate_peaks({}).empty());
  EXPECT_EQ(deduplicate_peaks({5, 7, 20}), (std::vector<double>{5, 7, 20}));
  EXPECT_EQ(deduplicate_peaks({10, 11}), (std::vector<double>{10.5}));
  // The next peak is compared to the running mean: 12 - 10.5 > 1 starts a new group.
  EXPECT_EQ(deduplicate_peaks({10, 11, 12}), (std::vector<double>{10.5, 12}));
}

TEST(Postprocess, PickPeaks) {
  // Maximum within +-3 frames and above 0; equal neighbors are both peaks.
  const std::vector<float> x{-1, 2, 1, 0, 0, 0, 0, 3, 3, -1, -2, -5, -1, -1, -1, -1, 0.5f};
  EXPECT_EQ(pick_peaks(x), (std::vector<int64_t>{1, 7, 8, 16}));
}

TEST(Postprocess, DownbeatsSnapToBeats) {
  std::vector<float> beat(200, -5.0f), downbeat(200, -5.0f);
  beat[10] = beat[60] = beat[110] = 2.0f;
  downbeat[12] = downbeat[58] = 1.0f;  // both nearest to a beat, two different ones
  downbeat[108] = downbeat[109] = 1.0f;  // a pair: 108.5, snaps to 110
  const Beats b = postprocess_minimal(beat, downbeat);
  EXPECT_EQ(b.beats, (std::vector<double>{0.2, 1.2, 2.2}));
  EXPECT_EQ(b.downbeats, (std::vector<double>{0.2, 1.2, 2.2}));
}

TEST(Postprocess, DownbeatsWithoutBeatsAreKept) {
  // Documented in beat_this.h: with no beats, downbeats are returned as detected (like Python).
  std::vector<float> beat(200, -5.0f), downbeat(200, -5.0f);
  downbeat[50] = 1.0f;
  const Beats b = postprocess_minimal(beat, downbeat);
  EXPECT_TRUE(b.beats.empty());
  EXPECT_EQ(b.downbeats, (std::vector<double>{1.0}));
}

class PostprocessFile : public testing::TestWithParam<std::string> {};

TEST_P(PostprocessFile, MatchesPython) {
  const auto logits_path = bt::export_dir() / (GetParam() + "_beat_logits.npy");
  BEAT_THIS_SKIP_IF_MISSING(logits_path);
  const auto beat = bt::load_npy_f32(logits_path).data;
  const auto downbeat = bt::load_npy_f32(bt::export_dir() / (GetParam() + "_downbeat_logits.npy")).data;
  const auto expected_beats = bt::load_txt(bt::export_dir() / (GetParam() + "_beats.txt"));
  const auto expected_downbeats = bt::load_txt(bt::export_dir() / (GetParam() + "_downbeats.txt"));

  const Beats b = postprocess_minimal(beat, downbeat);
  ASSERT_EQ(b.beats.size(), expected_beats.size());
  ASSERT_EQ(b.downbeats.size(), expected_downbeats.size());
  for (size_t i = 0; i < b.beats.size(); ++i) {
    EXPECT_NEAR(b.beats[i], expected_beats[i], 1e-6) << i;
  }
  for (size_t i = 0; i < b.downbeats.size(); ++i) {
    EXPECT_NEAR(b.downbeats[i], expected_downbeats[i], 1e-6) << i;
  }
}

INSTANTIATE_TEST_SUITE_P(Logits, PostprocessFile, testing::Values("small0", "final0"));
