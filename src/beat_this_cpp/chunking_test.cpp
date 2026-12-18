#include "chunking.h"

#include <gtest/gtest.h>

#include "test_data.h"

using namespace beat_this::internal;
namespace bt = beat_this::test;

TEST(Chunking, StartsLikePython) {
  // From beat_this.inference.split_piece(torch.zeros(n, 128), 1500, 6, True).
  const std::vector<std::pair<int64_t, std::vector<int64_t>>> cases{
      {1, {-6}},
      {12, {-6}},
      {100, {-6}},
      {1488, {-6}},
      {1489, {-6, -5}},
      {1494, {-6, 0}},
      {1500, {-6, 6}},
      {1501, {-6, 7}},
      {2976, {-6, 1482}},
      {2977, {-6, 1482, 1483}},
      {3000, {-6, 1482, 1506}},
      {7786, {-6, 1482, 2970, 4458, 5946, 6292}},
  };
  for (const auto& [n, starts] : cases) {
    EXPECT_EQ(chunk_starts(n), starts) << "num_frames " << n;
  }
  EXPECT_TRUE(chunk_starts(0).empty());
}

TEST(Chunking, StartsMatchPythonFile) {
  const auto spect_path = bt::export_dir() / "spect.npy";
  BEAT_THIS_SKIP_IF_MISSING(spect_path);
  std::vector<int64_t> expected;
  for (double s : bt::load_txt(bt::export_dir() / "chunk_starts.txt")) {
    expected.push_back(static_cast<int64_t>(s));
  }
  EXPECT_EQ(chunk_starts(bt::load_npy_f32(spect_path).shape.at(0)), expected);
}

Spectrogram ramp_spectrogram(int64_t num_frames) {
  // frame i is all (i + 1), so padding (zeros) is recognizable
  Spectrogram s;
  s.num_frames = num_frames;
  for (int64_t i = 0; i < num_frames; ++i) {
    s.data.insert(s.data.end(), num_mels, static_cast<float>(i + 1));
  }
  return s;
}

TEST(Chunking, ExtractPadsLikePython) {
  // Short piece: 6 + 100 + 6 frames.
  const Spectrogram s = ramp_spectrogram(100);
  const Chunk c = extract_chunk(s, -6);
  ASSERT_EQ(c.num_frames, 112);
  EXPECT_EQ(c.data[0], 0.0f);
  EXPECT_EQ(c.data[6 * num_mels], 1.0f);
  EXPECT_EQ(c.data[105 * num_mels], 100.0f);
  EXPECT_EQ(c.data[106 * num_mels], 0.0f);

  // A chunk in the middle has no padding. The last one starts at num_frames - 1494, so it ends
  // with the last frame followed by 6 frames of padding, like the first chunk starts.
  const Spectrogram long_s = ramp_spectrogram(3000);
  const Chunk mid = extract_chunk(long_s, 1482);
  ASSERT_EQ(mid.num_frames, 1500);
  EXPECT_EQ(mid.data[0], 1483.0f);
  const Chunk last = extract_chunk(long_s, 1506);
  ASSERT_EQ(last.num_frames, 1500);
  EXPECT_EQ(last.data[1493 * num_mels], 3000.0f);
  EXPECT_EQ(last.data[1494 * num_mels], 0.0f);
  EXPECT_EQ(last.data.back(), 0.0f);
}

TEST(Chunking, FirstChunkMatchesPython) {
  const auto spect_path = bt::export_dir() / "spect.npy";
  const auto chunk_path = bt::export_dir() / "small0_chunk_input.npy";
  BEAT_THIS_SKIP_IF_MISSING(chunk_path);
  const bt::NpyArray spect = bt::load_npy_f32(spect_path);
  const Chunk c = extract_chunk(Spectrogram{spect.shape[0], spect.data}, -6);
  EXPECT_EQ(c.data, bt::load_npy_f32(chunk_path).data);
}

TEST(Chunking, AggregateKeepsEarlierChunk) {
  // 1489 frames: chunks at -6 and -5 overlap almost entirely.
  const Spectrogram s = ramp_spectrogram(1489);
  const Chunk a = extract_chunk(s, -6);
  const Chunk b = extract_chunk(s, -5);
  const std::vector<float> ones(1500, 1.0f), twos(1500, 2.0f);
  for (bool b_first : {false, true}) {
    ChunkAggregator agg(1489);
    if (b_first) {
      agg.add(b, twos, twos);
      agg.add(a, ones, ones);
    } else {
      agg.add(a, ones, ones);
      agg.add(b, twos, twos);
    }
    // a covers frames 0..1487 (its predictions 6..1493), b adds frame 1488.
    for (int64_t i = 0; i < 1488; ++i) {
      ASSERT_EQ(agg.beat()[i], 1.0f) << i;
    }
    EXPECT_EQ(agg.beat()[1488], 2.0f);
    EXPECT_EQ(agg.downbeat()[1488], 2.0f);
  }
}
