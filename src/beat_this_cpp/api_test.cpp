// End-to-end tests through the public API: the C++ wrapper over the C API of the shared library.
// Audio in, beat times out, compared with the original Python implementation.

#include <beat_this/beat_this.hpp>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include <gtest/gtest.h>

#include "test_data.h"

namespace bt = beat_this::test;

namespace {

struct Audio {
  std::vector<float> interleaved;
  size_t num_frames = 0;
  int num_channels = 0;
  double sample_rate = 0;
};

Audio load_test_audio() {
  const bt::NpyArray a = bt::load_npy_f32(bt::export_dir() / "audio.npy");
  return {a.data, static_cast<size_t>(a.shape.at(0)), static_cast<int>(a.shape.at(1)),
          bt::load_txt(bt::export_dir() / "audio_sample_rate.txt").at(0)};
}

// The library resamples with r8brain, Python with soxr (set up alike, but not bit-identical), so a
// beat near a tie of two frames can move to the other one: the times must match, but up to 1% of
// them may be one frame (20 ms) off. (soxr's own VHQ setting instead of HQ moves about as many.)
void expect_times_near(const std::vector<double>& actual, const std::vector<double>& expected) {
  ASSERT_EQ(actual.size(), expected.size());
  constexpr double frame = 0.02;
  size_t off_by_a_frame = 0;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double d = std::abs(actual[i] - expected[i]);
    EXPECT_LT(d, frame + 1e-6) << i;
    off_by_a_frame += d > 1e-6;
  }
  if (off_by_a_frame > 0) {
    std::printf("%zu of %zu times one frame off\n", off_by_a_frame, actual.size());
  }
  EXPECT_LE(static_cast<double>(off_by_a_frame), 0.01 * static_cast<double>(actual.size()));
}

class ApiTest : public testing::TestWithParam<bt::ModelCase> {};

TEST_P(ApiTest, BeatsMatchPython) {
  const auto pte = bt::pte_path(GetParam().checkpoint, GetParam().backend);
  BEAT_THIS_SKIP_IF_MISSING(pte);
  const Audio audio = load_test_audio();

  auto model = beat_this::Model::load_file(pte.string());
  const auto t0 = std::chrono::steady_clock::now();
  const beat_this::Result r =
      model.analyze(audio.interleaved.data(), audio.num_frames, audio.num_channels, audio.sample_rate);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("%s: %zu beats, %zu downbeats from %.1f s of audio in %.2f s\n",
              bt::model_case_name(GetParam()).c_str(), r.beats.size(), r.downbeats.size(),
              static_cast<double>(audio.num_frames) / audio.sample_rate, seconds);

  const std::string prefix = GetParam().checkpoint + "_";
  expect_times_near(r.beats, bt::load_txt(bt::export_dir() / (prefix + "beats.txt")));
  expect_times_near(r.downbeats, bt::load_txt(bt::export_dir() / (prefix + "downbeats.txt")));
  EXPECT_EQ(r.beat_logits.size(), bt::load_npy_f32(bt::export_dir() / (prefix + "beat_logits.npy")).data.size());
  EXPECT_EQ(r.downbeat_logits.size(), r.beat_logits.size());
}

INSTANTIATE_TEST_SUITE_P(Pte, ApiTest, testing::ValuesIn(bt::model_cases()),
                         [](const auto& test_info) { return bt::model_case_name(test_info.param); });

TEST(Api, LoadFromMemory) {
  const auto pte = bt::pte_path("small0", "xnnpack");
  BEAT_THIS_SKIP_IF_MISSING(pte);
  std::ifstream f(pte, std::ios::binary);
  std::vector<char> bytes(std::istreambuf_iterator<char>(f), {});
  auto model = beat_this::Model::load_memory(bytes.data(), bytes.size());
  bytes = {};  // the library keeps its own copy
  EXPECT_EQ(model.metadata("checkpoint"), "small0");
  EXPECT_EQ(model.metadata("backend"), "xnnpack");
  EXPECT_EQ(model.metadata("no_such_key"), std::nullopt);
  EXPECT_EQ(beat_this_model_metadata(nullptr, "checkpoint"), nullptr);
  const Audio audio = load_test_audio();
  const auto r = model.analyze(audio.interleaved.data(), audio.num_frames, audio.num_channels, audio.sample_rate);
  expect_times_near(r.beats, bt::load_txt(bt::export_dir() / "small0_beats.txt"));
}

TEST(Api, ShortAndSilentAudio) {
  const auto pte = bt::pte_path("small0", "xnnpack");
  BEAT_THIS_SKIP_IF_MISSING(pte);
  auto model = beat_this::Model::load_file(pte.string());
  for (size_t n : {0u, 1u, 100u, 44100u}) {
    const std::vector<float> silence(n * 2, 0.0f);
    const auto r = model.analyze(silence.data(), n, 2, 44100);
    EXPECT_TRUE(r.beats.empty()) << n;
    EXPECT_EQ(r.beat_logits.size(), n == 0 ? 0u : 1 + (n / 2) / 441) << n;
  }
}

TEST(Api, Errors) {
  try {
    beat_this::Model::load_file((bt::export_dir() / "does_not_exist.pte").string());
    FAIL() << "expected an exception";
  } catch (const beat_this::Error& e) {
    EXPECT_EQ(e.status(), BEAT_THIS_ERROR_MODEL);
    EXPECT_NE(std::string(e.what()).find("does_not_exist.pte"), std::string::npos) << e.what();
  }

  const char garbage[] = "not a model";
  EXPECT_THROW(beat_this::Model::load_memory(garbage, sizeof(garbage)), beat_this::Error);

  // C API argument checks.
  beat_this_model* m = nullptr;
  EXPECT_EQ(beat_this_model_load_file(nullptr, &m), BEAT_THIS_ERROR_INVALID_ARGUMENT);
  EXPECT_STRNE(beat_this_last_error_message(), "");
  EXPECT_STREQ(beat_this_version(), "0.1.0");
}

TEST(Api, InvalidAudioAndCallbacks) {
  const auto pte = bt::pte_path("small0", "xnnpack");
  BEAT_THIS_SKIP_IF_MISSING(pte);
  auto model = beat_this::Model::load_file(pte.string());
  const std::vector<float> audio(44100 * 70, 0.0f);  // 70 s mono: 3 chunks

  try {
    model.analyze(audio.data(), audio.size(), 0, 44100);
    FAIL() << "expected an exception";
  } catch (const beat_this::Error& e) {
    EXPECT_EQ(e.status(), BEAT_THIS_ERROR_INVALID_ARGUMENT);
  }
  EXPECT_THROW(model.analyze(audio.data(), audio.size(), 1, 0), beat_this::Error);

  // Cancel from the progress callback.
  try {
    model.analyze(audio.data(), audio.size(), 1, 44100, [](size_t done, size_t) { return done < 2; });
    FAIL() << "expected an exception";
  } catch (const beat_this::Error& e) {
    EXPECT_EQ(e.status(), BEAT_THIS_ERROR_CANCELLED);
  }

  // An exception thrown by the callback comes back out of analyze().
  EXPECT_THROW(model.analyze(audio.data(), audio.size(), 1, 44100,
                             [](size_t, size_t) -> bool { throw std::logic_error("from callback"); }),
               std::logic_error);

  // The model still works afterwards.
  size_t last_done = 0, last_total = 0;
  model.analyze(audio.data(), audio.size(), 1, 44100, [&](size_t done, size_t total) {
    last_done = done;
    last_total = total;
    return true;
  });
  EXPECT_EQ(last_done, 3u);
  EXPECT_EQ(last_total, 3u);
}

}  // namespace
