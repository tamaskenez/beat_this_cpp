// Runs the .pte files written by python/export_executorch.py on the saved first chunk of the
// test audio and compares their output with the eager PyTorch logits saved by the same script.

#include "model.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include <gtest/gtest.h>

#include "constants.h"
#include "test_data.h"

using namespace beat_this::internal;
namespace bt = beat_this::test;

namespace {

// Eager vs ExecuTorch fp32 differed by ~5e-5 in Python; this leaves room for other CPUs.
constexpr float logit_tolerance = 1e-3f;

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  EXPECT_EQ(a.size(), b.size());
  float m = 0.0f;
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

class ModelTest : public testing::TestWithParam<bt::ModelCase> {};

TEST_P(ModelTest, MatchesEagerPyTorch) {
  const auto pte = bt::pte_path(GetParam().checkpoint, GetParam().backend);
  BEAT_THIS_SKIP_IF_MISSING(pte);
  const std::string prefix = GetParam().checkpoint + "_";
  const bt::NpyArray input = bt::load_npy_f32(bt::export_dir() / (prefix + "chunk_input.npy"));
  const bt::NpyArray ref_beat = bt::load_npy_f32(bt::export_dir() / (prefix + "chunk_beat.npy"));
  const bt::NpyArray ref_downbeat = bt::load_npy_f32(bt::export_dir() / (prefix + "chunk_downbeat.npy"));
  ASSERT_EQ(input.shape, (std::vector<int64_t>{1, 1500, 128}));

  Model model = Model::from_file(pte);

  const Logits logits = model.run(input.data.data(), 1500);
  const float d_beat = max_abs_diff(logits.beat, ref_beat.data);
  const float d_downbeat = max_abs_diff(logits.downbeat, ref_downbeat.data);
  std::printf("max abs diff vs eager: beat %.2e, downbeat %.2e\n", d_beat, d_downbeat);
  EXPECT_LT(d_beat, logit_tolerance);
  EXPECT_LT(d_downbeat, logit_tolerance);

  // Dynamic time dimension: shorter inputs work.
  EXPECT_EQ(model.run(input.data.data(), 300).beat.size(), 300u);
  EXPECT_EQ(model.run(input.data.data(), 13).beat.size(), 13u);
  EXPECT_THROW(model.run(input.data.data(), 1501), std::invalid_argument);

  using clock = std::chrono::steady_clock;
  model.run(input.data.data(), 1500);  // warm-up
  std::vector<double> ms;
  for (int i = 0; i < 5; ++i) {
    const auto t0 = clock::now();
    model.run(input.data.data(), 1500);
    ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - t0).count());
  }
  std::ranges::sort(ms);
  std::printf("%s: %.1f ms per 1500-frame chunk (30 s of audio), median of 5\n",
              bt::model_case_name(GetParam()).c_str(), ms[ms.size() / 2]);
}

INSTANTIATE_TEST_SUITE_P(Pte, ModelTest, testing::ValuesIn(bt::model_cases()),
                         [](const auto& test_info) { return bt::model_case_name(test_info.param); });

TEST_P(ModelTest, HasMetadata) {
  const auto pte = bt::pte_path(GetParam().checkpoint, GetParam().backend);
  BEAT_THIS_SKIP_IF_MISSING(pte);
  const Model model = Model::from_file(pte);
  const auto& meta = model.metadata();
  for (const auto& [key, value] : meta) {
    std::printf("  %s = %s\n", key.c_str(), value.c_str());
  }
  EXPECT_EQ(meta.at("beat_this_pte_version"), std::to_string(pte_version));
  EXPECT_EQ(meta.at("checkpoint"), GetParam().checkpoint);
  EXPECT_EQ(meta.at("backend"), GetParam().backend);
  EXPECT_EQ(meta.at("sample_rate"), "22050");
  EXPECT_EQ(meta.at("mel_f_max"), "11000");
  EXPECT_EQ(meta.at("checkpoint_sha256").size(), 64u);
  EXPECT_FALSE(meta.at("executorch_version").empty());
}

TEST(Model, RejectsInvalidData) {
  const std::vector<char> garbage(1000, 'x');
  EXPECT_THROW(Model::from_memory(garbage.data(), garbage.size()), std::runtime_error);
  EXPECT_THROW(Model::from_memory(nullptr, 0), std::invalid_argument);
  EXPECT_THROW(Model::from_file(bt::export_dir() / "does_not_exist.pte"), std::runtime_error);
}

}  // namespace
