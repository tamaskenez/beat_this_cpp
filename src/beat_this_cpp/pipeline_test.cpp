#include "pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <gtest/gtest.h>

#include "chunking.h"
#include "test_data.h"

using namespace beat_this::internal;
namespace bt = beat_this::test;

namespace {

class PipelineTest : public testing::TestWithParam<bt::ModelCase> {};

// Spectrogram -> chunks -> model -> whole-piece logits, against the eager PyTorch logits.
TEST_P(PipelineTest, PredictLogitsMatchesPython) {
  const auto pte = bt::pte_path(GetParam().checkpoint, GetParam().backend);
  BEAT_THIS_SKIP_IF_MISSING(pte);
  const bt::NpyArray spect = bt::load_npy_f32(bt::export_dir() / "spect.npy");
  const auto prefix = GetParam().checkpoint + "_";
  const auto ref_beat = bt::load_npy_f32(bt::export_dir() / (prefix + "beat_logits.npy")).data;
  const auto ref_downbeat = bt::load_npy_f32(bt::export_dir() / (prefix + "downbeat_logits.npy")).data;

  Model model = Model::from_file(pte);
  std::vector<std::pair<size_t, size_t>> calls;
  const Logits logits = predict_logits(model, Spectrogram{spect.shape[0], spect.data},
                                       [&](size_t done, size_t total) {
                                         calls.emplace_back(done, total);
                                         return true;
                                       });
  ASSERT_EQ(logits.beat.size(), ref_beat.size());
  float d = 0.0f;
  for (size_t i = 0; i < ref_beat.size(); ++i) {
    d = std::max({d, std::abs(logits.beat[i] - ref_beat[i]), std::abs(logits.downbeat[i] - ref_downbeat[i])});
  }
  std::printf("whole-piece logits: max abs diff vs eager %.2e\n", d);
  EXPECT_LT(d, 1e-3f);

  const size_t num_chunks = chunk_starts(spect.shape[0]).size();
  ASSERT_EQ(calls.size(), num_chunks);
  for (size_t i = 0; i < calls.size(); ++i) {
    EXPECT_EQ(calls[i], std::make_pair(i + 1, num_chunks));
  }
}

INSTANTIATE_TEST_SUITE_P(Pte, PipelineTest, testing::ValuesIn(bt::model_cases()),
                         [](const auto& test_info) { return bt::model_case_name(test_info.param); });

TEST(Pipeline, Cancel) {
  const auto pte = bt::pte_path("small0", "xnnpack");
  BEAT_THIS_SKIP_IF_MISSING(pte);
  Model model = Model::from_file(pte);
  const std::vector<float> audio(22050 * 70, 0.0f);  // 70 s: 3 chunks
  size_t calls = 0;
  EXPECT_THROW(analyze(model, audio.data(), audio.size(), 1, 22050,
                       [&](size_t, size_t) {
                         ++calls;
                         return false;
                       }),
               Cancelled);
  EXPECT_EQ(calls, 1u);
}

}  // namespace
