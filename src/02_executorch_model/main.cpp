// Runs the Beat This! .pte files written by python/export_executorch.py and compares their
// output with the eager PyTorch logits saved by the same script.
//
// For each available (checkpoint, backend) .pte in BEAT_THIS_EXPORT_DIR:
//   - load it with extension::Module, check the method signature,
//   - run the saved 1500-frame chunk, compare beat/downbeat logits with eager PyTorch,
//   - run a shorter input (the time dimension is dynamic, up to 1500),
//   - time a 1500-frame chunk (30 s of audio).
// A test is skipped if its .pte hasn't been generated.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <ostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

#include "npy.h"

namespace fs = std::filesystem;
using executorch::extension::from_blob;
using executorch::extension::Module;
using executorch::runtime::Error;
using executorch::runtime::EValue;

namespace {

const fs::path export_dir = BEAT_THIS_EXPORT_DIR;

// Eager vs ExecuTorch fp32 differed by ~5e-5 in Python; this leaves room for other CPUs.
constexpr float logit_tolerance = 1e-3f;

struct Case {
  std::string checkpoint;
  std::string backend;
};

std::string case_name(const testing::TestParamInfo<Case>& info) {
  return info.param.checkpoint + "_" + info.param.backend;
}

// Used by gtest (and ctest's test names) to print the parameter.
void PrintTo(const Case& c, std::ostream* os) {
  *os << c.checkpoint << "_" << c.backend;
}

float max_abs_diff(const executorch::aten::Tensor& t, const NpyArray& ref) {
  EXPECT_EQ(static_cast<size_t>(t.numel()), ref.data.size());
  const float* p = t.const_data_ptr<float>();
  float m = 0.0f;
  for (size_t i = 0; i < ref.data.size() && i < static_cast<size_t>(t.numel()); ++i) {
    m = std::max(m, std::abs(p[i] - ref.data[i]));
  }
  return m;
}

class ExecutorchModel : public testing::TestWithParam<Case> {
 protected:
  fs::path pte_path() const {
    return export_dir / ("beat_this_" + GetParam().checkpoint + "_" + GetParam().backend + ".pte");
  }
  fs::path ref_path(const std::string& what) const {
    return export_dir / (GetParam().checkpoint + "_" + what + ".npy");
  }
};

TEST_P(ExecutorchModel, MatchesEagerPyTorch) {
  if (!fs::exists(pte_path())) {
    GTEST_SKIP() << pte_path() << " not found, generate it with python/export_executorch.py";
  }

  Module module(pte_path().string(), Module::LoadMode::Mmap);
  ASSERT_EQ(module.load_forward(), Error::Ok);

  auto meta = module.method_meta("forward");
  ASSERT_TRUE(meta.ok());
  ASSERT_EQ(meta->num_inputs(), 1u);
  ASSERT_EQ(meta->num_outputs(), 2u);  // beat, downbeat logits

  NpyArray input = load_npy_f32(ref_path("chunk_input"));
  const NpyArray ref_beat = load_npy_f32(ref_path("chunk_beat"));
  const NpyArray ref_downbeat = load_npy_f32(ref_path("chunk_downbeat"));
  ASSERT_EQ(input.shape, (std::vector<int64_t>{1, 1500, 128}));
  ASSERT_EQ(ref_beat.shape, (std::vector<int64_t>{1, 1500}));

  // from_blob doesn't copy: `input` must outlive the tensor.
  auto chunk = from_blob(input.data.data(), {1, 1500, 128});

  {
    auto out = module.forward(*chunk);
    ASSERT_TRUE(out.ok()) << "forward failed: " << static_cast<int>(out.error());
    ASSERT_EQ(out->size(), 2u);
    const auto& beat = (*out)[0].toTensor();
    const auto& downbeat = (*out)[1].toTensor();
    ASSERT_EQ(beat.dim(), 2);
    EXPECT_EQ(beat.size(0), 1);
    EXPECT_EQ(beat.size(1), 1500);
    const float d_beat = max_abs_diff(beat, ref_beat);
    const float d_downbeat = max_abs_diff(downbeat, ref_downbeat);
    std::printf("max abs diff vs eager: beat %.2e, downbeat %.2e\n", d_beat, d_downbeat);
    EXPECT_LT(d_beat, logit_tolerance);
    EXPECT_LT(d_downbeat, logit_tolerance);
  }

  {
    // Dynamic time dimension: the first 300 frames are the first 300 rows of the chunk.
    auto shorter = from_blob(input.data.data(), {1, 300, 128});
    auto out = module.forward(*shorter);
    ASSERT_TRUE(out.ok()) << "forward with 300 frames failed: " << static_cast<int>(out.error());
    const auto& beat = (*out)[0].toTensor();
    ASSERT_EQ(beat.dim(), 2);
    EXPECT_EQ(beat.size(1), 300);
  }

  {
    using clock = std::chrono::steady_clock;
    ASSERT_TRUE(module.forward(*chunk).ok());  // warm-up
    std::vector<double> ms;
    for (int i = 0; i < 5; ++i) {
      const auto t0 = clock::now();
      ASSERT_TRUE(module.forward(*chunk).ok());
      ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - t0).count());
    }
    std::ranges::sort(ms);
    std::printf("%s %s: %.1f ms per 1500-frame chunk (30 s of audio), median of 5\n",
                GetParam().checkpoint.c_str(), GetParam().backend.c_str(), ms[ms.size() / 2]);
  }
}

std::vector<Case> all_cases() {
  std::vector<Case> cases;
  for (const char* checkpoint : {"small0", "final0"}) {
    cases.push_back({checkpoint, "xnnpack"});
#ifdef __APPLE__
    cases.push_back({checkpoint, "coreml"});
#endif
  }
  return cases;
}

INSTANTIATE_TEST_SUITE_P(Pte, ExecutorchModel, testing::ValuesIn(all_cases()), case_name);

}  // namespace
