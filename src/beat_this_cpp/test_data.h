#pragma once

// Access to the reference data written by python/export_executorch.py (into _export/).

#include <cstdint>
#include <filesystem>
#include <ostream>
#include <string>
#include <vector>

namespace beat_this::test {

std::filesystem::path export_dir();

// A float32 array loaded from a .npy file (numpy.save of a C-order little-endian float32 array).
struct NpyArray {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

// Throws std::runtime_error if the file can't be read or isn't a C-order '<f4' array.
NpyArray load_npy_f32(const std::filesystem::path& path);

// Whitespace-separated numbers (np.savetxt of a 1D array).
std::vector<double> load_txt(const std::filesystem::path& path);

// The .pte file of a checkpoint and backend, e.g. ("small0", "xnnpack").
std::filesystem::path pte_path(const std::string& checkpoint, const std::string& backend);

// The (checkpoint, backend) pairs the tests try: small0 and final0, with XNNPACK everywhere and
// Core ML on Apple platforms. Tests skip pairs whose .pte hasn't been generated.
struct ModelCase {
  std::string checkpoint;
  std::string backend;
};
std::vector<ModelCase> model_cases();
std::string model_case_name(const ModelCase& c);
// For gtest's parameter printing.
inline void PrintTo(const ModelCase& c, std::ostream* os) {
  *os << model_case_name(c);
}

}  // namespace beat_this::test

// Skips the current test if a reference file is missing.
#define BEAT_THIS_SKIP_IF_MISSING(path)                                                  \
  if (!std::filesystem::exists(path)) {                                                  \
    GTEST_SKIP() << (path) << " not found, generate it with python/export_executorch.py"; \
  }
