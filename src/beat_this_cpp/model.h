#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace beat_this::internal {

struct Logits {
  std::vector<float> beat, downbeat;
};

// A Beat This! model exported to ExecuTorch (.pte, see python/export_executorch.py): input
// (1, T, 128) log-mel spectrogram with T up to 1500, outputs (1, T) beat and (1, T) downbeat
// logits. The file also carries metadata (constant methods, see metadata() in export_executorch.py);
// loading checks its beat_this_pte_version and that its preprocessing parameters match ours.
// Not thread-safe: use one Model per thread.
class Model {
 public:
  // Copies the .pte file contents. Throws std::runtime_error if it isn't a usable model.
  static Model from_memory(const void* data, size_t size);
  // Reads the whole file (the path may contain any characters, also on Windows).
  static Model from_file(const std::filesystem::path& path);

  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;
  ~Model();

  // spect: row-major (num_frames, 128). Throws std::runtime_error on failure.
  Logits run(const float* spect, int64_t num_frames);

  // All metadata values as text (ints in decimal, floats in shortest round-trip form), by name.
  const std::map<std::string, std::string>& metadata() const;

 private:
  struct Impl;
  explicit Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace beat_this::internal
