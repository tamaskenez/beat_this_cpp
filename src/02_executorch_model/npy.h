#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

// A float32 array loaded from a .npy file (numpy.save of a C-order little-endian float32 array).
struct NpyArray {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

// Throws std::runtime_error if the file can't be read or isn't a C-order '<f4' array.
NpyArray load_npy_f32(const std::filesystem::path& path);
