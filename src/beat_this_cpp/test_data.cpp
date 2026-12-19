#include "test_data.h"

#include <bit>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <fmt/format.h>

namespace beat_this::test {

std::filesystem::path export_dir() {
  return BEAT_THIS_EXPORT_DIR;
}

// Format: https://numpy.org/doc/stable/reference/generated/numpy.lib.format.html
// "\x93NUMPY", major, minor, header length (uint16 for v1, uint32 for v2/v3), then a Python dict
// literal like {'descr': '<f4', 'fortran_order': False, 'shape': (1, 1500, 128), }.
NpyArray load_npy_f32(const std::filesystem::path& path) {
  static_assert(std::endian::native == std::endian::little);
  auto fail = [&](const std::string& what) {
    return std::runtime_error(fmt::format("{}: {}", path.string(), what));
  };

  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw fail("can't open");
  }
  char magic[8];
  if (!f.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
    throw fail("not a .npy file");
  }
  const int major = static_cast<unsigned char>(magic[6]);
  uint32_t header_len = 0;
  if (major == 1) {
    uint16_t len16 = 0;
    f.read(reinterpret_cast<char*>(&len16), 2);
    header_len = len16;
  } else {
    f.read(reinterpret_cast<char*>(&header_len), 4);
  }
  std::string header(header_len, '\0');
  if (!f.read(header.data(), header_len)) {
    throw fail("truncated header");
  }

  if (header.find("'descr': '<f4'") == std::string::npos) {
    throw fail("expected dtype '<f4' in header " + header);
  }
  if (header.find("'fortran_order': False") == std::string::npos) {
    throw fail("expected C order in header " + header);
  }
  const auto open = header.find("'shape': (");
  const auto close = header.find(')', open);
  if (open == std::string::npos || close == std::string::npos) {
    throw fail("no shape in header " + header);
  }

  NpyArray result;
  const std::string dims = header.substr(open + 10, close - (open + 10));
  int64_t count = 1;
  for (size_t pos = 0; pos < dims.size();) {
    const auto comma = dims.find(',', pos);
    const auto item = dims.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (item.find_first_of("0123456789") != std::string::npos) {
      result.shape.push_back(std::stoll(item));
      count *= result.shape.back();
    }
    if (comma == std::string::npos) {
      break;
    }
    pos = comma + 1;
  }

  result.data.resize(static_cast<size_t>(count));
  if (!f.read(reinterpret_cast<char*>(result.data.data()), count * sizeof(float))) {
    throw fail("truncated data");
  }
  return result;
}

std::vector<double> load_txt(const std::filesystem::path& path) {
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error(fmt::format("{}: can't open", path.string()));
  }
  std::vector<double> values;
  double v = 0.0;
  while (f >> v) {
    values.push_back(v);
  }
  return values;
}

std::filesystem::path pte_path(const std::string& checkpoint, const std::string& backend) {
  return export_dir() / ("beat_this_" + checkpoint + "_" + backend + ".pte");
}

std::vector<ModelCase> model_cases() {
  std::vector<ModelCase> cases;
  for (const char* checkpoint : {"small0", "final0"}) {
    cases.push_back({checkpoint, "xnnpack"});
#ifdef __APPLE__
    cases.push_back({checkpoint, "coreml"});
#endif
  }
  return cases;
}

std::string model_case_name(const ModelCase& c) {
  return c.checkpoint + "_" + c.backend;
}

}  // namespace beat_this::test
