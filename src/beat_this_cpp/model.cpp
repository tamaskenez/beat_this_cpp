#include "model.h"

// The ExecuTorch libraries of the pip package are Release builds, using the Release C runtime.
// This file uses their C++ API: std::vector, std::string, ... objects pass between our code and
// theirs, and memory allocated on one side is freed on the other. With MSVC, a Debug build uses
// the Debug C runtime (/MDd, which defines _DEBUG), whose objects have a different layout
// (_ITERATOR_DEBUG_LEVEL) and a separate heap: at best it fails to link (LNK2038), at worst it
// links and corrupts memory at run time. Debug applications don't need a Debug build of this
// library: they use the Release one through the C API (beat_this.h) or the C++ API
// (beat_this.hpp, a header-only wrapper of the C API compiled in the application); only C
// crosses into the library, so this is safe.
#if defined(_WIN32) && defined(_DEBUG)
#error "beat_this can't be built with the Debug C runtime on Windows (/MDd, /MTd): the ExecuTorch \
libraries it uses through their C++ API are built with the Release C runtime, and mixing the two \
breaks at link or run time. Build it in Release (or RelWithDebInfo to debug it); Debug \
applications can use that build, through both beat_this.h and beat_this.hpp. See model.cpp."
#endif

#include <cstring>
#include <fstream>
#include <map>
#include <new>
#include <stdexcept>
#include <string>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <fmt/format.h>

#include "constants.h"

namespace beat_this::internal {

namespace {

using executorch::extension::BufferDataLoader;
using executorch::extension::Module;
using executorch::runtime::Error;
using executorch::runtime::to_string;

std::runtime_error et_error(const std::string& what, Error error) {
  return std::runtime_error(fmt::format("{}: ExecuTorch error {} ({})", what,
                                        static_cast<int>(error), to_string(error)));
}

// The program's constant data is used in place from the buffer, so align it generously.
struct AlignedBuffer {
  static constexpr std::align_val_t alignment{64};
  struct Deleter {
    void operator()(std::byte* p) const { ::operator delete[](p, alignment); }
  };
  std::unique_ptr<std::byte[], Deleter> data;
  size_t size = 0;

  explicit AlignedBuffer(size_t n)
      : data(static_cast<std::byte*>(::operator new[](n, alignment))), size(n) {}
};

std::runtime_error not_a_model(const std::string& what) {
  return std::runtime_error("not a usable Beat This! model: " + what);
}

}  // namespace

struct Model::Impl {
  AlignedBuffer pte;
  std::unique_ptr<Module> module;  // refers to pte
  std::map<std::string, std::string> metadata;

  // Runs every constant method (all methods but forward) and keeps its value as text.
  void read_metadata() {
    const auto names = module->method_names();
    if (!names.ok()) {
      throw et_error("can't list the model's methods", names.error());
    }
    for (const std::string& name : *names) {
      if (name == "forward") {
        continue;
      }
      const auto values = module->execute(name);
      if (!values.ok() || values->size() != 1) {
        continue;  // not a single-value constant: not metadata we know
      }
      const auto& v = (*values)[0];
      if (v.isInt()) {
        metadata[name] = std::to_string(v.toInt());
      } else if (v.isDouble()) {
        metadata[name] = fmt::format("{}", v.toDouble());
      } else if (v.isString()) {
        metadata[name] = std::string(v.toString());
      } else if (v.isBool()) {
        metadata[name] = v.toBool() ? "true" : "false";
      }
    }
  }

  void check_metadata() const {
    const auto version = metadata.find("beat_this_pte_version");
    if (version == metadata.end()) {
      throw not_a_model(
          "it has no beat_this_pte_version metadata (made by an older python/export_executorch.py?)");
    }
    if (version->second != std::to_string(pte_version)) {
      throw not_a_model(fmt::format("its beat_this_pte_version is {}, this library needs {}",
                                    version->second, pte_version));
    }
    // The model must expect exactly the preprocessing we do.
    const std::pair<const char*, std::string> expected[] = {
        {"sample_rate", fmt::format("{}", static_cast<int64_t>(model_sample_rate))},
        {"fft_size", std::to_string(fft_size)},
        {"hop_length", std::to_string(hop_length)},
        {"num_mels", std::to_string(num_mels)},
        {"mel_f_min", fmt::format("{}", mel_f_min)},
        {"mel_f_max", fmt::format("{}", mel_f_max)},
        {"log_multiplier", fmt::format("{}", static_cast<double>(log_multiplier))},
        {"max_frames", std::to_string(chunk_size)},
        {"chunk_border", std::to_string(chunk_border)},
    };
    for (const auto& [key, value] : expected) {
      const auto it = metadata.find(key);
      if (it == metadata.end() || it->second != value) {
        throw not_a_model(fmt::format("its {} is {}, this library uses {}", key,
                                      it == metadata.end() ? "missing" : it->second, value));
      }
    }
  }

  explicit Impl(AlignedBuffer buffer) : pte(std::move(buffer)) {
    module = std::make_unique<Module>(std::make_unique<BufferDataLoader>(pte.data.get(), pte.size));
    if (const Error e = module->load_forward(); e != Error::Ok) {
      throw et_error("can't load the model's forward method", e);
    }
    read_metadata();
    check_metadata();
    const auto meta = module->method_meta("forward");
    if (!meta.ok()) {
      throw et_error("can't read the model's signature", meta.error());
    }
    if (meta->num_inputs() != 1 || meta->num_outputs() != 2) {
      throw std::runtime_error(fmt::format(
          "not a Beat This! model: expected 1 input and 2 outputs, got {} and {}",
          meta->num_inputs(), meta->num_outputs()));
    }
    const auto input = meta->input_tensor_meta(0);
    if (!input.ok() || input->sizes().size() != 3 || input->sizes()[2] != num_mels ||
        input->scalar_type() != executorch::aten::ScalarType::Float) {
      throw std::runtime_error("not a Beat This! model: expected a float input of shape (1, T, 128)");
    }
  }
};

Model::Model(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;
Model::~Model() = default;

Model Model::from_memory(const void* data, size_t size) {
  if (data == nullptr || size == 0) {
    throw std::invalid_argument("empty model data");
  }
  AlignedBuffer buffer(size);
  std::memcpy(buffer.data.get(), data, size);
  return Model(std::make_unique<Impl>(std::move(buffer)));
}

Model Model::from_file(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    throw std::runtime_error(fmt::format("can't open {}", path.string()));
  }
  const auto size = static_cast<size_t>(f.tellg());
  if (size == 0) {
    throw std::runtime_error(fmt::format("{} is empty", path.string()));
  }
  AlignedBuffer buffer(size);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(buffer.data.get()), static_cast<std::streamsize>(size))) {
    throw std::runtime_error(fmt::format("can't read {}", path.string()));
  }
  return Model(std::make_unique<Impl>(std::move(buffer)));
}

const std::map<std::string, std::string>& Model::metadata() const {
  return impl_->metadata;
}

Logits Model::run(const float* spect, int64_t num_frames) {
  if (num_frames < 1 || num_frames > chunk_size) {
    throw std::invalid_argument(fmt::format("the model takes 1 to {} frames, got {}", chunk_size, num_frames));
  }
  // from_blob doesn't copy; the model only reads its input.
  auto input = executorch::extension::from_blob(
      const_cast<float*>(spect), {1, static_cast<int32_t>(num_frames), num_mels});
  auto outputs = impl_->module->forward(*input);
  if (!outputs.ok()) {
    throw et_error("running the model failed", outputs.error());
  }
  if (outputs->size() != 2 || !(*outputs)[0].isTensor() || !(*outputs)[1].isTensor()) {
    throw std::runtime_error("unexpected model outputs");
  }
  // The outputs live in the module's memory, which the next run overwrites: copy them.
  Logits logits;
  auto copy = [&](const executorch::aten::Tensor& t, std::vector<float>& out) {
    if (t.numel() != num_frames || t.scalar_type() != executorch::aten::ScalarType::Float) {
      throw std::runtime_error("unexpected model output shape or type");
    }
    const float* p = t.const_data_ptr<float>();
    out.assign(p, p + num_frames);
  };
  copy((*outputs)[0].toTensor(), logits.beat);
  copy((*outputs)[1].toTensor(), logits.downbeat);
  return logits;
}

}  // namespace beat_this::internal
