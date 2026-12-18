#include "model.h"

#include <cstring>
#include <format>
#include <fstream>
#include <new>
#include <stdexcept>
#include <string>

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

#include "constants.h"

namespace beat_this::internal {

namespace {

using executorch::extension::BufferDataLoader;
using executorch::extension::Module;
using executorch::runtime::Error;
using executorch::runtime::to_string;

std::runtime_error et_error(const std::string& what, Error error) {
  return std::runtime_error(std::format("{}: ExecuTorch error {} ({})", what,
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

}  // namespace

struct Model::Impl {
  AlignedBuffer pte;
  std::unique_ptr<Module> module;  // refers to pte

  explicit Impl(AlignedBuffer buffer) : pte(std::move(buffer)) {
    module = std::make_unique<Module>(std::make_unique<BufferDataLoader>(pte.data.get(), pte.size));
    if (const Error e = module->load_forward(); e != Error::Ok) {
      throw et_error("can't load the model's forward method", e);
    }
    const auto meta = module->method_meta("forward");
    if (!meta.ok()) {
      throw et_error("can't read the model's signature", meta.error());
    }
    if (meta->num_inputs() != 1 || meta->num_outputs() != 2) {
      throw std::runtime_error(std::format(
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
    throw std::runtime_error(std::format("can't open {}", path.string()));
  }
  const auto size = static_cast<size_t>(f.tellg());
  if (size == 0) {
    throw std::runtime_error(std::format("{} is empty", path.string()));
  }
  AlignedBuffer buffer(size);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(buffer.data.get()), static_cast<std::streamsize>(size))) {
    throw std::runtime_error(std::format("can't read {}", path.string()));
  }
  return Model(std::make_unique<Impl>(std::move(buffer)));
}

Logits Model::run(const float* spect, int64_t num_frames) {
  if (num_frames < 1 || num_frames > chunk_size) {
    throw std::invalid_argument(std::format("the model takes 1 to {} frames, got {}", chunk_size, num_frames));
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
