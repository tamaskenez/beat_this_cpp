// Header-only C++ wrapper of the beat_this C API (beat_this.h). It is compiled in the consumer,
// so std:: types and exceptions never cross the library boundary. Requires C++17.
//
//   auto model = beat_this::Model::load_file("beat_this_final0_xnnpack.pte");
//   beat_this::Result r = model.analyze(samples.data(), num_frames, num_channels, sample_rate);
//   for (double t : r.beats) ...
#pragma once

#include <cstddef>
#include <exception>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "beat_this.h"

namespace beat_this {

class Error : public std::runtime_error {
 public:
  Error(beat_this_status status, const std::string& message)
      : std::runtime_error(message), status_(status) {}
  beat_this_status status() const noexcept { return status_; }

 private:
  beat_this_status status_;
};

inline constexpr double frames_per_second = BEAT_THIS_FRAMES_PER_SECOND;

struct Result {
  std::vector<double> beats;  // seconds, ascending
  // Seconds, ascending. Each downbeat is exactly equal (==) to one of the beats, EXCEPT when
  // beats is empty: then downbeats can be nonempty and don't belong to any beat, so callers that
  // rely on downbeats being beats should ignore them when beats.empty(). See beat_this.h.
  std::vector<double> downbeats;
  // Per-frame logits at frames_per_second.
  std::vector<float> beat_logits;
  std::vector<float> downbeat_logits;
};

// Called after each 30-second chunk; return false to cancel (analyze then throws Error with
// BEAT_THIS_ERROR_CANCELLED).
using ProgressCallback = std::function<bool(size_t chunks_done, size_t chunks_total)>;

namespace detail {
inline void check(beat_this_status status) {
  if (status != BEAT_THIS_OK) {
    std::string message = beat_this_last_error_message();
    if (message.empty()) {
      message = beat_this_status_string(status);
    }
    throw Error(status, message);
  }
}
}  // namespace detail

class Model {
 public:
  static Model load_file(const std::string& utf8_path) {
    beat_this_model* m = nullptr;
    detail::check(beat_this_model_load_file(utf8_path.c_str(), &m));
    return Model(m);
  }
  static Model load_memory(const void* data, size_t size) {
    beat_this_model* m = nullptr;
    detail::check(beat_this_model_load_memory(data, size, &m));
    return Model(m);
  }

  Model(Model&& other) noexcept : model_(std::exchange(other.model_, nullptr)) {}
  Model& operator=(Model&& other) noexcept {
    std::swap(model_, other.model_);
    return *this;
  }
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  ~Model() { beat_this_model_free(model_); }

  // Metadata stored in the model file, e.g. metadata("checkpoint") == "final0"; see beat_this.h.
  std::optional<std::string> metadata(const std::string& key) const {
    const char* value = beat_this_model_metadata(model_, key.c_str());
    return value ? std::optional<std::string>(value) : std::nullopt;
  }

  // interleaved: num_frames * num_channels samples at sample_rate (any rate).
  Result analyze(const float* interleaved, size_t num_frames, int num_channels, double sample_rate,
                 const ProgressCallback& progress = {}) {
    struct Context {
      const ProgressCallback* progress;
      std::exception_ptr exception;
    } context{&progress, nullptr};
    // Exceptions must not unwind through the C library: keep and rethrow them here.
    auto trampoline = [](void* user_data, size_t done, size_t total) -> int {
      auto* c = static_cast<Context*>(user_data);
      try {
        return (*c->progress)(done, total) ? 0 : 1;
      } catch (...) {
        c->exception = std::current_exception();
        return 1;
      }
    };
    beat_this_result* r = nullptr;
    const beat_this_status status =
        beat_this_analyze(model_, interleaved, num_frames, num_channels, sample_rate,
                          progress ? +trampoline : nullptr, &context, &r);
    if (context.exception) {
      beat_this_result_free(r);
      std::rethrow_exception(context.exception);
    }
    detail::check(status);

    Result result;
    try {
      result.beats.assign(beat_this_result_beats(r), beat_this_result_beats(r) + beat_this_result_num_beats(r));
      result.downbeats.assign(beat_this_result_downbeats(r),
                              beat_this_result_downbeats(r) + beat_this_result_num_downbeats(r));
      const size_t n = beat_this_result_num_frames(r);
      result.beat_logits.assign(beat_this_result_beat_logits(r), beat_this_result_beat_logits(r) + n);
      result.downbeat_logits.assign(beat_this_result_downbeat_logits(r),
                                    beat_this_result_downbeat_logits(r) + n);
    } catch (...) {
      beat_this_result_free(r);
      throw;
    }
    beat_this_result_free(r);
    return result;
  }

 private:
  explicit Model(beat_this_model* model) : model_(model) {}
  beat_this_model* model_ = nullptr;
};

}  // namespace beat_this
