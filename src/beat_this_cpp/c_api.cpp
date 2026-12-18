// The C API of include/beat_this/beat_this.h over the internal C++ implementation. No exception
// leaves these functions: they are turned into status codes and a thread-local error message.

#include "beat_this/beat_this.h"

#include <exception>
#include <filesystem>
#include <new>
#include <stdexcept>
#include <string>

#include "model.h"
#include "pipeline.h"

struct beat_this_model {
  beat_this::internal::Model model;
};

struct beat_this_result {
  beat_this::internal::Result result;
};

namespace {

thread_local std::string last_error;

beat_this_status fail(beat_this_status status, const char* message) {
  try {
    last_error = message;
  } catch (...) {
    // keep the status even if the message can't be stored
  }
  return status;
}

// Runs f, translating exceptions to status codes.
template <class F>
beat_this_status guarded(beat_this_status error_status, F&& f) noexcept {
  try {
    last_error.clear();
    f();
    return BEAT_THIS_OK;
  } catch (const beat_this::internal::Cancelled& e) {
    return fail(BEAT_THIS_ERROR_CANCELLED, e.what());
  } catch (const std::invalid_argument& e) {
    return fail(BEAT_THIS_ERROR_INVALID_ARGUMENT, e.what());
  } catch (const std::bad_alloc&) {
    return fail(BEAT_THIS_ERROR_OUT_OF_MEMORY, "out of memory");
  } catch (const std::exception& e) {
    return fail(error_status, e.what());
  } catch (...) {
    return fail(BEAT_THIS_ERROR_INTERNAL, "unknown error");
  }
}

std::filesystem::path path_from_utf8(const char* utf8_path) {
  const std::string s(utf8_path);
  return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

}  // namespace

extern "C" {

const char* beat_this_version(void) {
  return BEAT_THIS_VERSION_STRING;
}

const char* beat_this_status_string(beat_this_status status) {
  switch (status) {
    case BEAT_THIS_OK:
      return "ok";
    case BEAT_THIS_ERROR_INVALID_ARGUMENT:
      return "invalid argument";
    case BEAT_THIS_ERROR_MODEL:
      return "model error";
    case BEAT_THIS_ERROR_CANCELLED:
      return "cancelled";
    case BEAT_THIS_ERROR_OUT_OF_MEMORY:
      return "out of memory";
    case BEAT_THIS_ERROR_INTERNAL:
      return "internal error";
  }
  return "unknown status";
}

const char* beat_this_last_error_message(void) {
  return last_error.c_str();
}

beat_this_status beat_this_model_load_file(const char* utf8_path, beat_this_model** out_model) {
  if (utf8_path == nullptr || out_model == nullptr) {
    return fail(BEAT_THIS_ERROR_INVALID_ARGUMENT, "null argument");
  }
  *out_model = nullptr;
  return guarded(BEAT_THIS_ERROR_MODEL, [&] {
    *out_model = new beat_this_model{beat_this::internal::Model::from_file(path_from_utf8(utf8_path))};
  });
}

beat_this_status beat_this_model_load_memory(const void* data, size_t size, beat_this_model** out_model) {
  if (data == nullptr || out_model == nullptr) {
    return fail(BEAT_THIS_ERROR_INVALID_ARGUMENT, "null argument");
  }
  *out_model = nullptr;
  return guarded(BEAT_THIS_ERROR_MODEL, [&] {
    *out_model = new beat_this_model{beat_this::internal::Model::from_memory(data, size)};
  });
}

void beat_this_model_free(beat_this_model* model) {
  delete model;
}

const char* beat_this_model_metadata(const beat_this_model* model, const char* key) {
  if (model == nullptr || key == nullptr) {
    return nullptr;
  }
  const auto& metadata = model->model.metadata();
  const auto it = metadata.find(key);
  return it == metadata.end() ? nullptr : it->second.c_str();
}

beat_this_status beat_this_analyze(beat_this_model* model, const float* interleaved, size_t num_frames,
                                   int num_channels, double sample_rate,
                                   beat_this_progress_callback progress, void* user_data,
                                   beat_this_result** out_result) {
  if (model == nullptr || out_result == nullptr || (interleaved == nullptr && num_frames > 0)) {
    return fail(BEAT_THIS_ERROR_INVALID_ARGUMENT, "null argument");
  }
  *out_result = nullptr;
  return guarded(BEAT_THIS_ERROR_MODEL, [&] {
    beat_this::internal::ProgressCallback callback;
    if (progress != nullptr) {
      callback = [=](size_t done, size_t total) { return progress(user_data, done, total) == 0; };
    }
    auto result = beat_this::internal::analyze(model->model, interleaved, num_frames, num_channels,
                                               sample_rate, callback);
    *out_result = new beat_this_result{std::move(result)};
  });
}

size_t beat_this_result_num_beats(const beat_this_result* r) {
  return r ? r->result.beats.size() : 0;
}
const double* beat_this_result_beats(const beat_this_result* r) {
  return r ? r->result.beats.data() : nullptr;
}
size_t beat_this_result_num_downbeats(const beat_this_result* r) {
  return r ? r->result.downbeats.size() : 0;
}
const double* beat_this_result_downbeats(const beat_this_result* r) {
  return r ? r->result.downbeats.data() : nullptr;
}
size_t beat_this_result_num_frames(const beat_this_result* r) {
  return r ? r->result.beat_logits.size() : 0;
}
const float* beat_this_result_beat_logits(const beat_this_result* r) {
  return r ? r->result.beat_logits.data() : nullptr;
}
const float* beat_this_result_downbeat_logits(const beat_this_result* r) {
  return r ? r->result.downbeat_logits.data() : nullptr;
}
void beat_this_result_free(beat_this_result* result) {
  delete result;
}

}  // extern "C"
