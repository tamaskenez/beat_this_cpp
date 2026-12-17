#pragma once

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

#include "logmel.h"
#include "model.h"

namespace beat_this::internal {

struct Result {
  std::vector<double> beats;      // seconds
  std::vector<double> downbeats;  // seconds
  // Per-frame logits at 50 fps, of the whole input.
  std::vector<float> beat_logits;
  std::vector<float> downbeat_logits;
};

// Called after each model chunk; return false to cancel (analyze then throws Cancelled).
using ProgressCallback = std::function<bool(size_t chunks_done, size_t chunks_total)>;

struct Cancelled : std::runtime_error {
  Cancelled() : std::runtime_error("cancelled") {}
};

// Whole-piece logits from the spectrogram: chunking, model, aggregation.
Logits predict_logits(Model& model, const Spectrogram& spect, const ProgressCallback& progress = {});

// The whole pipeline, like beat_this.inference.Audio2Beats with dbn=False.
// interleaved: num_frames * num_channels samples at sample_rate.
Result analyze(Model& model, const float* interleaved, size_t num_frames, int num_channels,
               double sample_rate, const ProgressCallback& progress = {});

}  // namespace beat_this::internal
