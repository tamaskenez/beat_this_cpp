#pragma once

#include <cstdint>

// Fixed by the trained Beat This! models (beat_this/preprocessing.py, inference.py).
namespace beat_this::internal {

inline constexpr double model_sample_rate = 22050.0;
inline constexpr int fft_size = 1024;
inline constexpr int hop_length = 441;  // 50 frames per second at 22050 Hz
inline constexpr double frames_per_second = model_sample_rate / hop_length;
inline constexpr int num_mels = 128;
inline constexpr double mel_f_min = 30.0;
inline constexpr double mel_f_max = 11000.0;
inline constexpr float log_multiplier = 1000.0f;

// The model sees the spectrogram in chunks of at most this many frames (30 s).
inline constexpr int64_t chunk_size = 1500;
// Frames at both ends of a chunk whose predictions are discarded: chunks overlap by this much.
inline constexpr int64_t chunk_border = 6;

// The .pte contract (beat_this_pte_version metadata, PTE_VERSION in python/export_executorch.py).
inline constexpr int64_t pte_version = 1;

}  // namespace beat_this::internal
