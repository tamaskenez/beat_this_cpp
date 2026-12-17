#pragma once

#include <cstdint>
#include <vector>

#include "logmel.h"

namespace beat_this::internal {

// The model sees the spectrogram in chunks (beat_this.inference.split_piece and
// aggregate_prediction, with chunk_size=1500, border_size=6, avoid_short_end=True,
// overlap_mode="keep_first"):
//   - chunk i covers frames [start_i, start_i + 1500), consecutive chunks overlap by 2 * 6
//     frames; the first chunk starts at -6, and the parts outside the spectrogram are zero
//     padding (at most 6 frames at either end);
//   - the last chunk is moved back to end at the end of the spectrogram (it may then overlap its
//     predecessor more);
//   - a spectrogram shorter than 1488 frames is a single chunk: 6 frames of padding, the
//     spectrogram, 6 frames of padding;
//   - the first and last 6 frames of each chunk's predictions are dropped, and where chunks still
//     overlap, the earlier chunk's predictions are kept.

// Start frames of the chunks for a spectrogram of num_frames frames (can be negative).
std::vector<int64_t> chunk_starts(int64_t num_frames);

// The model input for the chunk starting at `start`: row-major (num_frames, num_mels).
struct Chunk {
  int64_t start = 0;
  int64_t num_frames = 0;
  std::vector<float> data;
};
Chunk extract_chunk(const Spectrogram& spect, int64_t start);

// Collects the per-chunk predictions into whole-piece predictions.
class ChunkAggregator {
 public:
  explicit ChunkAggregator(int64_t num_frames);

  // Chunks can be added in any order; where they overlap, the one with the smaller start wins.
  void add(const Chunk& chunk, const std::vector<float>& beat, const std::vector<float>& downbeat);

  // Frames not covered by any chunk (none, if all chunk_starts() were added) are -1000.
  const std::vector<float>& beat() const { return beat_; }
  const std::vector<float>& downbeat() const { return downbeat_; }

 private:
  std::vector<float> beat_, downbeat_;
  std::vector<int64_t> owner_start_;  // start of the chunk that wrote the frame
};

}  // namespace beat_this::internal
