#include "chunking.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace beat_this::internal {

std::vector<int64_t> chunk_starts(int64_t num_frames) {
  std::vector<int64_t> starts;
  // np.arange(-border, num_frames - border, chunk_size - 2 * border)
  for (int64_t s = -chunk_border; s < num_frames - chunk_border; s += chunk_size - 2 * chunk_border) {
    starts.push_back(s);
  }
  // avoid_short_end
  if (!starts.empty() && num_frames > chunk_size - 2 * chunk_border) {
    starts.back() = num_frames - (chunk_size - chunk_border);
  }
  return starts;
}

Chunk extract_chunk(const Spectrogram& spect, int64_t start) {
  const int64_t n = spect.num_frames;
  const int64_t begin = std::max<int64_t>(start, 0);
  const int64_t end = std::min(start + chunk_size, n);
  const int64_t pad_left = std::max<int64_t>(0, -start);
  const int64_t pad_right = std::max<int64_t>(0, std::min(chunk_border, start + chunk_size - n));
  if (begin >= end) {
    throw std::invalid_argument("chunk start outside the spectrogram");
  }
  Chunk chunk;
  chunk.start = start;
  chunk.num_frames = pad_left + (end - begin) + pad_right;
  chunk.data.assign(static_cast<size_t>(chunk.num_frames) * num_mels, 0.0f);
  std::copy(spect.frame(begin), spect.frame(begin) + (end - begin) * num_mels,
            chunk.data.begin() + pad_left * num_mels);
  return chunk;
}

ChunkAggregator::ChunkAggregator(int64_t num_frames)
    : beat_(static_cast<size_t>(num_frames), -1000.0f),
      downbeat_(static_cast<size_t>(num_frames), -1000.0f),
      owner_start_(static_cast<size_t>(num_frames), std::numeric_limits<int64_t>::max()) {}

void ChunkAggregator::add(const Chunk& chunk, const std::vector<float>& beat,
                          const std::vector<float>& downbeat) {
  if (static_cast<int64_t>(beat.size()) != chunk.num_frames ||
      static_cast<int64_t>(downbeat.size()) != chunk.num_frames) {
    throw std::invalid_argument("prediction size differs from the chunk size");
  }
  const auto n = static_cast<int64_t>(beat_.size());
  // Prediction index i (border <= i < num_frames - border) belongs to piece frame start + i.
  for (int64_t i = chunk_border; i < chunk.num_frames - chunk_border; ++i) {
    const int64_t frame = chunk.start + i;
    if (frame < 0 || frame >= n || chunk.start > owner_start_[frame]) {
      continue;
    }
    beat_[frame] = beat[i];
    downbeat_[frame] = downbeat[i];
    owner_start_[frame] = chunk.start;
  }
}

}  // namespace beat_this::internal
