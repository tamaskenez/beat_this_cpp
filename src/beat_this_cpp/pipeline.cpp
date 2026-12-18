#include "pipeline.h"

#include "chunking.h"
#include "constants.h"
#include "postprocess.h"
#include "resample.h"

namespace beat_this::internal {

Logits predict_logits(Model& model, const Spectrogram& spect, const ProgressCallback& progress) {
  const std::vector<int64_t> starts = chunk_starts(spect.num_frames);
  ChunkAggregator aggregator(spect.num_frames);
  for (size_t i = 0; i < starts.size(); ++i) {
    const Chunk chunk = extract_chunk(spect, starts[i]);
    const Logits logits = model.run(chunk.data.data(), chunk.num_frames);
    aggregator.add(chunk, logits.beat, logits.downbeat);
    if (progress && !progress(i + 1, starts.size())) {
      throw Cancelled();
    }
  }
  return {aggregator.beat(), aggregator.downbeat()};
}

Result analyze(Model& model, const float* interleaved, size_t num_frames, int num_channels,
               double sample_rate, const ProgressCallback& progress) {
  std::vector<float> signal = resample(downmix_to_mono(interleaved, num_frames, num_channels),
                                       sample_rate, model_sample_rate);
  const Spectrogram spect = LogMelSpectrogram().compute(signal);
  signal = {};
  Logits logits = predict_logits(model, spect, progress);
  Beats beats = postprocess_minimal(logits.beat, logits.downbeat);
  return {std::move(beats.beats), std::move(beats.downbeats), std::move(logits.beat),
          std::move(logits.downbeat)};
}

}  // namespace beat_this::internal
