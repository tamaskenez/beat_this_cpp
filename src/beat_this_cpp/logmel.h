#pragma once

#include <cstdint>
#include <vector>

#include "constants.h"

namespace beat_this::internal {

// Row-major (num_frames, num_mels) matrix.
struct Spectrogram {
  int64_t num_frames = 0;
  std::vector<float> data;

  const float* frame(int64_t i) const { return data.data() + i * num_mels; }
};

// The log-mel spectrogram Beat This! was trained on: a C++ port of python/logmel.py, which
// reproduces torchaudio's MelSpectrogram with the settings of beat_this.preprocessing.LogMelSpect:
//   - STFT: 1024-point FFT of frames hopping by 441 samples (50 fps at 22050 Hz), periodic Hann
//     window, the signal padded by reflection with 512 samples at both ends, so frame i is
//     centered on sample i * 441 and there are 1 + num_samples / 441 frames
//   - magnitude, divided by sqrt(1024) (torchaudio's normalized="frame_length")
//   - 128 mel bands from 30 to 11000 Hz, Slaney mel scale, triangular filters without area
//     normalization
//   - log(1 + 1000 * x)
class LogMelSpectrogram {
 public:
  LogMelSpectrogram();

  // signal: mono at 22050 Hz. An empty signal gives 0 frames.
  Spectrogram compute(const std::vector<float>& signal) const;

  // Row-major (fft_size / 2 + 1, num_mels).
  const std::vector<float>& filterbank() const { return filterbank_; }

 private:
  std::vector<float> window_;
  std::vector<float> filterbank_;
};

}  // namespace beat_this::internal
