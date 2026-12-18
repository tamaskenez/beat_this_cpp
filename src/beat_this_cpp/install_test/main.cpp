// Uses the installed beat_this library through its C++ wrapper: finds the beats of a synthetic
// 120 BPM click track and checks them. Usage: beat_this_consumer <model.pte>
#include <cmath>
#include <cstdio>
#include <exception>
#include <vector>

#include <beat_this/beat_this.hpp>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <model.pte>\n", argv[0]);
    return 2;
  }
  try {
    std::printf("beat_this %s\n", beat_this_version());
    auto model = beat_this::Model::load_file(argv[1]);
    std::printf("model: %s, %s\n", model.metadata("checkpoint").value_or("?").c_str(),
                model.metadata("backend").value_or("?").c_str());

    // 20 s of stereo 44.1 kHz audio: a short decaying 1 kHz click every 0.5 s (120 BPM), every
    // fourth one louder and higher.
    const int sample_rate = 44100;
    const size_t num_frames = 20 * sample_rate;
    const double interval = 0.5;
    const double pi = 3.14159265358979323846;
    std::vector<float> audio(num_frames * 2, 0.0f);
    for (int beat = 0; beat * interval < 20.0; ++beat) {
      const bool accent = beat % 4 == 0;
      const auto start = static_cast<size_t>(beat * interval * sample_rate);
      for (size_t i = 0; i < 2000 && start + i < num_frames; ++i) {
        const double t = static_cast<double>(i) / sample_rate;
        const double v = (accent ? 0.8 : 0.4) * std::exp(-t * 60.0) *
                         std::sin(2.0 * pi * (accent ? 1500.0 : 1000.0) * t);
        audio[2 * (start + i)] = audio[2 * (start + i) + 1] = static_cast<float>(v);
      }
    }

    const beat_this::Result r = model.analyze(audio.data(), num_frames, 2, sample_rate,
                                              [](size_t done, size_t total) {
                                                std::printf("  chunk %zu/%zu\n", done, total);
                                                return true;
                                              });
    std::printf("%zu beats, %zu downbeats\n", r.beats.size(), r.downbeats.size());
    for (double t : r.beats) {
      std::printf(" %.2f", t);
    }
    std::printf("\n");

    // This checks the installed library works, not the model: a click track isn't music, and the
    // model finds the clicks but also an occasional extra beat (and odd downbeats).
    int on_click = 0;
    for (double t : r.beats) {
      if (std::abs(t - std::round(t / interval) * interval) < 0.05) {
        ++on_click;
      }
    }
    const bool ok = r.beats.size() >= 30 && on_click >= 0.9 * static_cast<double>(r.beats.size());
    std::printf("%s: %d of %zu beats are on a click\n", ok ? "OK" : "FAILED", on_click, r.beats.size());
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
