/*
 * beat_this: beat and downbeat tracking with the Beat This! model (https://github.com/CPJKU/beat_this).
 *
 * C API of the beat_this shared library. Only plain C types cross it, and memory is always freed
 * by the side that allocated it, so the library can be used from code built with another C
 * runtime (e.g. on Windows, a Release DLL from a Debug executable). For C++, beat_this.hpp wraps
 * this API.
 *
 * Usage:
 *   beat_this_model* model;
 *   if (beat_this_model_load_file("beat_this_final0_xnnpack.pte", &model) != BEAT_THIS_OK) {
 *     fprintf(stderr, "%s\n", beat_this_last_error_message());
 *   }
 *   beat_this_result* result;
 *   beat_this_analyze(model, samples, num_frames, num_channels, sample_rate, NULL, NULL, &result);
 *   for (size_t i = 0; i < beat_this_result_num_beats(result); ++i) {
 *     printf("%f\n", beat_this_result_beats(result)[i]);
 *   }
 *   beat_this_result_free(result);
 *   beat_this_model_free(model);
 */
#ifndef BEAT_THIS_BEAT_THIS_H
#define BEAT_THIS_BEAT_THIS_H

#include <stddef.h>

#if defined(_WIN32)
#  if defined(BEAT_THIS_BUILDING_LIBRARY)
#    define BEAT_THIS_API __declspec(dllexport)
#  else
#    define BEAT_THIS_API __declspec(dllimport)
#  endif
#else
#  define BEAT_THIS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* The rate of the per-frame logits in a result. */
#define BEAT_THIS_FRAMES_PER_SECOND 50

typedef enum beat_this_status {
  BEAT_THIS_OK = 0,
  BEAT_THIS_ERROR_INVALID_ARGUMENT = 1, /* null pointer, no channels, bad sample rate, ... */
  BEAT_THIS_ERROR_MODEL = 2,            /* the model can't be read, loaded or run */
  BEAT_THIS_ERROR_CANCELLED = 3,        /* the progress callback asked to stop */
  BEAT_THIS_ERROR_OUT_OF_MEMORY = 4,
  BEAT_THIS_ERROR_INTERNAL = 5
} beat_this_status;

/* Opaque handles. */
typedef struct beat_this_model beat_this_model;
typedef struct beat_this_result beat_this_result;

/* The library version, e.g. "0.1.0". */
BEAT_THIS_API const char* beat_this_version(void);

/* A short description of a status code. */
BEAT_THIS_API const char* beat_this_status_string(beat_this_status status);

/* A message describing the last error on the calling thread, "" if none. Valid until the next
 * beat_this_ call on the same thread. */
BEAT_THIS_API const char* beat_this_last_error_message(void);

/* Loads a Beat This! model exported to ExecuTorch (.pte). The library keeps its own copy of the
 * model, so `data` can be released after the call. utf8_path is UTF-8 on all platforms.
 * On success *out_model must be freed with beat_this_model_free(). */
BEAT_THIS_API beat_this_status beat_this_model_load_file(const char* utf8_path, beat_this_model** out_model);
BEAT_THIS_API beat_this_status beat_this_model_load_memory(const void* data, size_t size, beat_this_model** out_model);
BEAT_THIS_API void beat_this_model_free(beat_this_model* model);

/* Called after each 30-second chunk of the analysis. Return nonzero to cancel it. */
typedef int (*beat_this_progress_callback)(void* user_data, size_t chunks_done, size_t chunks_total);

/* Finds the beats and downbeats in audio.
 *   interleaved:  num_frames * num_channels samples, nominally in [-1, 1]
 *   sample_rate:  any rate; the audio is resampled to the model's 22050 Hz
 *   progress:     optional, may be NULL; user_data is passed to it
 * A model can run one analysis at a time: use separate models for parallel analyses.
 * On success *out_result must be freed with beat_this_result_free(). */
BEAT_THIS_API beat_this_status beat_this_analyze(beat_this_model* model, const float* interleaved,
                                                 size_t num_frames, int num_channels, double sample_rate,
                                                 beat_this_progress_callback progress, void* user_data,
                                                 beat_this_result** out_result);

/* Beat and downbeat times in seconds, ascending. Every downbeat is also a beat. The arrays are
 * owned by the result. */
BEAT_THIS_API size_t beat_this_result_num_beats(const beat_this_result* result);
BEAT_THIS_API const double* beat_this_result_beats(const beat_this_result* result);
BEAT_THIS_API size_t beat_this_result_num_downbeats(const beat_this_result* result);
BEAT_THIS_API const double* beat_this_result_downbeats(const beat_this_result* result);

/* The model's raw per-frame output (logits; probability = 1 / (1 + exp(-logit))) at
 * BEAT_THIS_FRAMES_PER_SECOND, frame i centered at i / 50 seconds. */
BEAT_THIS_API size_t beat_this_result_num_frames(const beat_this_result* result);
BEAT_THIS_API const float* beat_this_result_beat_logits(const beat_this_result* result);
BEAT_THIS_API const float* beat_this_result_downbeat_logits(const beat_this_result* result);

BEAT_THIS_API void beat_this_result_free(beat_this_result* result);

#ifdef __cplusplus
}
#endif

#endif /* BEAT_THIS_BEAT_THIS_H */
