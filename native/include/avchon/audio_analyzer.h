#ifndef AVCHON_AUDIO_ANALYZER_H
#define AVCHON_AUDIO_ANALYZER_H

#include "avchon/common.h"
#include "avchon/conditions.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AVCHON_AUDIO_FEATURES 13
#define AVCHON_AUDIO_SAMPLE_RATE 4000

extern const char *const AVCHON_AUDIO_FEATURE_NAMES[AVCHON_AUDIO_FEATURES];

typedef struct {
    char breath_sounds[64];
    char adventitious[5][32];
    size_t num_adventitious;
    char intensity[64];
    double wheeze_score;
    double crackle_score;
    double ie_ratio;
} AvchonAudioFindings;

/* Simulate raw waveform (mono float in [-1, 1]). Caller must free(*out_audio). */
AvchonStatus avchon_audio_simulate_waveform(AvchonConditionId cond,
                                            double duration_s, double noise_level,
                                            AvchonRng *rng,
                                            int *out_sr, float **out_audio, size_t *out_len);

/* Extract 13-element feature vector from raw audio buffer. */
AvchonStatus avchon_audio_extract_features(int sr, const float *audio, size_t n_samples,
                                           float out_features[AVCHON_AUDIO_FEATURES]);

/* Fast feature-space simulation (for ML training/evaluation). */
void avchon_audio_simulate_features(AvchonConditionId cond, AvchonRng *rng,
                                    float out_features[AVCHON_AUDIO_FEATURES]);

/* Interpret 13-element feature vector into clinical findings. */
void avchon_audio_interpret(const float features[AVCHON_AUDIO_FEATURES],
                            AvchonAudioFindings *out_findings);

/* High-level analyze from WAV file, memory buffer, or simulation (if wav_path == NULL). */
AvchonStatus avchon_audio_analyze_file(const char *wav_path, AvchonConditionId hint,
                                       AvchonRng *rng,
                                       float out_features[AVCHON_AUDIO_FEATURES],
                                       AvchonAudioFindings *out_findings);

AvchonStatus avchon_audio_analyze_mem(const float *audio, size_t n_samples, int sr,
                                      float out_features[AVCHON_AUDIO_FEATURES],
                                      AvchonAudioFindings *out_findings);

#ifdef __cplusplus
}
#endif

#endif /* AVCHON_AUDIO_ANALYZER_H */
