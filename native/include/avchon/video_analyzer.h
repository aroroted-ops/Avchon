#ifndef AVCHON_VIDEO_ANALYZER_H
#define AVCHON_VIDEO_ANALYZER_H

#include "avchon/common.h"
#include "avchon/conditions.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AVCHON_VIDEO_FEATURES 9
#define AVCHON_VIDEO_FPS 30.0
#define AVCHON_VIDEO_NUM_PATTERNS 9

extern const char *const AVCHON_VIDEO_FEATURE_NAMES[AVCHON_VIDEO_FEATURES];
extern const char *const AVCHON_BREATHING_PATTERNS[AVCHON_VIDEO_NUM_PATTERNS];

typedef struct {
    char respiratory_rate[64];
    char ie_ratio[16];
    char regularity[16];
    char chest_symmetry[16];
    char accessory_muscles[32];
    char cyanosis[32];
    char breathing_effort[32];
    char breathing_pattern[64];
} AvchonVideoFindings;

void avchon_video_simulate_features(AvchonConditionId cond, AvchonRng *rng,
                                    float out_features[AVCHON_VIDEO_FEATURES]);

/* Simulate chest-wall displacement time-series. Caller frees *out_motion. */
AvchonStatus avchon_video_simulate_motion(AvchonConditionId cond, double fps, double duration_s,
                                          AvchonRng *rng,
                                          double **out_motion, size_t *out_len);

/* Extract 9-element feature vector from chest-wall displacement time-series. */
AvchonStatus avchon_video_extract_features_from_motion(const double *motion, size_t n_frames, double fps,
                                                       float out_features[AVCHON_VIDEO_FEATURES]);

/* Compute vertical optical-flow-proxy motion between consecutive grayscale frames (height x width). */
AvchonStatus avchon_video_motion_from_gray_frames(const uint8_t *const *frames, size_t n_frames,
                                                  int width, int height,
                                                  double *out_motion);

void avchon_video_interpret(const float features[AVCHON_VIDEO_FEATURES],
                            AvchonVideoFindings *out_findings);

void avchon_video_analyze_sim(AvchonConditionId hint, AvchonRng *rng,
                              float out_features[AVCHON_VIDEO_FEATURES],
                              AvchonVideoFindings *out_findings);

#ifdef __cplusplus
}
#endif

#endif /* AVCHON_VIDEO_ANALYZER_H */
