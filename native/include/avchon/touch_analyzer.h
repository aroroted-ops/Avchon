#ifndef AVCHON_TOUCH_ANALYZER_H
#define AVCHON_TOUCH_ANALYZER_H

#include "avchon/common.h"
#include "avchon/conditions.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AVCHON_TOUCH_FEATURES 9
#define AVCHON_BACKEND_SENSOR_FEATURES 17

extern const char *const AVCHON_TOUCH_FEATURE_NAMES[AVCHON_TOUCH_FEATURES];

typedef struct {
    char percussion_left[32];
    char percussion_right[32];
    char fremitus_left[32];
    char fremitus_right[32];
    char expansion[64];
    char trachea[64];
    double chest_rigidity;
} AvchonTouchFindings;

typedef struct {
    double percussion_left;
    double percussion_right;
    double fremitus_left;
    double fremitus_right;
    double expansion_left;
    double expansion_right;
    double tracheal_deviation;
    double chest_rigidity;
    int has_percussion_left;
    int has_percussion_right;
    int has_fremitus_left;
    int has_fremitus_right;
    int has_expansion_left;
    int has_expansion_right;
    int has_tracheal_deviation;
    int has_chest_rigidity;
} AvchonTouchSensorInput;

void avchon_touch_simulate_features(AvchonConditionId cond, AvchonRng *rng,
                                    float out_features[AVCHON_TOUCH_FEATURES]);

void avchon_touch_interpret(const float features[AVCHON_TOUCH_FEATURES],
                            AvchonTouchFindings *out_findings);

void avchon_touch_analyze(AvchonConditionId hint, const AvchonTouchSensorInput *input,
                          AvchonRng *rng,
                          float out_features[AVCHON_TOUCH_FEATURES],
                          AvchonTouchFindings *out_findings);

/* Backend 3-axis accelerometer (x, y, z) 17-feature extraction & z-score normalization */
AvchonStatus avchon_sensor_extract_features_3axis(const double *x, const double *y, const double *z,
                                                  size_t n_samples,
                                                  float out_features[AVCHON_BACKEND_SENSOR_FEATURES]);

void avchon_sensor_normalize(float *data, size_t n);

#ifdef __cplusplus
}
#endif

#endif /* AVCHON_TOUCH_ANALYZER_H */
