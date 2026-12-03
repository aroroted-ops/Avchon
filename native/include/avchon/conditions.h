#ifndef AVCHON_CONDITIONS_H
#define AVCHON_CONDITIONS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Root diagnostic engine: 8 respiratory condition classes */
#define AVCHON_NUM_CONDITIONS 8
#define AVCHON_MAX_RECOMMENDATIONS 6
#define AVCHON_MAX_ADVENTITIOUS 4

typedef enum {
    AVCHON_COND_NORMAL = 0,
    AVCHON_COND_PNEUMONIA = 1,
    AVCHON_COND_ASTHMA = 2,
    AVCHON_COND_COPD = 3,
    AVCHON_COND_PLEURAL_EFFUSION = 4,
    AVCHON_COND_PNEUMOTHORAX = 5,
    AVCHON_COND_BRONCHITIS = 6,
    AVCHON_COND_PULMONARY_EDEMA = 7
} AvchonConditionId;

typedef struct {
    AvchonConditionId id;
    const char *key;
    const char *name;
    const char *description;
    int severity; /* 0=None .. 4=Critical */
    const char *breath_sounds;
    const char *adventitious[AVCHON_MAX_ADVENTITIOUS];
    size_t num_adventitious;
    const char *audio_intensity;
    const char *percussion;
    const char *fremitus;
    const char *expansion;
    int rr_min;
    int rr_max;
    const char *visual_pattern;
    int accessory_muscles;
    int cyanosis;
    const char *recommendations[AVCHON_MAX_RECOMMENDATIONS];
    size_t num_recommendations;
} AvchonConditionInfo;

/* Backend ML service: 7 respiratory condition classes */
#define AVCHON_BACKEND_NUM_CLASSES 7
#define AVCHON_BACKEND_AUDIO_WEIGHT 0.40
#define AVCHON_BACKEND_VIDEO_WEIGHT 0.35
#define AVCHON_BACKEND_SENSOR_WEIGHT 0.25
#define AVCHON_BACKEND_CONFIDENCE_THRESHOLD 0.60

extern const char *const AVCHON_SEVERITY_LABELS[5];
extern const char *const AVCHON_BACKEND_CLASSES[AVCHON_BACKEND_NUM_CLASSES];

size_t avchon_condition_count(void);
const AvchonConditionInfo *avchon_condition_by_id(AvchonConditionId id);
const AvchonConditionInfo *avchon_condition_by_key(const char *key);
int avchon_condition_id_from_key(const char *key, AvchonConditionId *out_id);
const char *avchon_severity_label(int severity);

int avchon_backend_class_from_name(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* AVCHON_CONDITIONS_H */
