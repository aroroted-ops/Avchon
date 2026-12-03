#include "avchon/conditions.h"

#include <ctype.h>
#include <string.h>

const char *const AVCHON_SEVERITY_LABELS[5] = {
    "None", "Mild", "Moderate", "Severe", "Critical"
};

const char *const AVCHON_BACKEND_CLASSES[AVCHON_BACKEND_NUM_CLASSES] = {
    "healthy_lungs",
    "asthma",
    "pneumonia",
    "cough_dry",
    "cough_wet",
    "hantavirus",
    "bacterial_respiratory_disease"
};

static const AvchonConditionInfo kConditions[AVCHON_NUM_CONDITIONS] = {
    {
        AVCHON_COND_NORMAL,
        "normal",
        "Normal",
        "Healthy respiratory function.",
        0,
        "vesicular",
        {NULL}, 0,
        "normal",
        "resonant", "normal", "symmetric",
        12, 20, "regular", 0, 0,
        {
            "No treatment required.",
            "Routine wellness monitoring."
        },
        2
    },
    {
        AVCHON_COND_PNEUMONIA,
        "pneumonia",
        "Pneumonia",
        "Bacterial/viral infection causing lobar consolidation.",
        3,
        "bronchial",
        {"crackles", "egophony"}, 2,
        "increased over consolidation",
        "dull", "increased", "reduced affected side",
        22, 35, "tachypneic", 1, 0,
        {
            "Antibiotics (empirical then culture-directed).",
            "Chest X-ray / CT confirmation.",
            "Supplemental oxygen if SpO2 <94%.",
            "Physiotherapy for secretion clearance."
        },
        4
    },
    {
        AVCHON_COND_ASTHMA,
        "asthma",
        "Asthma",
        "Reversible bronchospasm and airway hyper-reactivity.",
        2,
        "vesicular",
        {"expiratory wheeze", "polyphonic wheeze"}, 2,
        "prolonged expiration",
        "hyperresonant", "decreased", "reduced bilateral",
        18, 30, "prolonged expiration", 1, 0,
        {
            "Short-acting beta-2 agonist (salbutamol) for acute relief.",
            "Inhaled corticosteroids for maintenance.",
            "Identify and avoid triggers.",
            "Spirometry for severity grading."
        },
        4
    },
    {
        AVCHON_COND_COPD,
        "copd",
        "COPD / Emphysema",
        "Chronic airflow obstruction with air trapping.",
        3,
        "diminished",
        {"expiratory wheeze", "coarse crackles"}, 2,
        "globally reduced",
        "hyperresonant", "decreased", "reduced bilateral",
        16, 26, "barrel chest / pursed-lip breathing", 1, 0,
        {
            "Long-acting bronchodilators (LABA + LAMA).",
            "Smoking cessation - highest impact intervention.",
            "Pulmonary rehabilitation.",
            "Annual influenza vaccination."
        },
        4
    },
    {
        AVCHON_COND_PLEURAL_EFFUSION,
        "pleural_effusion",
        "Pleural Effusion",
        "Fluid accumulation in the pleural cavity.",
        3,
        "absent / diminished at base",
        {"pleural rub"}, 1,
        "decreased at base",
        "stony dull", "decreased", "reduced affected side",
        16, 24, "splinted / shallow", 0, 0,
        {
            "Chest ultrasound to quantify fluid.",
            "Diagnostic thoracentesis if cause unknown.",
            "Treat underlying cause (heart failure, malignancy, infection).",
            "Therapeutic drainage if haemodynamically significant."
        },
        4
    },
    {
        AVCHON_COND_PNEUMOTHORAX,
        "pneumothorax",
        "Pneumothorax",
        "Air in the pleural space causing lung collapse.",
        4,
        "absent affected side",
        {NULL}, 0,
        "absent",
        "hyperresonant", "absent", "absent affected side",
        22, 38, "asymmetric / distressed", 1, 0,
        {
            "URGENT: Decompress if tension (needle thoracocentesis 2nd ICS, MCL).",
            "Chest drain insertion.",
            "High-flow oxygen.",
            "Serial CXR to confirm re-expansion."
        },
        4
    },
    {
        AVCHON_COND_BRONCHITIS,
        "bronchitis",
        "Acute Bronchitis",
        "Inflammation of the bronchial tubes, typically viral.",
        1,
        "vesicular",
        {"rhonchi", "coarse crackles"}, 2,
        "normal",
        "resonant", "normal", "symmetric",
        14, 22, "regular", 0, 0,
        {
            "Rest and adequate hydration.",
            "Paracetamol / NSAIDs for symptom relief.",
            "Antibiotics only if bacterial superinfection confirmed.",
            "Avoid smoking."
        },
        4
    },
    {
        AVCHON_COND_PULMONARY_EDEMA,
        "pulmonary_edema",
        "Pulmonary Oedema",
        "Fluid flooding the alveoli, usually from cardiac failure.",
        4,
        "bronchial",
        {"fine bilateral crackles", "wheeze"}, 2,
        "increased bilateral",
        "dull bilateral bases", "increased", "reduced bilateral",
        24, 40, "tachypneic / distressed / orthopnoeic", 1, 1,
        {
            "URGENT: Sit patient upright.",
            "High-flow oxygen / NIV.",
            "IV furosemide (diuresis).",
            "IV nitrates if systolic BP permits.",
            "Treat underlying cardiac cause."
        },
        5
    }
};

size_t avchon_condition_count(void) {
    return AVCHON_NUM_CONDITIONS;
}

const AvchonConditionInfo *avchon_condition_by_id(AvchonConditionId id) {
    int idx = (int)id;
    if (idx < 0 || idx >= AVCHON_NUM_CONDITIONS) return NULL;
    return &kConditions[idx];
}

static void normalize_key(const char *src, char *dst, size_t dst_sz) {
    size_t i = 0;
    for (; src && src[i] && i + 1 < dst_sz; ++i) {
        char c = (char)tolower((unsigned char)src[i]);
        if (c == '-' || c == ' ') c = '_';
        dst[i] = c;
    }
    dst[i] = '\0';
}

int avchon_condition_id_from_key(const char *key, AvchonConditionId *out_id) {
    if (!key || !out_id) return -1;
    char norm[64];
    normalize_key(key, norm, sizeof(norm));
    for (int i = 0; i < AVCHON_NUM_CONDITIONS; ++i) {
        if (strcmp(norm, kConditions[i].key) == 0) {
            *out_id = kConditions[i].id;
            return 0;
        }
    }
    return -1;
}

const AvchonConditionInfo *avchon_condition_by_key(const char *key) {
    AvchonConditionId id;
    if (avchon_condition_id_from_key(key, &id) != 0) return NULL;
    return avchon_condition_by_id(id);
}

const char *avchon_severity_label(int severity) {
    if (severity < 0 || severity > 4) return "Unknown";
    return AVCHON_SEVERITY_LABELS[severity];
}

int avchon_backend_class_from_name(const char *name) {
    if (!name) return -1;
    char norm[64];
    normalize_key(name, norm, sizeof(norm));
    for (int i = 0; i < AVCHON_BACKEND_NUM_CLASSES; ++i) {
        if (strcmp(norm, AVCHON_BACKEND_CLASSES[i]) == 0) {
            return i;
        }
    }
    return -1;
}
