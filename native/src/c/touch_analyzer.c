#include "avchon/touch_analyzer.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const AVCHON_TOUCH_FEATURE_NAMES[AVCHON_TOUCH_FEATURES] = {
    "percussion_left", "percussion_right",
    "fremitus_left", "fremitus_right",
    "expansion_left", "expansion_right",
    "expansion_asymmetry", "tracheal_deviation",
    "chest_rigidity"
};

/* (perc_L, perc_R, frem_L, frem_R, exp_L, exp_R, tracheal_dev, rigidity) */
static const float kTouchParams[AVCHON_NUM_CONDITIONS][8] = {
    /* normal */           {4.0f, 4.0f, 2.0f, 2.0f, 3.5f, 3.5f, 0.0f, 0.3f},
    /* pneumonia */        {3.0f, 2.8f, 2.8f, 2.6f, 2.5f, 2.0f, 0.1f, 0.8f},
    /* asthma */           {4.8f, 4.8f, 1.2f, 1.2f, 1.8f, 1.8f, 0.0f, 1.5f},
    /* copd */             {4.9f, 4.9f, 1.0f, 1.0f, 1.5f, 1.5f, 0.0f, 0.8f},
    /* pleural_effusion */ {2.0f, 4.0f, 0.8f, 2.0f, 1.2f, 3.2f, 0.2f, 1.2f},
    /* pneumothorax */     {5.0f, 4.0f, 0.2f, 2.0f, 0.5f, 3.4f, 0.4f, 0.5f},
    /* bronchitis */       {4.0f, 4.0f, 2.0f, 2.0f, 3.2f, 3.2f, 0.0f, 0.5f},
    /* pulmonary_edema */  {3.0f, 3.0f, 2.7f, 2.7f, 1.6f, 1.6f, 0.0f, 1.8f}
};

static const float kTouchNoise[8] = {
    0.20f, 0.20f, 0.20f, 0.20f, 0.25f, 0.25f, 0.08f, 0.15f
};

void avchon_touch_simulate_features(AvchonConditionId cond, AvchonRng *rng,
                                    float out_features[AVCHON_TOUCH_FEATURES]) {
    int idx = ((int)cond >= 0 && (int)cond < AVCHON_NUM_CONDITIONS) ? (int)cond : 0;
    double v[8];
    for (int i = 0; i < 8; ++i) {
        v[i] = (double)kTouchParams[idx][i] + avchon_rng_normal(rng) * (double)kTouchNoise[i];
        if (v[i] < 0.0) v[i] = 0.0;
    }
    v[0] = avchon_clamp(v[0], 1.0, 5.0);
    v[1] = avchon_clamp(v[1], 1.0, 5.0);
    v[2] = avchon_clamp(v[2], 0.0, 3.0);
    v[3] = avchon_clamp(v[3], 0.0, 3.0);
    v[4] = avchon_clamp(v[4], 0.0, 5.0);
    v[5] = avchon_clamp(v[5], 0.0, 5.0);
    v[7] = avchon_clamp(v[7], 0.0, 3.0);

    double max_exp = v[4] > v[5] ? v[4] : v[5];
    double exp_asym = fabs(v[4] - v[5]) / (max_exp + 1e-6);

    out_features[0] = (float)v[0];
    out_features[1] = (float)v[1];
    out_features[2] = (float)v[2];
    out_features[3] = (float)v[3];
    out_features[4] = (float)v[4];
    out_features[5] = (float)v[5];
    out_features[6] = (float)exp_asym;
    out_features[7] = (float)v[6];
    out_features[8] = (float)v[7];
}

static const char *perc_name(float v) {
    static const char *names[5] = {"flat", "stony dull", "dull", "resonant", "hyperresonant"};
    int idx = (int)llround((double)v);
    if (idx < 1) idx = 1;
    if (idx > 5) idx = 5;
    return names[idx - 1];
}

static const char *frem_name(float v) {
    static const char *names[4] = {"absent", "decreased", "normal", "increased"};
    int idx = (int)llround((double)v);
    if (idx < 0) idx = 0;
    if (idx > 3) idx = 3;
    return names[idx];
}

void avchon_touch_interpret(const float f[AVCHON_TOUCH_FEATURES],
                            AvchonTouchFindings *out) {
    memset(out, 0, sizeof(*out));
    snprintf(out->percussion_left, sizeof(out->percussion_left), "%s", perc_name(f[0]));
    snprintf(out->percussion_right, sizeof(out->percussion_right), "%s", perc_name(f[1]));
    snprintf(out->fremitus_left, sizeof(out->fremitus_left), "%s", frem_name(f[2]));
    snprintf(out->fremitus_right, sizeof(out->fremitus_right), "%s", frem_name(f[3]));

    float exp_l = f[4], exp_r = f[5], asym = f[6], trachea = f[7], rigidity = f[8];
    if (trachea < -0.3f) {
        snprintf(out->trachea, sizeof(out->trachea), "deviated left (%.1f cm)", trachea);
    } else if (trachea > 0.3f) {
        snprintf(out->trachea, sizeof(out->trachea), "deviated right (+%.1f cm)", trachea);
    } else {
        snprintf(out->trachea, sizeof(out->trachea), "central");
    }

    float avg_exp = (exp_l + exp_r) * 0.5f;
    const char *exp_qual = (avg_exp < 1.0f) ? "markedly reduced" : ((avg_exp < 2.5f) ? "reduced" : "normal");
    const char *exp_sym = (asym > 0.25f) ? "asymmetric" : "symmetric";
    snprintf(out->expansion, sizeof(out->expansion), "%s, %s (%.1f / %.1f cm)",
             exp_qual, exp_sym, exp_l, exp_r);
    out->chest_rigidity = (double)rigidity;
}

void avchon_touch_analyze(AvchonConditionId hint, const AvchonTouchSensorInput *input,
                          AvchonRng *rng,
                          float out_features[AVCHON_TOUCH_FEATURES],
                          AvchonTouchFindings *out_findings) {
    if (!input) {
        avchon_touch_simulate_features(hint, rng, out_features);
    } else {
        out_features[0] = input->has_percussion_left ? (float)input->percussion_left : 0.0f;
        out_features[1] = input->has_percussion_right ? (float)input->percussion_right : 0.0f;
        out_features[2] = input->has_fremitus_left ? (float)input->fremitus_left : 0.0f;
        out_features[3] = input->has_fremitus_right ? (float)input->fremitus_right : 0.0f;
        out_features[4] = input->has_expansion_left ? (float)input->expansion_left : 0.0f;
        out_features[5] = input->has_expansion_right ? (float)input->expansion_right : 0.0f;
        out_features[6] = 0.0f;
        out_features[7] = input->has_tracheal_deviation ? (float)input->tracheal_deviation : 0.0f;
        out_features[8] = input->has_chest_rigidity ? (float)input->chest_rigidity : 0.0f;

        if (input->has_expansion_left && input->has_expansion_right) {
            double el = input->expansion_left;
            double er = input->expansion_right;
            double mx = el > er ? el : er;
            out_features[6] = (float)(fabs(el - er) / (mx + 1e-6));
        }
    }
    if (out_findings) {
        avchon_touch_interpret(out_features, out_findings);
    }
}

static void axis_stats(const double *arr, size_t n, float out5[5]) {
    double sum = 0.0;
    double mn = arr[0], mx = arr[0];
    for (size_t i = 0; i < n; ++i) {
        sum += arr[i];
        if (arr[i] < mn) mn = arr[i];
        if (arr[i] > mx) mx = arr[i];
    }
    double mean = sum / (double)n;
    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = arr[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / (double)n);
    double med = avchon_percentile(arr, n, 50.0);

    out5[0] = (float)mean;
    out5[1] = (float)std;
    out5[2] = (float)mx;
    out5[3] = (float)mn;
    out5[4] = (float)med;
}

AvchonStatus avchon_sensor_extract_features_3axis(const double *x, const double *y, const double *z,
                                                  size_t n_samples,
                                                  float out_features[AVCHON_BACKEND_SENSOR_FEATURES]) {
    if (!x || !y || !z || !out_features || n_samples == 0) {
        return AVCHON_ERR_INVALID_ARG;
    }

    axis_stats(x, n_samples, &out_features[0]);
    axis_stats(y, n_samples, &out_features[5]);
    axis_stats(z, n_samples, &out_features[10]);

    double sum_mag = 0.0;
    double *mag = (double *)malloc(n_samples * sizeof(double));
    if (!mag) return AVCHON_ERR_MEMORY;
    for (size_t i = 0; i < n_samples; ++i) {
        mag[i] = sqrt(x[i] * x[i] + y[i] * y[i] + z[i] * z[i]);
        sum_mag += mag[i];
    }
    double mean_mag = sum_mag / (double)n_samples;
    double var_mag = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        double d = mag[i] - mean_mag;
        var_mag += d * d;
    }
    out_features[15] = (float)mean_mag;
    out_features[16] = (float)sqrt(var_mag / (double)n_samples);
    free(mag);
    return AVCHON_OK;
}

void avchon_sensor_normalize(float *data, size_t n) {
    if (!data || n == 0) return;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += (double)data[i];
    double mean = sum / (double)n;
    double var = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = (double)data[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / (double)n);
    double denom = std + 1e-8;
    for (size_t i = 0; i < n; ++i) {
        data[i] = (float)(((double)data[i] - mean) / denom);
    }
}
