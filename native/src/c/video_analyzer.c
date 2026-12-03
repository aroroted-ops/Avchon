#include "avchon/video_analyzer.h"
#include "avchon/dsp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *const AVCHON_VIDEO_FEATURE_NAMES[AVCHON_VIDEO_FEATURES] = {
    "respiratory_rate", "ie_ratio", "regularity", "symmetry",
    "accessory_muscle", "cyanosis", "effort", "amplitude", "pattern_code"
};

const char *const AVCHON_BREATHING_PATTERNS[AVCHON_VIDEO_NUM_PATTERNS] = {
    "regular",
    "tachypneic",
    "bradypneic",
    "prolonged expiration",
    "barrel chest / pursed-lip",
    "splinted / shallow",
    "asymmetric / distressed",
    "tachypneic / distressed / orthopnoeic",
    "irregular"
};

/* (rr, ie, regularity, symmetry, accessory, cyanosis, effort, amplitude, pattern) */
static const float kVideoParams[AVCHON_NUM_CONDITIONS][AVCHON_VIDEO_FEATURES] = {
    /* normal */           {15.0f, 0.60f, 0.95f, 0.98f, 0.1f, 0.0f, 0.1f, 0.75f, 0.0f},
    /* pneumonia */        {28.0f, 0.55f, 0.75f, 0.80f, 1.8f, 0.2f, 2.0f, 0.50f, 1.0f},
    /* asthma */           {24.0f, 0.35f, 0.80f, 0.90f, 2.2f, 0.1f, 2.2f, 0.45f, 3.0f},
    /* copd */             {20.0f, 0.40f, 0.78f, 0.85f, 2.0f, 0.2f, 1.8f, 0.40f, 4.0f},
    /* pleural_effusion */ {20.0f, 0.65f, 0.82f, 0.55f, 0.8f, 0.1f, 1.2f, 0.35f, 5.0f},
    /* pneumothorax */     {30.0f, 0.50f, 0.60f, 0.30f, 2.5f, 0.3f, 2.8f, 0.25f, 6.0f},
    /* bronchitis */       {18.0f, 0.58f, 0.88f, 0.92f, 0.4f, 0.0f, 0.6f, 0.70f, 0.0f},
    /* pulmonary_edema */  {34.0f, 0.45f, 0.65f, 0.72f, 2.8f, 2.5f, 2.9f, 0.30f, 7.0f}
};

static const float kVideoNoise[AVCHON_VIDEO_FEATURES] = {
    2.0f, 0.05f, 0.05f, 0.05f, 0.15f, 0.10f, 0.15f, 0.05f, 0.0f
};

void avchon_video_simulate_features(AvchonConditionId cond, AvchonRng *rng,
                                    float out_features[AVCHON_VIDEO_FEATURES]) {
    int idx = ((int)cond >= 0 && (int)cond < AVCHON_NUM_CONDITIONS) ? (int)cond : 0;
    double v[AVCHON_VIDEO_FEATURES];
    for (int i = 0; i < AVCHON_VIDEO_FEATURES; ++i) {
        v[i] = (double)kVideoParams[idx][i] + avchon_rng_normal(rng) * (double)kVideoNoise[i];
    }
    out_features[0] = (float)avchon_clamp(v[0], 4.0, 60.0);
    out_features[1] = (float)avchon_clamp(v[1], 0.1, 2.0);
    out_features[2] = (float)avchon_clamp(v[2], 0.0, 1.0);
    out_features[3] = (float)avchon_clamp(v[3], 0.0, 1.0);
    out_features[4] = (float)avchon_clamp(v[4], 0.0, 3.0);
    out_features[5] = (float)avchon_clamp(v[5], 0.0, 3.0);
    out_features[6] = (float)avchon_clamp(v[6], 0.0, 3.0);
    out_features[7] = (float)avchon_clamp(v[7], 0.0, 1.0);
    out_features[8] = kVideoParams[idx][8];
}

AvchonStatus avchon_video_simulate_motion(AvchonConditionId cond, double fps, double duration_s,
                                          AvchonRng *rng,
                                          double **out_motion, size_t *out_len) {
    if (!rng || !out_motion || !out_len || fps <= 0.0 || duration_s <= 0.0) {
        return AVCHON_ERR_INVALID_ARG;
    }
    int idx = ((int)cond >= 0 && (int)cond < AVCHON_NUM_CONDITIONS) ? (int)cond : 0;
    size_t n = (size_t)(fps * duration_s);
    double *sig = (double *)malloc(n * sizeof(double));
    if (!sig) return AVCHON_ERR_MEMORY;

    double rr_hz = (double)kVideoParams[idx][0] / 60.0;
    double ie = (double)kVideoParams[idx][1];
    double amp = (double)kVideoParams[idx][7] * 20.0;
    double insp_frac = ie / (1.0 + ie);

    for (size_t i = 0; i < n; ++i) {
        double t = (n > 1) ? duration_s * (double)i / (double)(n - 1) : 0.0;
        double phase = fmod(t * rr_hz, 1.0);
        double wave = (phase < insp_frac)
                          ? (phase / insp_frac)
                          : (1.0 - (phase - insp_frac) / (1.0 - insp_frac));
        double val = amp * wave;
        if (cond == AVCHON_COND_PNEUMOTHORAX || cond == AVCHON_COND_PULMONARY_EDEMA) {
            val += avchon_rng_normal(rng) * amp * 0.3;
        }
        val += avchon_rng_normal(rng) * 1.5;
        sig[i] = val;
    }

    *out_motion = sig;
    *out_len = n;
    return AVCHON_OK;
}

AvchonStatus avchon_video_extract_features_from_motion(const double *motion, size_t n_frames, double fps,
                                                       float out_features[AVCHON_VIDEO_FEATURES]) {
    if (!motion || !out_features || n_frames < 8 || fps <= 3.0) {
        return AVCHON_ERR_INVALID_ARG;
    }

    double b[4], a[4];
    double wn = 1.5 / (fps * 0.5);
    if (wn >= 0.99) wn = 0.95;
    AvchonStatus st = avchon_butter3_lowpass(wn, b, a);
    if (st != AVCHON_OK) return st;

    double *smooth = (double *)malloc(n_frames * sizeof(double));
    double *abs_smooth = (double *)malloc(n_frames * sizeof(double));
    size_t *peaks = (size_t *)malloc(n_frames * sizeof(size_t));
    size_t *troughs = (size_t *)malloc(n_frames * sizeof(size_t));
    if (!smooth || !abs_smooth || !peaks || !troughs) {
        free(smooth);
        free(abs_smooth);
        free(peaks);
        free(troughs);
        return AVCHON_ERR_MEMORY;
    }

    st = avchon_filtfilt(b, a, 3, motion, n_frames, smooth);
    if (st != AVCHON_OK) {
        free(smooth);
        free(abs_smooth);
        free(peaks);
        free(troughs);
        return st;
    }

    for (size_t i = 0; i < n_frames; ++i) abs_smooth[i] = fabs(smooth[i]);

    size_t min_dist = (size_t)(fps * 1.5);
    if (min_dist < 1) min_dist = 1;
    size_t n_peaks = avchon_find_peaks(smooth, n_frames, min_dist, 0, peaks, n_frames);
    size_t n_troughs = avchon_find_peaks(smooth, n_frames, min_dist, 1, troughs, n_frames);

    double rr = (n_peaks > 1) ? ((double)n_peaks / ((double)n_frames / fps)) * 60.0 : 15.0;

    double ie_sum = 0.0;
    size_t ie_cnt = 0;
    for (size_t i = 0; i < n_peaks; ++i) {
        size_t pk = peaks[i];
        int has_before = 0, has_after = 0;
        size_t tr_before = 0, tr_after = 0;
        for (size_t j = 0; j < n_troughs; ++j) {
            if (troughs[j] < pk) {
                tr_before = troughs[j];
                has_before = 1;
            } else if (troughs[j] > pk && !has_after) {
                tr_after = troughs[j];
                has_after = 1;
                break;
            }
        }
        if (has_before && has_after && tr_after > pk) {
            double insp = (double)(pk - tr_before);
            double exp = (double)(tr_after - pk);
            ie_sum += insp / exp;
            ++ie_cnt;
        }
    }
    double ie_ratio = (ie_cnt > 0) ? (ie_sum / (double)ie_cnt) : 0.6;

    double regularity = 0.5;
    if (n_peaks > 2) {
        size_t n_ipi = n_peaks - 1;
        double *ipi = (double *)malloc(n_ipi * sizeof(double));
        if (ipi) {
            double mean_ipi = 0.0;
            for (size_t i = 0; i < n_ipi; ++i) {
                ipi[i] = (double)(peaks[i + 1] - peaks[i]) / fps;
                mean_ipi += ipi[i];
            }
            mean_ipi /= (double)n_ipi;
            double var = 0.0;
            for (size_t i = 0; i < n_ipi; ++i) {
                double d = ipi[i] - mean_ipi;
                var += d * d;
            }
            double std_ipi = sqrt(var / (double)n_ipi);
            double cv = std_ipi / (mean_ipi + 1e-6);
            regularity = exp(-3.0 * cv);
            free(ipi);
        }
    }

    double amplitude = avchon_percentile(abs_smooth, n_frames, 90.0) / 25.0;
    double symmetry = 1.0;
    double effort = avchon_clamp((rr - 12.0) / 15.0 + (1.0 - amplitude), 0.0, 3.0);
    double accessory = avchon_clamp(effort * 0.8, 0.0, 3.0);
    double cyanosis = 0.0;

    int pattern = 0;
    if (rr > 25.0) pattern = 1;
    else if (rr < 10.0) pattern = 2;
    else if (ie_ratio < 0.45) pattern = 3;

    out_features[0] = (float)rr;
    out_features[1] = (float)ie_ratio;
    out_features[2] = (float)regularity;
    out_features[3] = (float)symmetry;
    out_features[4] = (float)accessory;
    out_features[5] = (float)cyanosis;
    out_features[6] = (float)effort;
    out_features[7] = (float)amplitude;
    out_features[8] = (float)pattern;

    free(smooth);
    free(abs_smooth);
    free(peaks);
    free(troughs);
    return AVCHON_OK;
}

AvchonStatus avchon_video_motion_from_gray_frames(const uint8_t *const *frames, size_t n_frames,
                                                  int width, int height,
                                                  double *out_motion) {
    if (!frames || !out_motion || n_frames < 2 || width <= 2 || height <= 2) {
        return AVCHON_ERR_INVALID_ARG;
    }
    /* Compute vertical spatial-temporal gradient optical-flow proxy per frame pair */
    for (size_t t = 1; t < n_frames; ++t) {
        const uint8_t *prev = frames[t - 1];
        const uint8_t *curr = frames[t];
        double flow_sum = 0.0;
        size_t cnt = 0;
        for (int y = 1; y < height - 1; ++y) {
            for (int x = 1; x < width - 1; ++x) {
                int idx = y * width + x;
                double iy = 0.5 * ((double)curr[(y + 1) * width + x] - (double)curr[(y - 1) * width + x]);
                double it = (double)curr[idx] - (double)prev[idx];
                double vy = (fabs(iy) > 2.0) ? (-it / iy) : 0.0;
                vy = avchon_clamp(vy, -10.0, 10.0);
                flow_sum += fabs(vy);
                ++cnt;
            }
        }
        out_motion[t - 1] = cnt > 0 ? (flow_sum / (double)cnt) : 0.0;
    }
    return AVCHON_OK;
}

static const char *score_label(float v, const char *const *labels, int n_labels) {
    int idx = (int)llround((double)v);
    if (idx < 0) idx = 0;
    if (idx >= n_labels) idx = n_labels - 1;
    return labels[idx];
}

void avchon_video_interpret(const float f[AVCHON_VIDEO_FEATURES],
                            AvchonVideoFindings *out) {
    memset(out, 0, sizeof(*out));
    float rr = f[0], ie = f[1], reg = f[2], sym = f[3];
    float acc = f[4], cyan = f[5], eff = f[6];
    int pcode = (int)f[8];
    if (pcode < 0) pcode = 0;
    if (pcode >= AVCHON_VIDEO_NUM_PATTERNS) pcode = AVCHON_VIDEO_NUM_PATTERNS - 1;

    if (rr < 10.0f) {
        snprintf(out->respiratory_rate, sizeof(out->respiratory_rate), "%.0f bpm - BRADYPNOEA", rr);
    } else if (rr > 25.0f) {
        snprintf(out->respiratory_rate, sizeof(out->respiratory_rate), "%.0f bpm - TACHYPNOEA", rr);
    } else {
        snprintf(out->respiratory_rate, sizeof(out->respiratory_rate), "%.0f bpm - normal", rr);
    }

    static const char *const acc_labels[4] = {"none", "mild", "moderate", "severe"};
    static const char *const cyan_labels[4] = {"absent", "mild", "moderate", "severe"};
    static const char *const eff_labels[4] = {"effortless", "mild", "moderate", "maximal"};

    snprintf(out->ie_ratio, sizeof(out->ie_ratio), "%.2f", ie);
    snprintf(out->regularity, sizeof(out->regularity), "%.0f%%", reg * 100.0f);
    snprintf(out->chest_symmetry, sizeof(out->chest_symmetry), "%.0f%%", sym * 100.0f);
    snprintf(out->accessory_muscles, sizeof(out->accessory_muscles), "%s", score_label(acc, acc_labels, 4));
    snprintf(out->cyanosis, sizeof(out->cyanosis), "%s", score_label(cyan, cyan_labels, 4));
    snprintf(out->breathing_effort, sizeof(out->breathing_effort), "%s", score_label(eff, eff_labels, 4));
    snprintf(out->breathing_pattern, sizeof(out->breathing_pattern), "%s", AVCHON_BREATHING_PATTERNS[pcode]);
}

void avchon_video_analyze_sim(AvchonConditionId hint, AvchonRng *rng,
                              float out_features[AVCHON_VIDEO_FEATURES],
                              AvchonVideoFindings *out_findings) {
    avchon_video_simulate_features(hint, rng, out_features);
    if (out_findings) {
        avchon_video_interpret(out_features, out_findings);
    }
}
