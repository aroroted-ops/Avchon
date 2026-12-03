#include "avchon/audio_analyzer.h"
#include "avchon/dsp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

const char *const AVCHON_AUDIO_FEATURE_NAMES[AVCHON_AUDIO_FEATURES] = {
    "rms_energy", "zcr", "energy_low", "energy_mid",
    "energy_wheeze", "energy_high", "spectral_centroid",
    "spectral_rolloff", "energy_variance", "energy_kurtosis",
    "wheeze_periodicity", "breath_intensity", "ie_ratio"
};

static const float kAudioParams[AVCHON_NUM_CONDITIONS][AVCHON_AUDIO_FEATURES] = {
    /* normal */           {0.40f, 0.05f, 0.15f, 0.52f, 0.06f, 0.02f, 0.15f, 0.20f, 0.010f, 2.5f, 1.8f, 0.45f, 0.60f},
    /* pneumonia */        {0.60f, 0.10f, 0.10f, 0.40f, 0.08f, 0.12f, 0.22f, 0.30f, 0.060f, 9.0f, 2.1f, 0.65f, 0.55f},
    /* asthma */           {0.42f, 0.06f, 0.08f, 0.30f, 0.38f, 0.05f, 0.25f, 0.38f, 0.015f, 3.0f, 8.5f, 0.46f, 0.35f},
    /* copd */             {0.28f, 0.07f, 0.10f, 0.35f, 0.28f, 0.07f, 0.22f, 0.32f, 0.018f, 3.2f, 6.5f, 0.30f, 0.38f},
    /* pleural_effusion */ {0.12f, 0.04f, 0.12f, 0.48f, 0.05f, 0.02f, 0.14f, 0.18f, 0.005f, 2.2f, 1.6f, 0.14f, 0.62f},
    /* pneumothorax */     {0.08f, 0.03f, 0.10f, 0.50f, 0.04f, 0.01f, 0.12f, 0.16f, 0.003f, 2.0f, 1.5f, 0.09f, 0.63f},
    /* bronchitis */       {0.44f, 0.06f, 0.38f, 0.36f, 0.15f, 0.04f, 0.18f, 0.24f, 0.012f, 2.8f, 3.0f, 0.48f, 0.58f},
    /* pulmonary_edema */  {0.65f, 0.12f, 0.08f, 0.35f, 0.22f, 0.18f, 0.28f, 0.36f, 0.080f, 11.0f, 5.5f, 0.70f, 0.52f}
};

static const float kAudioNoise[AVCHON_AUDIO_FEATURES] = {
    0.04f, 0.008f, 0.02f, 0.04f, 0.03f, 0.015f, 0.02f, 0.025f,
    0.004f, 0.8f, 0.8f, 0.04f, 0.06f
};

AvchonStatus avchon_audio_simulate_waveform(AvchonConditionId cond,
                                            double duration_s, double noise_level,
                                            AvchonRng *rng,
                                            int *out_sr, float **out_audio, size_t *out_len) {
    if (!rng || !out_sr || !out_audio || !out_len || duration_s <= 0.0) {
        return AVCHON_ERR_INVALID_ARG;
    }

    int sr = AVCHON_AUDIO_SAMPLE_RATE;
    size_t n = (size_t)(sr * duration_s);
    float *audio = (float *)calloc(n, sizeof(float));
    if (!audio) return AVCHON_ERR_MEMORY;

    double breath_hz = 15.0 / 60.0;
    for (size_t i = 0; i < n; ++i) {
        double t = (double)i / (double)sr;
        double sb = sin(2.0 * M_PI * breath_hz * t);
        double env = fabs(sb);
        int insp = sb > 0.0;

        double val = 0.08 * env * (sin(2.0 * M_PI * 120.0 * t) +
                                   sin(2.0 * M_PI * 250.0 * t) +
                                   sin(2.0 * M_PI * 380.0 * t));

        if (cond == AVCHON_COND_ASTHMA || cond == AVCHON_COND_COPD) {
            if (!insp) {
                if (cond == AVCHON_COND_ASTHMA) {
                    val += 0.35 * (sin(2.0 * M_PI * 580.0 * t) + sin(2.0 * M_PI * 660.0 * t));
                } else {
                    val += 0.35 * sin(2.0 * M_PI * 520.0 * t);
                }
            } else {
                val *= 0.5;
            }
        } else if (cond == AVCHON_COND_BRONCHITIS) {
            val += 0.25 * env * sin(2.0 * M_PI * 180.0 * t);
            val += 0.12 * env * sin(2.0 * M_PI * 260.0 * t);
        } else if (cond == AVCHON_COND_PULMONARY_EDEMA) {
            val += 0.15 * env * sin(2.0 * M_PI * 520.0 * t);
        }

        audio[i] = (float)val;
    }

    if (cond == AVCHON_COND_PNEUMONIA || cond == AVCHON_COND_PULMONARY_EDEMA) {
        size_t n_crackles = (cond == AVCHON_COND_PULMONARY_EDEMA) ? 80 : 50;
        size_t w = (size_t)(0.012 * sr);
        for (size_t c = 0; c < n_crackles; ++c) {
            double ct = avchon_rng_uniform(rng, 0.0, duration_s);
            size_t idx = (size_t)(ct * sr);
            if (idx + w < n) {
                for (size_t j = 0; j < w; ++j) {
                    double hann = (w > 1) ? 0.5 * (1.0 - cos(2.0 * M_PI * (double)j / (double)(w - 1))) : 1.0;
                    audio[idx + j] += (float)(avchon_rng_normal(rng) * hann * 0.6);
                }
            }
        }
    }

    if (cond == AVCHON_COND_PLEURAL_EFFUSION || cond == AVCHON_COND_PNEUMOTHORAX) {
        for (size_t i = 0; i < n; ++i) audio[i] *= 0.15f;
    }

    if (cond == AVCHON_COND_PLEURAL_EFFUSION) {
        size_t w = (size_t)(0.04 * sr);
        for (size_t r = 0; r < 20; ++r) {
            double rt = avchon_rng_uniform(rng, 0.0, duration_s);
            size_t idx = (size_t)(rt * sr);
            if (idx + w < n) {
                for (size_t j = 0; j < w; ++j) {
                    audio[idx + j] += (float)(avchon_rng_normal(rng) * 0.2);
                }
            }
        }
    }

    double peak = 0.0;
    for (size_t i = 0; i < n; ++i) {
        audio[i] += (float)(avchon_rng_normal(rng) * noise_level);
        double a = fabs((double)audio[i]);
        if (a > peak) peak = a;
    }
    if (peak > 0.0) {
        float inv = (float)(1.0 / peak);
        for (size_t i = 0; i < n; ++i) audio[i] *= inv;
    }

    *out_sr = sr;
    *out_audio = audio;
    *out_len = n;
    return AVCHON_OK;
}

AvchonStatus avchon_audio_extract_features(int sr, const float *audio, size_t n_samples,
                                           float out_features[AVCHON_AUDIO_FEATURES]) {
    if (!audio || !out_features || sr <= 0 || n_samples < 4) {
        return AVCHON_ERR_INVALID_ARG;
    }

    double *daudio = (double *)malloc(n_samples * sizeof(double));
    double *abs_audio = (double *)malloc(n_samples * sizeof(double));
    size_t bins = n_samples / 2;
    double *fft_mag = (double *)malloc(bins * sizeof(double));
    double *freqs = (double *)malloc(bins * sizeof(double));
    if (!daudio || !abs_audio || !fft_mag || !freqs) {
        free(daudio);
        free(abs_audio);
        free(fft_mag);
        free(freqs);
        return AVCHON_ERR_MEMORY;
    }

    double sum_sq = 0.0;
    int prev_sign = 0;
    double zcr_sum = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        double v = (double)audio[i];
        daudio[i] = v;
        abs_audio[i] = fabs(v);
        sum_sq += v * v;
        int s = (v > 0.0) ? 1 : ((v < 0.0) ? -1 : 0);
        if (i > 0) {
            zcr_sum += (double)abs(s - prev_sign);
        }
        prev_sign = s;
    }
    double rms = sqrt(sum_sq / (double)n_samples);
    double zcr = (zcr_sum / (double)(n_samples - 1)) * 0.5;

    size_t actual_bins = 0;
    AvchonStatus st = avchon_rfft_magnitude(daudio, n_samples, sr, fft_mag, freqs, &actual_bins);
    if (st != AVCHON_OK) {
        free(daudio);
        free(abs_audio);
        free(fft_mag);
        free(freqs);
        return st;
    }

    double total_pwr = 1e-12;
    double sum_mag = 1e-12;
    double weighted_freq = 0.0;
    double p_low = 0.0, p_mid = 0.0, p_wheeze = 0.0, p_high = 0.0;
    double wheeze_sum = 0.0, wheeze_max = 0.0;
    size_t wheeze_cnt = 0;

    for (size_t i = 0; i < actual_bins; ++i) {
        double m = fft_mag[i];
        double p = m * m;
        double f = freqs[i];
        total_pwr += p;
        sum_mag += m;
        weighted_freq += f * m;

        if (f >= 50.0 && f <= 200.0) p_low += p;
        if (f >= 200.0 && f <= 500.0) p_mid += p;
        if (f >= 400.0 && f <= 900.0) {
            p_wheeze += p;
            wheeze_sum += m;
            if (m > wheeze_max) wheeze_max = m;
            ++wheeze_cnt;
        }
        if (f >= 900.0 && f <= 2000.0) p_high += p;
    }

    double nyquist = (double)sr * 0.5;
    double s_cent = (weighted_freq / sum_mag) / nyquist;

    double total_mag = sum_mag - 1e-12;
    double thresh = 0.85 * total_mag;
    double cum = 0.0;
    size_t roll_idx = actual_bins - 1;
    for (size_t i = 0; i < actual_bins; ++i) {
        cum += fft_mag[i];
        if (cum >= thresh) {
            roll_idx = i;
            break;
        }
    }
    double s_roll = freqs[roll_idx] / nyquist;

    size_t frame_len = (size_t)(0.01 * sr);
    if (frame_len < 1) frame_len = 1;
    size_t n_frames = n_samples / frame_len;
    double e_var = 0.0;
    double e_kurt = 0.0;
    if (n_frames > 0) {
        double *fe = (double *)malloc(n_frames * sizeof(double));
        if (fe) {
            double fe_sum = 0.0;
            for (size_t f = 0; f < n_frames; ++f) {
                double s = 0.0;
                for (size_t j = 0; j < frame_len; ++j) {
                    double v = daudio[f * frame_len + j];
                    s += v * v;
                }
                fe[f] = s / (double)frame_len;
                fe_sum += fe[f];
            }
            double mu = fe_sum / (double)n_frames;
            double var_sum = 0.0;
            for (size_t f = 0; f < n_frames; ++f) {
                double d = fe[f] - mu;
                var_sum += d * d;
            }
            e_var = var_sum / (double)n_frames;
            double sigma = sqrt(e_var);
            if (sigma > 0.0) {
                double k_sum = 0.0;
                for (size_t f = 0; f < n_frames; ++f) {
                    double z = (fe[f] - mu) / (sigma + 1e-12);
                    k_sum += z * z * z * z;
                }
                e_kurt = k_sum / (double)n_frames;
            }
            free(fe);
        }
    }

    double wheeze_p = (wheeze_cnt > 0) ? (wheeze_max / ((wheeze_sum / (double)wheeze_cnt) + 1e-12)) : 1.0;
    double b_int = avchon_percentile(abs_audio, n_samples, 90.0);

    size_t half = n_samples / 2;
    double m_first = 0.0, m_second = 0.0;
    for (size_t i = 0; i < half; ++i) m_first += abs_audio[i];
    for (size_t i = half; i < n_samples; ++i) m_second += abs_audio[i];
    m_first /= (double)(half > 0 ? half : 1);
    m_second /= (double)(n_samples - half > 0 ? n_samples - half : 1);
    double ie = m_first / (m_second + 1e-12);

    out_features[0] = (float)rms;
    out_features[1] = (float)zcr;
    out_features[2] = (float)(p_low / total_pwr);
    out_features[3] = (float)(p_mid / total_pwr);
    out_features[4] = (float)(p_wheeze / total_pwr);
    out_features[5] = (float)(p_high / total_pwr);
    out_features[6] = (float)s_cent;
    out_features[7] = (float)s_roll;
    out_features[8] = (float)e_var;
    out_features[9] = (float)e_kurt;
    out_features[10] = (float)wheeze_p;
    out_features[11] = (float)b_int;
    out_features[12] = (float)ie;

    free(daudio);
    free(abs_audio);
    free(fft_mag);
    free(freqs);
    return AVCHON_OK;
}

void avchon_audio_simulate_features(AvchonConditionId cond, AvchonRng *rng,
                                    float out_features[AVCHON_AUDIO_FEATURES]) {
    int idx = ((int)cond >= 0 && (int)cond < AVCHON_NUM_CONDITIONS) ? (int)cond : 0;
    for (size_t i = 0; i < AVCHON_AUDIO_FEATURES; ++i) {
        double v = (double)kAudioParams[idx][i] + avchon_rng_normal(rng) * (double)kAudioNoise[i];
        out_features[i] = (float)(v < 0.0 ? 0.0 : v);
    }
}

void avchon_audio_interpret(const float f[AVCHON_AUDIO_FEATURES],
                            AvchonAudioFindings *out) {
    memset(out, 0, sizeof(*out));
    float rms = f[0], e_low = f[2], e_wheeze = f[4], e_high = f[5];
    float centroid = f[6], e_var = f[8], e_kurt = f[9], wheeze_p = f[10];
    float b_int = f[11], ie = f[12];

    if (b_int < 0.12f) {
        snprintf(out->intensity, sizeof(out->intensity), "absent");
        snprintf(out->breath_sounds, sizeof(out->breath_sounds), "absent");
    } else if (b_int < 0.28f) {
        snprintf(out->intensity, sizeof(out->intensity), "diminished");
        snprintf(out->breath_sounds, sizeof(out->breath_sounds), "diminished vesicular");
    } else if (rms > 0.55f && centroid > 0.20f) {
        snprintf(out->intensity, sizeof(out->intensity), "increased / harsh");
        snprintf(out->breath_sounds, sizeof(out->breath_sounds), "bronchial");
    } else {
        snprintf(out->intensity, sizeof(out->intensity), "normal");
        snprintf(out->breath_sounds, sizeof(out->breath_sounds), "vesicular");
    }

    if (e_wheeze > 0.20f && wheeze_p > 4.5f) {
        snprintf(out->adventitious[out->num_adventitious++], 32, "wheeze");
    }
    if (e_high > 0.10f && e_kurt > 6.0f) {
        snprintf(out->adventitious[out->num_adventitious++], 32, "crackles");
    } else if (e_high > 0.06f && e_kurt > 4.5f) {
        snprintf(out->adventitious[out->num_adventitious++], 32, "fine crackles");
    }
    if (e_low > 0.30f) {
        snprintf(out->adventitious[out->num_adventitious++], 32, "rhonchi");
    }
    if (e_var > 0.05f) {
        snprintf(out->adventitious[out->num_adventitious++], 32, "coarse crackles");
    }
    if (out->num_adventitious == 0) {
        snprintf(out->adventitious[out->num_adventitious++], 32, "none");
    }

    out->wheeze_score = (double)wheeze_p;
    out->crackle_score = (double)e_kurt;
    out->ie_ratio = (double)ie;
}

AvchonStatus avchon_audio_analyze_file(const char *wav_path, AvchonConditionId hint,
                                       AvchonRng *rng,
                                       float out_features[AVCHON_AUDIO_FEATURES],
                                       AvchonAudioFindings *out_findings) {
    int sr = 0;
    float *audio = NULL;
    size_t n_samples = 0;
    AvchonStatus st;

    if (wav_path && wav_path[0] != '\0') {
        st = avchon_wav_read_file(wav_path, &sr, &audio, &n_samples);
    } else {
        st = avchon_audio_simulate_waveform(hint, 6.0, 0.08, rng, &sr, &audio, &n_samples);
    }
    if (st != AVCHON_OK) return st;

    st = avchon_audio_extract_features(sr, audio, n_samples, out_features);
    free(audio);
    if (st != AVCHON_OK) return st;

    if (out_findings) {
        avchon_audio_interpret(out_features, out_findings);
    }
    return AVCHON_OK;
}

AvchonStatus avchon_audio_analyze_mem(const float *audio, size_t n_samples, int sr,
                                      float out_features[AVCHON_AUDIO_FEATURES],
                                      AvchonAudioFindings *out_findings) {
    AvchonStatus st = avchon_audio_extract_features(sr, audio, n_samples, out_features);
    if (st != AVCHON_OK) return st;
    if (out_findings) {
        avchon_audio_interpret(out_features, out_findings);
    }
    return AVCHON_OK;
}
