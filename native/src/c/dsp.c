#include "avchon/dsp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static size_t next_pow2(size_t v) {
    size_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

AvchonStatus avchon_fft_radix2(AvchonComplex *buf, size_t n, int inverse) {
    if (!buf || n == 0 || (n & (n - 1)) != 0) return AVCHON_ERR_INVALID_ARG;

    /* Bit-reversal permutation */
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            AvchonComplex tmp = buf[i];
            buf[i] = buf[j];
            buf[j] = tmp;
        }
    }

    double sign = inverse ? 1.0 : -1.0;
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = sign * 2.0 * M_PI / (double)len;
        AvchonComplex wlen = {cos(ang), sin(ang)};
        for (size_t i = 0; i < n; i += len) {
            AvchonComplex w = {1.0, 0.0};
            for (size_t j = 0; j < len / 2; ++j) {
                AvchonComplex u = buf[i + j];
                AvchonComplex v = {
                    buf[i + j + len / 2].re * w.re - buf[i + j + len / 2].im * w.im,
                    buf[i + j + len / 2].re * w.im + buf[i + j + len / 2].im * w.re
                };
                buf[i + j].re = u.re + v.re;
                buf[i + j].im = u.im + v.im;
                buf[i + j + len / 2].re = u.re - v.re;
                buf[i + j + len / 2].im = u.im - v.im;
                double next_re = w.re * wlen.re - w.im * wlen.im;
                w.im = w.re * wlen.im + w.im * wlen.re;
                w.re = next_re;
            }
        }
    }

    if (inverse) {
        double inv_n = 1.0 / (double)n;
        for (size_t i = 0; i < n; ++i) {
            buf[i].re *= inv_n;
            buf[i].im *= inv_n;
        }
    }
    return AVCHON_OK;
}

AvchonStatus avchon_fft_real(const double *input, size_t n, AvchonComplex *out_spectrum) {
    if (!input || !out_spectrum || n == 0) return AVCHON_ERR_INVALID_ARG;

    if ((n & (n - 1)) == 0) {
        for (size_t i = 0; i < n; ++i) {
            out_spectrum[i].re = input[i];
            out_spectrum[i].im = 0.0;
        }
        return avchon_fft_radix2(out_spectrum, n, 0);
    }

    /* Bluestein's algorithm for exact arbitrary-length DFT */
    size_t m = next_pow2(2 * n - 1);
    AvchonComplex *a = (AvchonComplex *)calloc(m, sizeof(AvchonComplex));
    AvchonComplex *b = (AvchonComplex *)calloc(m, sizeof(AvchonComplex));
    AvchonComplex *chirp = (AvchonComplex *)malloc(n * sizeof(AvchonComplex));
    if (!a || !b || !chirp) {
        free(a);
        free(b);
        free(chirp);
        return AVCHON_ERR_MEMORY;
    }

    for (size_t k = 0; k < n; ++k) {
        /* Use k*k mod (2*n) to avoid precision loss for large k */
        unsigned long long kk = (unsigned long long)k * (unsigned long long)k;
        unsigned long long mod = kk % (2ULL * n);
        double ang = M_PI * (double)mod / (double)n;
        chirp[k].re = cos(ang);
        chirp[k].im = -sin(ang);

        /* a[k] = x[k] * chirp[k] */
        a[k].re = input[k] * chirp[k].re;
        a[k].im = input[k] * chirp[k].im;

        /* b[k] = conj(chirp[k]) */
        b[k].re = chirp[k].re;
        b[k].im = -chirp[k].im;
        if (k > 0) {
            b[m - k] = b[k];
        }
    }

    avchon_fft_radix2(a, m, 0);
    avchon_fft_radix2(b, m, 0);
    for (size_t i = 0; i < m; ++i) {
        double re = a[i].re * b[i].re - a[i].im * b[i].im;
        double im = a[i].re * b[i].im + a[i].im * b[i].re;
        a[i].re = re;
        a[i].im = im;
    }
    avchon_fft_radix2(a, m, 1);

    for (size_t k = 0; k < n; ++k) {
        out_spectrum[k].re = a[k].re * chirp[k].re - a[k].im * chirp[k].im;
        out_spectrum[k].im = a[k].re * chirp[k].im + a[k].im * chirp[k].re;
    }

    free(a);
    free(b);
    free(chirp);
    return AVCHON_OK;
}

AvchonStatus avchon_rfft_magnitude(const double *input, size_t n, int sample_rate,
                                   double *out_mag, double *out_freqs, size_t *out_bins) {
    if (!input || !out_mag || !out_freqs || !out_bins || n < 2 || sample_rate <= 0) {
        return AVCHON_ERR_INVALID_ARG;
    }
    AvchonComplex *spec = (AvchonComplex *)malloc(n * sizeof(AvchonComplex));
    if (!spec) return AVCHON_ERR_MEMORY;

    AvchonStatus st = avchon_fft_real(input, n, spec);
    if (st != AVCHON_OK) {
        free(spec);
        return st;
    }

    size_t bins = n / 2;
    double df = (double)sample_rate / (double)n;
    for (size_t i = 0; i < bins; ++i) {
        out_mag[i] = hypot(spec[i].re, spec[i].im);
        out_freqs[i] = (double)i * df;
    }
    *out_bins = bins;
    free(spec);
    return AVCHON_OK;
}

static double hz_to_mel(double hz) {
    return 2595.0 * log10(1.0 + hz / 700.0);
}

static double mel_to_hz(double mel) {
    return 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
}

AvchonStatus avchon_mel_spectrogram_db(const float *audio, size_t n_samples,
                                       int sample_rate, size_t n_fft, size_t hop_length,
                                       size_t n_mels, float **out_mel_db, size_t *out_frames) {
    if (!audio || !out_mel_db || !out_frames || n_samples == 0 ||
        sample_rate <= 0 || n_fft == 0 || (n_fft & (n_fft - 1)) != 0 ||
        hop_length == 0 || n_mels == 0) {
        return AVCHON_ERR_INVALID_ARG;
    }

    size_t n_frames = (n_samples >= n_fft) ? (1 + (n_samples - n_fft) / hop_length) : 1;
    size_t n_bins = n_fft / 2 + 1;

    float *mel_db = (float *)malloc(n_mels * n_frames * sizeof(float));
    double *window = (double *)malloc(n_fft * sizeof(double));
    double *filterbank = (double *)calloc(n_mels * n_bins, sizeof(double));
    double *bin_hz = (double *)malloc(n_bins * sizeof(double));
    double *mel_pts = (double *)malloc((n_mels + 2) * sizeof(double));
    double *power = (double *)malloc(n_bins * sizeof(double));
    AvchonComplex *frame_buf = (AvchonComplex *)malloc(n_fft * sizeof(AvchonComplex));

    if (!mel_db || !window || !filterbank || !bin_hz || !mel_pts || !power || !frame_buf) {
        free(mel_db);
        free(window);
        free(filterbank);
        free(bin_hz);
        free(mel_pts);
        free(power);
        free(frame_buf);
        return AVCHON_ERR_MEMORY;
    }

    for (size_t i = 0; i < n_fft; ++i) {
        window[i] = 0.5 * (1.0 - cos(2.0 * M_PI * (double)i / (double)n_fft));
    }

    double fmin = 0.0;
    double fmax = (double)sample_rate / 2.0;
    double mel_min = hz_to_mel(fmin);
    double mel_max = hz_to_mel(fmax);
    for (size_t i = 0; i < n_mels + 2; ++i) {
        double m = mel_min + (mel_max - mel_min) * (double)i / (double)(n_mels + 1);
        mel_pts[i] = mel_to_hz(m);
    }
    for (size_t k = 0; k < n_bins; ++k) {
        bin_hz[k] = (double)k * (double)sample_rate / (double)n_fft;
    }
    for (size_t m = 0; m < n_mels; ++m) {
        double f_left = mel_pts[m];
        double f_center = mel_pts[m + 1];
        double f_right = mel_pts[m + 2];
        double enorm = 2.0 / (f_right - f_left + 1e-12);
        for (size_t k = 0; k < n_bins; ++k) {
            double f = bin_hz[k];
            double w = 0.0;
            if (f >= f_left && f <= f_center && f_center > f_left) {
                w = (f - f_left) / (f_center - f_left);
            } else if (f > f_center && f <= f_right && f_right > f_center) {
                w = (f_right - f) / (f_right - f_center);
            }
            filterbank[m * n_bins + k] = w * enorm;
        }
    }

    double max_power = 1e-10;
    for (size_t t = 0; t < n_frames; ++t) {
        size_t start = t * hop_length;
        for (size_t i = 0; i < n_fft; ++i) {
            double sample = (start + i < n_samples) ? (double)audio[start + i] : 0.0;
            frame_buf[i].re = sample * window[i];
            frame_buf[i].im = 0.0;
        }
        avchon_fft_radix2(frame_buf, n_fft, 0);
        for (size_t k = 0; k < n_bins; ++k) {
            power[k] = frame_buf[k].re * frame_buf[k].re + frame_buf[k].im * frame_buf[k].im;
        }
        for (size_t m = 0; m < n_mels; ++m) {
            double e = 0.0;
            const double *fb = &filterbank[m * n_bins];
            for (size_t k = 0; k < n_bins; ++k) {
                e += fb[k] * power[k];
            }
            if (e > max_power) max_power = e;
            mel_db[m * n_frames + t] = (float)e;
        }
    }

    double ref_db = 10.0 * log10(max_power);
    for (size_t idx = 0; idx < n_mels * n_frames; ++idx) {
        double p = mel_db[idx];
        if (p < 1e-10) p = 1e-10;
        double db = 10.0 * log10(p) - ref_db;
        if (db < -80.0) db = -80.0;
        mel_db[idx] = (float)db;
    }

    free(window);
    free(filterbank);
    free(bin_hz);
    free(mel_pts);
    free(power);
    free(frame_buf);

    *out_mel_db = mel_db;
    *out_frames = n_frames;
    return AVCHON_OK;
}

AvchonStatus avchon_butter3_lowpass(double Wn, double b[4], double a[4]) {
    if (Wn <= 0.0 || Wn >= 1.0) return AVCHON_ERR_INVALID_ARG;
    /* Bilinear transform of 3rd-order normalized Butterworth: H(s) = 1 / ((s + 1)(s^2 + s + 1)) */
    double wa = tan(M_PI * Wn * 0.5);
    double wa2 = wa * wa;
    double wa3 = wa2 * wa;

    /* Analog denominator: s^3 + 2*s^2 + 2*s + 1, scaled by wa */
    double c0 = 1.0 + 2.0 * wa + 2.0 * wa2 + wa3;
    double c1 = -3.0 - 2.0 * wa + 2.0 * wa2 + 3.0 * wa3;
    double c2 = 3.0 - 2.0 * wa - 2.0 * wa2 + 3.0 * wa3;
    double c3 = -1.0 + 2.0 * wa - 2.0 * wa2 + wa3;

    a[0] = 1.0;
    a[1] = c1 / c0;
    a[2] = c2 / c0;
    a[3] = c3 / c0;

    double gain = wa3 / c0;
    b[0] = gain;
    b[1] = 3.0 * gain;
    b[2] = 3.0 * gain;
    b[3] = gain;
    return AVCHON_OK;
}

static void lfilter_direct2(const double *b, const double *a, size_t order,
                            const double *x, size_t n, double *y, const double *zi) {
    double z[8] = {0};
    for (size_t k = 0; k < order; ++k) z[k] = zi ? zi[k] : 0.0;

    for (size_t i = 0; i < n; ++i) {
        double xi = x[i];
        double yi = b[0] * xi + z[0];
        for (size_t k = 1; k < order; ++k) {
            z[k - 1] = b[k] * xi + z[k] - a[k] * yi;
        }
        z[order - 1] = b[order] * xi - a[order] * yi;
        y[i] = yi;
    }
}

AvchonStatus avchon_filtfilt(const double *b, const double *a, size_t order,
                             const double *x, size_t n, double *y) {
    if (!b || !a || !x || !y || order == 0 || order > 6 || n == 0) {
        return AVCHON_ERR_INVALID_ARG;
    }
    size_t padlen = 3 * (order + 1);
    if (n <= padlen) padlen = (n > 1) ? n - 1 : 0;

    size_t ext_len = n + 2 * padlen;
    double *ext = (double *)malloc(ext_len * sizeof(double));
    double *tmp = (double *)malloc(ext_len * sizeof(double));
    if (!ext || !tmp) {
        free(ext);
        free(tmp);
        return AVCHON_ERR_MEMORY;
    }

    /* Odd reflection padding */
    for (size_t i = 0; i < padlen; ++i) {
        ext[i] = 2.0 * x[0] - x[padlen - i];
    }
    for (size_t i = 0; i < n; ++i) {
        ext[padlen + i] = x[i];
    }
    for (size_t i = 0; i < padlen; ++i) {
        ext[padlen + n + i] = 2.0 * x[n - 1] - x[n - 2 - i];
    }

    /* Steady-state initial condition scaled by ext[0] */
    double zi[8] = {0};
    double sum_a = 1.0;
    double sum_b = b[0];
    for (size_t k = 1; k <= order; ++k) {
        sum_a += a[k];
        sum_b += b[k];
    }
    double dc = (fabs(sum_a) > 1e-12) ? (sum_b / sum_a) : 1.0;
    double acc = 0.0;
    for (size_t k = order; k >= 1; --k) {
        acc += (b[k] - a[k] * dc);
        zi[k - 1] = acc * ext[0];
    }

    /* Forward pass */
    lfilter_direct2(b, a, order, ext, ext_len, tmp, zi);

    /* Reverse tmp into ext */
    for (size_t i = 0; i < ext_len; ++i) {
        ext[i] = tmp[ext_len - 1 - i];
    }

    /* Steady-state zi for backward pass */
    acc = 0.0;
    for (size_t k = order; k >= 1; --k) {
        acc += (b[k] - a[k] * dc);
        zi[k - 1] = acc * ext[0];
    }

    /* Backward pass */
    lfilter_direct2(b, a, order, ext, ext_len, tmp, zi);

    /* Un-reverse and un-pad */
    for (size_t i = 0; i < n; ++i) {
        y[i] = tmp[ext_len - 1 - (padlen + i)];
    }

    free(ext);
    free(tmp);
    return AVCHON_OK;
}

size_t avchon_find_peaks(const double *x, size_t n, size_t min_distance,
                         int negate, size_t *out_indices, size_t max_peaks) {
    if (!x || !out_indices || n < 3 || max_peaks == 0) return 0;

    size_t *cands = (size_t *)malloc(n * sizeof(size_t));
    if (!cands) return 0;
    size_t n_cands = 0;

    for (size_t i = 1; i + 1 < n; ++i) {
        double prev = negate ? -x[i - 1] : x[i - 1];
        double curr = negate ? -x[i] : x[i];
        double next = negate ? -x[i + 1] : x[i + 1];
        if (curr > prev && curr >= next) {
            /* Handle flat plateau: find end of plateau */
            size_t r = i;
            while (r + 1 < n) {
                double vr = negate ? -x[r + 1] : x[r + 1];
                if (vr == curr) {
                    ++r;
                } else {
                    break;
                }
            }
            double after = (r + 1 < n) ? (negate ? -x[r + 1] : x[r + 1]) : -INFINITY;
            if (curr > after) {
                cands[n_cands++] = (i + r) / 2;
                i = r;
            }
        }
    }

    if (min_distance <= 1 || n_cands <= 1) {
        size_t count = n_cands < max_peaks ? n_cands : max_peaks;
        memcpy(out_indices, cands, count * sizeof(size_t));
        free(cands);
        return count;
    }

    /* Greedy suppression by descending peak height (matches scipy.signal.find_peaks) */
    uint8_t *keep = (uint8_t *)malloc(n_cands);
    size_t *order = (size_t *)malloc(n_cands * sizeof(size_t));
    if (!keep || !order) {
        free(cands);
        free(keep);
        free(order);
        return 0;
    }
    memset(keep, 1, n_cands);
    for (size_t i = 0; i < n_cands; ++i) order[i] = i;

    /* Simple insertion/selection sort on order by peak amplitude descending */
    for (size_t i = 0; i < n_cands; ++i) {
        size_t best = i;
        double best_val = negate ? -x[cands[order[i]]] : x[cands[order[i]]];
        for (size_t j = i + 1; j < n_cands; ++j) {
            double val = negate ? -x[cands[order[j]]] : x[cands[order[j]]];
            if (val > best_val) {
                best_val = val;
                best = j;
            }
        }
        size_t tmp = order[i];
        order[i] = order[best];
        order[best] = tmp;
    }

    for (size_t i = 0; i < n_cands; ++i) {
        size_t ci = order[i];
        if (!keep[ci]) continue;
        size_t pos = cands[ci];
        /* Suppress earlier and later neighbors within min_distance */
        for (size_t j = ci; j > 0; --j) {
            if (pos - cands[j - 1] < min_distance) keep[j - 1] = 0;
            else break;
        }
        for (size_t j = ci + 1; j < n_cands; ++j) {
            if (cands[j] - pos < min_distance) keep[j] = 0;
            else break;
        }
    }

    size_t count = 0;
    for (size_t i = 0; i < n_cands && count < max_peaks; ++i) {
        if (keep[i]) out_indices[count++] = cands[i];
    }

    free(cands);
    free(keep);
    free(order);
    return count;
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF);
    p[3] = (uint8_t)((v >> 24) & 0xFF);
}

AvchonStatus avchon_wav_read_mem(const uint8_t *bytes, size_t len,
                                 int *out_sample_rate, float **out_samples, size_t *out_n_samples) {
    if (!bytes || len < 44 || !out_sample_rate || !out_samples || !out_n_samples) {
        return AVCHON_ERR_INVALID_ARG;
    }
    if (memcmp(bytes, "RIFF", 4) != 0 || memcmp(bytes + 8, "WAVE", 4) != 0) {
        return AVCHON_ERR_FORMAT;
    }

    uint16_t audio_fmt = 0;
    uint16_t num_channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t *data_ptr = NULL;
    uint32_t data_size = 0;

    size_t pos = 12;
    while (pos + 8 <= len) {
        const uint8_t *hdr = bytes + pos;
        uint32_t chunk_sz = read_u32_le(hdr + 4);
        pos += 8;
        if (pos + chunk_sz > len) {
            chunk_sz = (uint32_t)(len - pos);
        }
        if (memcmp(hdr, "fmt ", 4) == 0 && chunk_sz >= 16) {
            audio_fmt = read_u16_le(bytes + pos);
            num_channels = read_u16_le(bytes + pos + 2);
            sample_rate = read_u32_le(bytes + pos + 4);
            bits_per_sample = read_u16_le(bytes + pos + 14);
        } else if (memcmp(hdr, "data", 4) == 0) {
            data_ptr = bytes + pos;
            data_size = chunk_sz;
            break;
        }
        pos += chunk_sz + (chunk_sz & 1U);
    }

    if (!data_ptr || num_channels == 0 || sample_rate == 0 ||
        (audio_fmt != 1 && audio_fmt != 3)) {
        return AVCHON_ERR_FORMAT;
    }

    size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0) return AVCHON_ERR_FORMAT;
    size_t frame_bytes = bytes_per_sample * num_channels;
    size_t n_frames = data_size / frame_bytes;
    if (n_frames == 0) return AVCHON_ERR_FORMAT;

    float *samples = (float *)malloc(n_frames * sizeof(float));
    if (!samples) return AVCHON_ERR_MEMORY;

    for (size_t i = 0; i < n_frames; ++i) {
        const uint8_t *p = data_ptr + i * frame_bytes;
        /* Take channel 0 (matches raw[:, 0] in audio_analyzer.py) */
        double val = 0.0;
        if (audio_fmt == 3 && bits_per_sample == 32) {
            float fv;
            memcpy(&fv, p, sizeof(float));
            val = (double)fv;
        } else if (audio_fmt == 1 && bits_per_sample == 8) {
            val = ((double)p[0] - 128.0) / 128.0;
        } else if (audio_fmt == 1 && bits_per_sample == 16) {
            int16_t iv = (int16_t)read_u16_le(p);
            val = (double)iv / 32767.0;
        } else if (audio_fmt == 1 && bits_per_sample == 24) {
            int32_t iv = (int32_t)(p[0] | (p[1] << 8) | (p[2] << 16));
            if (iv & 0x800000) iv |= ~0xFFFFFF;
            val = (double)iv / 8388607.0;
        } else if (audio_fmt == 1 && bits_per_sample == 32) {
            int32_t iv = (int32_t)read_u32_le(p);
            val = (double)iv / 2147483647.0;
        } else {
            free(samples);
            return AVCHON_ERR_FORMAT;
        }
        samples[i] = (float)val;
    }

    *out_sample_rate = (int)sample_rate;
    *out_samples = samples;
    *out_n_samples = n_frames;
    return AVCHON_OK;
}

AvchonStatus avchon_wav_read_file(const char *path, int *out_sample_rate,
                                  float **out_samples, size_t *out_n_samples) {
    if (!path) return AVCHON_ERR_INVALID_ARG;
    FILE *fp = fopen(path, "rb");
    if (!fp) return AVCHON_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return AVCHON_ERR_IO;
    }
    long fsize = ftell(fp);
    if (fsize <= 0) {
        fclose(fp);
        return AVCHON_ERR_FORMAT;
    }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)fsize);
    if (!buf) {
        fclose(fp);
        return AVCHON_ERR_MEMORY;
    }
    size_t nread = fread(buf, 1, (size_t)fsize, fp);
    fclose(fp);
    AvchonStatus st = avchon_wav_read_mem(buf, nread, out_sample_rate, out_samples, out_n_samples);
    free(buf);
    return st;
}

AvchonStatus avchon_wav_write_file(const char *path, int sample_rate,
                                   const float *samples, size_t n_samples) {
    if (!path || !samples || sample_rate <= 0 || n_samples == 0) {
        return AVCHON_ERR_INVALID_ARG;
    }
    FILE *fp = fopen(path, "wb");
    if (!fp) return AVCHON_ERR_IO;

    uint32_t data_bytes = (uint32_t)(n_samples * sizeof(int16_t));
    uint8_t hdr[44];
    memcpy(hdr + 0, "RIFF", 4);
    write_u32_le(hdr + 4, 36U + data_bytes);
    memcpy(hdr + 8, "WAVE", 4);
    memcpy(hdr + 12, "fmt ", 4);
    write_u32_le(hdr + 16, 16U);
    write_u16_le(hdr + 20, 1U); /* PCM */
    write_u16_le(hdr + 22, 1U); /* mono */
    write_u32_le(hdr + 24, (uint32_t)sample_rate);
    write_u32_le(hdr + 28, (uint32_t)(sample_rate * 2));
    write_u16_le(hdr + 32, 2U);
    write_u16_le(hdr + 34, 16U);
    memcpy(hdr + 36, "data", 4);
    write_u32_le(hdr + 40, data_bytes);

    if (fwrite(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        return AVCHON_ERR_IO;
    }
    for (size_t i = 0; i < n_samples; ++i) {
        double clamped = avchon_clamp((double)samples[i], -1.0, 1.0);
        int16_t s16 = (int16_t)llround(clamped * 32767.0);
        uint8_t le[2];
        write_u16_le(le, (uint16_t)s16);
        if (fwrite(le, 1, 2, fp) != 2) {
            fclose(fp);
            return AVCHON_ERR_IO;
        }
    }
    fclose(fp);
    return AVCHON_OK;
}
