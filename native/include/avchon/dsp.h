#ifndef AVCHON_DSP_H
#define AVCHON_DSP_H

#include "avchon/common.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double re;
    double im;
} AvchonComplex;

/* In-place radix-2 Cooley-Tukey FFT. n must be a power of 2. inverse=0 forward, 1 inverse (scales by 1/n). */
AvchonStatus avchon_fft_radix2(AvchonComplex *buf, size_t n, int inverse);

/* Exact arbitrary-length DFT using Bluestein's algorithm in O(n log n). */
AvchonStatus avchon_fft_real(const double *input, size_t n, AvchonComplex *out_spectrum);

/* Compute single-sided magnitude spectrum |FFT(x)|[0 .. n/2 - 1] and bin frequencies. */
AvchonStatus avchon_rfft_magnitude(const double *input, size_t n, int sample_rate,
                                   double *out_mag, double *out_freqs, size_t *out_bins);

/* Compute power-to-dB Mel spectrogram (shape: n_mels x n_frames, row-major).
 * Caller must free *out_mel_db with free(). */
AvchonStatus avchon_mel_spectrogram_db(const float *audio, size_t n_samples,
                                       int sample_rate, size_t n_fft, size_t hop_length,
                                       size_t n_mels, float **out_mel_db, size_t *out_frames);

/* 3rd-order Butterworth low-pass filter coefficients (4 b-coeffs, 4 a-coeffs, a[0]=1). */
AvchonStatus avchon_butter3_lowpass(double normalized_cutoff, double b[4], double a[4]);

/* Zero-phase forward-backward IIR filter (matches scipy.signal.filtfilt for order<=3). */
AvchonStatus avchon_filtfilt(const double *b, const double *a, size_t order,
                             const double *x, size_t n, double *y);

/* Find local maxima with minimum peak-to-peak index distance.
 * Returns number of peaks found (up to max_peaks). */
size_t avchon_find_peaks(const double *x, size_t n, size_t min_distance,
                         int negate, size_t *out_indices, size_t max_peaks);

/* WAV I/O (supports PCM 8/16/24/32-bit and IEEE float 32-bit, mono or multi-channel downmixed to mono).
 * Caller frees *out_samples with free(). */
AvchonStatus avchon_wav_read_mem(const uint8_t *bytes, size_t len,
                                 int *out_sample_rate, float **out_samples, size_t *out_n_samples);
AvchonStatus avchon_wav_read_file(const char *path, int *out_sample_rate,
                                  float **out_samples, size_t *out_n_samples);
AvchonStatus avchon_wav_write_file(const char *path, int sample_rate,
                                   const float *samples, size_t n_samples);

#ifdef __cplusplus
}
#endif

#endif /* AVCHON_DSP_H */
