#include "avchon/common.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void avchon_rng_seed(AvchonRng *rng, uint64_t seed) {
    uint64_t sm = seed ? seed : 0x123456789abcdef0ULL;
    rng->s[0] = splitmix64(&sm);
    rng->s[1] = splitmix64(&sm);
    rng->s[2] = splitmix64(&sm);
    rng->s[3] = splitmix64(&sm);
}

uint64_t avchon_rng_u64(AvchonRng *rng) {
    const uint64_t result = rotl64(rng->s[1] * 5, 7) * 9;
    const uint64_t t = rng->s[1] << 17;

    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];

    rng->s[2] ^= t;
    rng->s[3] = rotl64(rng->s[3], 45);
    return result;
}

double avchon_rng_uniform01(AvchonRng *rng) {
    return (double)(avchon_rng_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

double avchon_rng_uniform(AvchonRng *rng, double lo, double hi) {
    return lo + (hi - lo) * avchon_rng_uniform01(rng);
}

double avchon_rng_normal(AvchonRng *rng) {
    double u1 = avchon_rng_uniform01(rng);
    double u2 = avchon_rng_uniform01(rng);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

void avchon_rng_dirichlet_ones(AvchonRng *rng, size_t k, double *out) {
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        double u = avchon_rng_uniform01(rng);
        if (u < 1e-12) u = 1e-12;
        out[i] = -log(u); /* Exp(1) == Gamma(1, 1) */
        sum += out[i];
    }
    if (sum <= 0.0) {
        for (size_t i = 0; i < k; ++i) out[i] = 1.0 / (double)k;
    } else {
        for (size_t i = 0; i < k; ++i) out[i] /= sum;
    }
}

double avchon_clamp(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

double avchon_percentile(const double *values, size_t n, double pct) {
    if (!values || n == 0) return 0.0;
    double *copy = (double *)malloc(n * sizeof(double));
    if (!copy) return 0.0;
    memcpy(copy, values, n * sizeof(double));
    qsort(copy, n, sizeof(double), cmp_double);

    double clamped = avchon_clamp(pct, 0.0, 100.0);
    double pos = (clamped / 100.0) * (double)(n - 1);
    size_t lo = (size_t)floor(pos);
    size_t hi = (size_t)ceil(pos);
    double frac = pos - (double)lo;
    double res = copy[lo] * (1.0 - frac) + copy[hi] * frac;
    free(copy);
    return res;
}
