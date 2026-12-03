#ifndef AVCHON_COMMON_H
#define AVCHON_COMMON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AVCHON_OK = 0,
    AVCHON_ERR_INVALID_ARG = -1,
    AVCHON_ERR_IO = -2,
    AVCHON_ERR_MEMORY = -3,
    AVCHON_ERR_FORMAT = -4,
    AVCHON_ERR_NOT_READY = -5
} AvchonStatus;

/* Deterministic PRNG (xoshiro256**) */
typedef struct {
    uint64_t s[4];
} AvchonRng;

void avchon_rng_seed(AvchonRng *rng, uint64_t seed);
uint64_t avchon_rng_u64(AvchonRng *rng);
double avchon_rng_uniform01(AvchonRng *rng);
double avchon_rng_uniform(AvchonRng *rng, double lo, double hi);
double avchon_rng_normal(AvchonRng *rng);
void avchon_rng_dirichlet_ones(AvchonRng *rng, size_t k, double *out);

double avchon_clamp(double v, double lo, double hi);
double avchon_percentile(const double *values, size_t n, double pct);

#ifdef __cplusplus
}
#endif

#endif /* AVCHON_COMMON_H */
