/* Directed fixed-point pair sums, one prefix per residue class. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SCALE_BITS 48
#define SCALE (UINT64_C(1) << SCALE_BITS)

typedef struct {
    uint64_t q, lo, hi;
    unsigned bin;
} Prime;

typedef struct {
    uint64_t lo, hi;
} Bounds;

typedef struct {
    Bounds sum;
    unsigned bin;
} Prefix;

typedef struct {
    Bounds weight;
    unsigned bin, residue;
} Entry;

static void write_wide(__uint128_t value)
{
    char digits[40];
    size_t i = sizeof digits;
    do {
        digits[--i] = (char)('0' + value % 10);
        value /= 10;
    } while (value);
    fwrite(digits + i, 1, sizeof digits - i, stdout);
}

int main(void)
{
    unsigned n, bins, modes, count;
    if (scanf("%u %u %u %u", &n, &bins, &modes, &count) != 4 ||
        n < 2 || n > (1U << 20) || bins == 0 || bins > 4096 ||
        modes == 0 || modes > 64 || count == 0 || count > 10000) return 1;
    Prime *primes = malloc((size_t)n * sizeof *primes);
    unsigned *moduli = malloc((size_t)count * sizeof *moduli);
    unsigned *residues = malloc((size_t)n * sizeof *residues);
    Bounds *decays = malloc((size_t)modes * bins * sizeof *decays);
    if (!primes || !moduli || !residues || !decays) return 1;
    uint64_t total_weight = 0;
    for (unsigned i = 0; i < n; ++i) {
        Prime *p = primes + i;
        if (scanf("%" SCNu64 " %u %" SCNu64 " %" SCNu64, &p->q, &p->bin, &p->lo, &p->hi) != 4 ||
            p->bin >= bins || p->lo > p->hi || p->hi > SCALE ||
            (i && (p->q <= p[-1].q || p->bin < p[-1].bin)) ||
            p->hi > (uint64_t)INT64_MAX - total_weight) return 1;
        total_weight += p->hi;
    }
    unsigned max_modulus = 0;
    for (unsigned i = 0; i < count; ++i) {
        if (scanf("%u", &moduli[i]) != 1 || moduli[i] == 0 || moduli[i] > (1U << 21)) return 1;
        if (moduli[i] > max_modulus) max_modulus = moduli[i];
    }
    Prefix *prefix = malloc((size_t)max_modulus * sizeof *prefix);
    uint8_t *hits = malloc((size_t)max_modulus * sizeof *hits);
    Entry *active = malloc((size_t)n * sizeof *active);
    if (!prefix || !hits || !active) return 1;
    for (size_t i = 0; i < (size_t)modes * bins; ++i) {
        Bounds *r = decays + i;
        if (scanf("%" SCNu64 " %" SCNu64, &r->lo, &r->hi) != 2 ||
            r->lo > r->hi || r->hi > SCALE ||
            (i % bins == 0 && (r->lo != SCALE || r->hi != SCALE))) return 1;
    }
    for (unsigned i = 0; i < count; ++i) {
        const unsigned d = moduli[i];
        memset(hits, 0, (size_t)d * sizeof *hits);
        for (unsigned j = 0; j < n; ++j) {
            const unsigned r = (unsigned)(primes[j].q % d);
            residues[j] = r;
            if (hits[r] < 2) ++hits[r];
        }
        unsigned used = 0;
        for (unsigned j = 0; j < n; ++j) {
            const unsigned r = residues[j];
            if (hits[r] >= 2) {
                const Prime p = primes[j];
                active[used++] = (Entry){{p.lo, p.hi}, p.bin, r};
            }
        }
        for (unsigned m = 0; m < modes; ++m) {
            const Bounds *decay = decays + (size_t)m * bins;
            memset(prefix, 0, (size_t)d * sizeof *prefix);
            __uint128_t lo = 0, hi = 0;
            for (unsigned j = 0; j < used; ++j) {
                const Entry p = active[j];
                Prefix *r = prefix + p.residue;
                const Bounds factor = decay[p.bin - r->bin];
                r->sum.lo = (uint64_t)((__uint128_t)r->sum.lo * factor.lo >> SCALE_BITS);
                r->sum.hi = (uint64_t)(((__uint128_t)r->sum.hi * factor.hi + SCALE - 1) >> SCALE_BITS);
                lo += (__uint128_t)r->sum.lo * p.weight.lo;
                hi += (__uint128_t)r->sum.hi * p.weight.hi;
                r->sum.lo += p.weight.lo;
                r->sum.hi += p.weight.hi;
                r->bin = p.bin;
            }
            printf("%u %u ", d, m);
            write_wide(lo);
            putchar(' ');
            write_wide(hi);
            putchar('\n');
        }
    }
    free(primes);
    free(moduli);
    free(residues);
    free(decays);
    free(prefix);
    free(hits);
    free(active);
    return fflush(stdout) == 0 ? 0 : 1;
}
