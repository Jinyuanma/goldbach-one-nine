/*
 * Verify an interval of even integers by exact Eratosthenes sieving.
 *
 * Usage: verify_goldbach_endpoint START_EXCLUSIVE END_INCLUSIVE
 * Both endpoints are even. First summands are odd primes at most 65535.
 * The result is unconditional and uses no probabilistic primality test.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define WITNESS_CAP UINT64_C(65535)

static int read_uint64(const char *text, uint64_t *value)
{
    char *end;
    if (*text < '0' || *text > '9')
        return 0;
    errno = 0;
    unsigned long long n = strtoull(text, &end, 10);
    if (errno || *end || n > UINT64_MAX)
        return 0;
    *value = (uint64_t)n;
    return 1;
}

static uint64_t floor_sqrt(uint64_t value)
{
    uint64_t lower = 0, upper = UINT64_C(1) << 32;
    while (upper - lower > 1) {
        uint64_t middle = lower + (upper - lower) / 2;
        if (middle <= value / middle)
            lower = middle;
        else
            upper = middle;
    }
    return lower;
}

static uint64_t word_count(uint64_t bits)
{
    return bits / 64 + (bits % 64 != 0);
}

static uint64_t *empty_bitmap(uint64_t bits)
{
    uint64_t words = word_count(bits);
    if (words >= SIZE_MAX / sizeof(uint64_t))
        return NULL;
    /* The last word is padding for a cross-word shift. */
    return calloc((size_t)words + 1, sizeof(uint64_t));
}

static int marked(const uint64_t *bitmap, uint64_t index)
{
    return (int)((bitmap[index / 64] >> (index % 64)) & 1);
}

static void mark(uint64_t *bitmap, uint64_t index)
{
    bitmap[index / 64] |= UINT64_C(1) << (index % 64);
}

static void sieve_base(uint64_t *composite, uint64_t limit)
{
    /* Base index j represents 2*j+1. */
    mark(composite, 0);
    uint64_t count = (limit + 1) / 2;
    for (uint64_t p = 3; p <= limit / p; p += 2) {
        if (!marked(composite, p / 2)) {
            for (uint64_t j = p * p / 2; j < count; j += p)
                mark(composite, j);
        }
    }
}

static uint64_t sieve_interval(
    uint64_t *composite, uint64_t low, uint64_t high,
    const uint64_t *base, uint64_t root, uint32_t *witnesses, size_t *witness_count)
{
    uint64_t count = (high - low) / 2 + 1;
    uint64_t base_prime_count = 1;  /* The even prime is not used in either bitmap. */
    for (uint64_t p = 3; p <= root; p += 2) {
        if (marked(base, p / 2))
            continue;
        ++base_prime_count;
        if (p <= WITNESS_CAP)
            witnesses[(*witness_count)++] = (uint32_t)p;
        uint64_t remainder = low % p;
        uint64_t offset = remainder ? p - remainder : 0;
        /* low is odd, so an even offset gives an odd multiple. */
        if (offset % 2)
            offset += p;
        uint64_t square = p * p;
        if (square > low && square - low > offset)
            offset = square - low;
        for (uint64_t j = offset / 2; j < count; j += p)
            mark(composite, j);
    }
    return base_prime_count;
}

static uint64_t composite_window(const uint64_t *composite, uint64_t index)
{
    uint64_t word = index / 64;
    unsigned shift = (unsigned)(index % 64);
    uint64_t entries = composite[word] >> shift;
    if (shift)
        entries |= composite[word + 1] << (64 - shift);
    return entries;
}

static int check_witnesses(
    const uint64_t *composite, const uint32_t *witnesses, size_t witness_count,
    uint64_t start, uint64_t targets, uint32_t *largest_witness)
{
    uint64_t words = word_count(targets);
    for (uint64_t i = 0; i < words; ++i) {
        uint64_t remaining = targets - 64 * i;
        uint64_t uncovered = remaining < 64 ? (UINT64_C(1) << remaining) - 1 : UINT64_MAX;
        for (size_t j = 0; j < witness_count; ++j) {
            uint64_t offset = (WITNESS_CAP - witnesses[j]) / 2;
            uncovered &= composite_window(composite, 64 * i + offset);
            if (!uncovered) {
                if (witnesses[j] > *largest_witness)
                    *largest_witness = witnesses[j];
                break;
            }
        }
        if (uncovered) {
            unsigned next_bit = (unsigned)__builtin_ctzll(uncovered);
            uint64_t target = start + 2 + 2 * (64 * i + next_bit);
            fprintf(stderr, "No tested witness at %" PRIu64 "\n", target);
            return 0;
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    uint64_t start, end;
    if (argc != 3 || !read_uint64(argv[1], &start) || !read_uint64(argv[2], &end)
        || start < WITNESS_CAP + 1 || start >= end || start % 2 || end % 2) {
        fprintf(stderr, "Give two increasing even endpoints, with start at least 65536.\n");
        return 2;
    }

    uint64_t low = start + 2 - WITNESS_CAP;
    uint64_t high = end - 3;
    uint64_t root = floor_sqrt(high);
    uint64_t *base = empty_bitmap((root + 1) / 2);
    uint64_t *composite = empty_bitmap((high - low) / 2 + 1);
    uint32_t witnesses[WITNESS_CAP / 2];
    size_t witness_count = 0;

    if (!base || !composite) {
        fprintf(stderr, "Could not allocate the sieve bitmaps.\n");
        free(base);
        free(composite);
        return 2;
    }

    sieve_base(base, root);
    printf("Base sieve through %" PRIu64 "\n", root);
    fflush(stdout);
    uint64_t base_count = sieve_interval(composite, low, high, base, root, witnesses, &witness_count);
    free(base);
    printf("Base primes: %" PRIu64 ". Sieved odd interval [%" PRIu64 ", %" PRIu64 "].\n",
           base_count, low, high);
    fflush(stdout);

    uint32_t largest_witness = 0;
    uint64_t targets = (end - start) / 2;
    int passed = check_witnesses(composite, witnesses, witness_count, start, targets, &largest_witness);
    free(composite);
    if (!passed)
        return 1;

    printf("Verified %" PRIu64 " consecutive even integers in (%" PRIu64 ", %" PRIu64 "].\n",
           targets, start, end);
    printf("Largest least odd-prime witness: %" PRIu32 "\n", largest_witness);
    return 0;
}
