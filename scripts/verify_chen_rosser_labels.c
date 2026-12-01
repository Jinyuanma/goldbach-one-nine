/* Emit lower label brackets for successive bins of odd primes. */
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LABEL_SCALE UINT64_C(10000000000000000)
#define LABEL_LIMIT (UINT64_C(1) << 32)
#define BASE_STOP (UINT32_C(1) << 16)
#define BLOCK_ODDS (UINT32_C(1) << 20)
#define BIN_DIVISOR UINT64_C(8192)

int main(int argc, char **argv)
{
    char *end;
    if (argc != 2) return 2;
    uint64_t label = strtoull(argv[1], &end, 10);
    if (*end || label == 0 || label >= LABEL_SCALE) return 2;
    uint8_t base[BASE_STOP / 2] = {0};
    uint32_t primes[BASE_STOP / 2];
    size_t base_count = 0;
    for (uint32_t p = 3; p < BASE_STOP; p += 2) {
        if (base[p / 2]) continue;
        primes[base_count++] = p;
        if (p > BASE_STOP / p) continue;
        for (uint32_t n = p * p; n < BASE_STOP; n += 2 * p) base[n / 2] = 1;
    }
    uint8_t *composite = malloc(BLOCK_ODDS);
    if (!composite) return 2;
    uint64_t prime_count = 1; /* Include 2 in the final check. */
    uint64_t bin_right = 0;
    uint64_t power_two = 16;
    for (uint64_t left = 3; left < LABEL_LIMIT; left += 2 * BLOCK_ODDS) {
        uint64_t odds = (LABEL_LIMIT - left + 1) / 2;
        if (odds > BLOCK_ODDS) odds = BLOCK_ODDS;
        uint64_t right = left + 2 * (odds - 1);
        memset(composite, 0, (size_t)odds);
        for (size_t j = 0; j < base_count; ++j) {
            uint64_t p = primes[j];
            uint64_t square = p * p;
            if (square > right) break;
            uint64_t step = 2 * p;
            uint64_t offset = square >= left ? square - left : (step - (left - square) % step) % step;
            for (uint64_t index = offset / 2; index < odds; index += p) composite[index] = 1;
        }
        for (uint64_t index = 0; index < odds; ++index) {
            if (composite[index]) continue;
            ++prime_count;
            uint64_t p = left + 2 * index;
            if (p >= 23 && p > bin_right) {
                while (2 * power_two <= p) power_two *= 2;
                uint64_t width = power_two / BIN_DIVISOR;
                if (width == 0) width = 1;
                bin_right = (p / width + 1) * width - 1;
                printf("%" PRIu64 " %" PRIu64 "\n", bin_right, label);
            }
            label = (uint64_t)((__uint128_t)label * (p - 1) / (p - 2));
        }
    }
    free(composite);
    if (prime_count != UINT64_C(203280221)) return 1;
    return fflush(stdout) == 0 ? 0 : 2;
}
