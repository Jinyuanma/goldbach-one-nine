"""Bound the first triple-switch error using a weighted medium-prime slice."""

from fractions import Fraction as Q
from math import comb, isqrt, prod

from verify_chen_one_nine_low_poly_triples import LOG_Y, SPLITS, UPPER, round_up, short_norm
from verify_chen_one_nine_low_poly_weight import switch_coefficients, switch_mellin_moments
from verify_chen_one_nine_low_range import exp_interval, log_interval, long_column_bounds, sqrt_upper
from verify_chen_one_nine_low_short_prefix import SCALE, PrefixCorrelations, verify
from verify_chen_one_nine_low_signed_short import CELLS_PER_UNIT, ShortCorrelations
from verify_chen_one_nine_low_stopping_switch import middle_mass, pointwise_row, spectral_components, t_factor


def slice_primes(left, right):
    """Enumerate every prime in the slice using directed endpoint floors."""
    endpoints = []
    for x in (left, right):
        lo, hi = exp_interval(x)
        assert lo // 1 == hi // 1
        endpoints.append(lo // 1)
    start, end = endpoints
    odd = bytearray(b"\1") * ((end + 1) // 2)
    odd[0] = 0
    for p in range(3, isqrt(end) + 1, 2):
        if odd[p // 2]:
            first = p * p // 2
            odd[first::p] = b"\0" * ((len(odd) - 1 - first) // p + 1)
    return tuple(2 * i + 1 for i in range((start + 1) // 2, len(odd)) if odd[i])


def slice_ramps(cut, ramp):
    left = LOG_Y - ramp
    bins = -((left - cut) * CELLS_PER_UNIT // 1)

    def rising(x, end):
        return min(Q(1), max(Q(0), (x - end + ramp) / ramp))

    bounds = []
    for i in range(bins):
        lo = left + Q(i, CELLS_PER_UNIT)
        hi = min(cut, lo + Q(1, CELLS_PER_UNIT))
        lower = max(Q(0), rising(lo, LOG_Y) - rising(hi, cut))
        upper = rising(hi, LOG_Y) - rising(lo, cut)
        bounds.append((lower * SCALE // 1, -((-upper * SCALE) // 1)))
    return bounds


def row_sum(first, second):
    return tuple(a + b for a, b in zip(first, second, strict=True))


def medium_bounds(executable, left, right, ramp, masses, initial, *, cut=Q("16.65")):
    midpoint = (UPPER - left) / 2
    width = Q("0.3")
    end = UPPER - left - LOG_Y + Q("0.1")
    assert LOG_Y + ramp < cut < midpoint < midpoint + width < end
    start = LOG_Y - ramp
    medium = slice_primes(start, cut)
    slice_table = PrefixCorrelations(executable, start, cut, masses, compressed=True,
                                     primes=medium, ramps=slice_ramps(cut, ramp))
    short_table = ShortCorrelations(left, right, max(max(f) for f in masses))
    moments = switch_mellin_moments(4)
    original, residual, high = (
        pointwise_row(LOG_Y, end, ramp),
        pointwise_row(cut, end, ramp),
        pointwise_row(midpoint + width, end, width),
    )
    residual_rows = tuple(
        tuple(round_up(x, 10**8) for x in long_column_bounds(cut, end, ramp, part))
        for part in SPLITS
    )
    coupled = row_sum(original, residual)
    residual_middle = row_sum(residual, high)
    unsplit_middle = row_sum(original, high)
    h, spacing = middle_mass(left, ramp, cut)
    g_mass = sum(map(abs, switch_coefficients().values()))
    thresholds = tuple(
        (round_up(log_interval(4 + t)[1]), g_mass / (Q("3.14") * t))
        for t in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    )

    def moment(row, log_f, degree):
        c, d = row
        a = c + d * log_f
        return sum(comb(degree, k) * a**(degree - k) * d**k * moments[k]
                   for k in range(degree + 1))

    def weighted_short_square(row, log_f, energy, pointwise):
        c, d = row
        bounds = []
        for logarithm, tail in thresholds:
            at_top = c + d * (log_f + logarithm)
            # For t >= T, log(4 + t) - log(4 + T) <= log(t/T).
            bounds.append(at_top**2 * energy + tail * pointwise * (2 * at_top * d + 2 * d**2))
        return min(bounds)

    result = {}
    improved = 0
    for factors in sorted(masses, key=len):
        log_f = round_up(log_interval(prod(factors))[1])
        short_energy = short_table.short_energy(factors)
        slice_energy = slice_table.short_energy(factors)
        assert short_energy > 0 and slice_energy > 0
        pointwise = short_norm(left, right, factors, True)**2
        middle_square = h + spacing * prod(map(t_factor, factors))
        residual_bound = sqrt_upper(short_energy * min(
            min(moment(row, log_f, 4) for row in residual_rows),
            middle_square * moment(residual_middle, log_f, 2),
        ))
        sliced_bound = sqrt_upper(slice_energy * weighted_short_square(
            coupled, log_f, short_energy, pointwise,
        ))
        # On the support of W, the two high factors cannot occur together.
        middle_bound = sqrt_upper(short_energy * middle_square * moment(unsplit_middle, log_f, 2))
        middle_bound += sqrt_upper(slice_energy * weighted_short_square(
            unsplit_middle, log_f, short_energy, pointwise,
        ))
        collision = spectral_components(left, right, ramp, factors)[1]
        trial = round_up(min(residual_bound + sliced_bound, middle_bound) + collision)
        inherited = max((result[tuple(q for q in factors if q != p)] / (p - 2)
                         for p in factors if len(factors) > 1), default=Q(0))
        result[factors] = min(initial[factors], max(trial, inherited))
        assert result[factors] >= inherited
        improved += result[factors] < initial[factors]
    print(f"Medium slice to {float(cut):g}, {len(medium)} primes, "
          f"{len(slice_table.sums)} residue moduli, {improved}/{len(masses)} conductors improved", flush=True)
    return result


if __name__ == "__main__":
    total = verify(medium_bounds)
    assert total < Q("0.221823")
