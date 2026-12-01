"""Verify the large-N certificate with triangular prime weights and triple marks."""

from fractions import Fraction as Q
from functools import partial
import json

import verify_chen_one_nine_truncated as truncated

common, st = truncated.common, truncated.st
WEIGHTS = st.ROOT / 'candidate_results' / 'chen_one_nine_triangular.json'
LOG_WEIGHT_DEGREE = truncated.LOG_WEIGHT_DEGREE


def weighted_radial_intervals(omega, *, pieces=truncated.RADIAL_PIECES):
    """Integrate the linear envelope on each interval of m/N."""
    c = truncated.PRIME_FRACTION
    bottom = 1 - c
    step = c / pieces
    growth = Q(common.exp_bounds(omega)[1], common.LOG_SCALE)
    for j in range(pieces):
        lower = bottom + j * step if j else bottom / growth
        upper = bottom + (j + 1) * step if j + 1 < pieces else growth
        mass = (upper - lower) * (growth * (upper + lower) / 2 - bottom) / c
        yield lower, upper, 2 * mass / c


def weighted_radial_bounds(lower_log, omega):
    for lower, _, mass in weighted_radial_intervals(omega):
        radial_upper = truncated.log_upper(1 / lower)
        allowance = (radial_upper + st.BOX) / lower_log
        units = allowance * st.GRID // 1 + 1
        yield mass, radial_upper, units


def finite_angular_upper(intervals, triple_weights, sum_lo, sum_hi):
    """Bound the combined angular volume between two exponent sums."""
    # Each inverse coordinate restricted to its box has variation 2/l.
    # Differentiate the convolution in two factors and bound the third in L∞.
    # The resulting second derivative bound gives a quadratic chord error.
    left = right = curvature = Q(0)
    for (i, j, k), weight in triple_weights.items():
        first, second, third = intervals[i], intervals[j], intervals[k]
        l1, l2, l3 = first[0], second[0], third[0]
        if sum_hi <= l1 + l2 + l3 or sum_lo >= first[1] + second[1] + third[1]:
            continue
        left += weight * common.convex_triple_volume(first, second, third, exponent_sum=sum_lo)
        right += weight * common.convex_triple_volume(first, second, third, exponent_sum=sum_hi)
        curvature += weight / (l1 * l2 * l3)
    return max(left, right) + curvature * Q(st.GRID * (sum_hi - sum_lo)**2, 2)


def finite_switch_principal(intervals, triple_weights, quartets, denominator, level, lower_log, width,
                            *, upper_log, switch_levels, product_smoothing, smaller_first=False,
                            radial_pieces=32):
    """Bound the principal terms on a closed log N interval."""
    omega = width + 13 * st.BOX
    core_omega = 2 * product_smoothing + 13 * st.BOX
    growth = Q(common.exp_bounds(core_omega)[1], common.LOG_SCALE)
    # The polynomially reduced weight is increasing and convex in log(m/N)
    # before the upper cutoff. Its smoothed majorant has the same norm bounds.
    assert sum(Q((j + 1)**2, j) * growth**j for j in range(1, LOG_WEIGHT_DEGREE + 1)) < upper_log

    def log_weighted_mass(lower, upper, mass, growth):
        c = truncated.PRIME_FRACTION
        b = 1 - c
        lo, hi = lower / growth, upper / growth
        assert 0 < lo <= hi <= 1
        # Integrate (growth*z-b) P(z/growth) exactly on this envelope piece.
        correction = sum(
            (growth**3 * (hi**(j + 2) - lo**(j + 2)) / (j + 2)
             - b * growth * (hi**(j + 1) - lo**(j + 1)) / (j + 1)) / j
            for j in range(1, LOG_WEIGHT_DEGREE + 1)
        )
        assert 0 <= correction
        return mass - 2 * correction / (c**2 * upper_log)

    padding = common.scaled(st.PAD)
    expanded = [common.extend_interval(box, padding) for box in intervals]
    triple = quartet = Q(0)
    for lower, upper, mass in weighted_radial_intervals(core_omega, pieces=radial_pieces):
        mass = log_weighted_mass(lower, upper, mass, growth)
        s_lo = ((1 - truncated.log_upper(1 / lower) / lower_log) * st.GRID) // 1
        upper_shift = (-truncated.log_lower(1 / upper) / upper_log if upper <= 1
                       else truncated.log_upper(upper) / lower_log)
        s_hi = -(-(1 + upper_shift) * st.GRID // 1)
        assert s_lo <= s_hi
        triple += mass * finite_angular_upper(expanded, triple_weights, s_lo, s_hi)
        quartet += mass * sum(
            Q(value, denominator) * common.rough_volume(indices, intervals, st.GRID - s_lo)
            for indices, value in quartets.items()
        )
    bad_growth = Q(common.exp_bounds(omega)[1], common.LOG_SCALE)
    radial = sum(log_weighted_mass(lower, upper, mass, bad_growth)
                 * lower_log / (lower_log - truncated.log_upper(1 / lower))
                 for lower, upper, mass in weighted_radial_intervals(omega, pieces=radial_pieces))
    bad = radial * truncated.bad_pair_angle(lower_log, width, omega, smaller_first=smaller_first)
    result = tuple(4 * x / t for x, t in zip((triple, quartet, bad), switch_levels, strict=True))
    print('Finite-interval switched principal terms:', *(f'{float(x):.9f}' for x in result), flush=True)
    return result


def verify(data, *, product_smoothing=None, fold_ordinary=False, fold_switch=False, smaller_first=False,
           upper_log=None, product_slice=truncated.PRODUCT_SLICE, radial_pieces=32):
    switch_level = Q(data['switch_level'])
    switch_levels = (switch_level, Q(data.get('quartet_switch_level', switch_level)),
                     Q(data.get('bad_pair_switch_level', switch_level)))
    minimum_log = data['lower_log_n']
    c = truncated.PRIME_FRACTION
    assert truncated.log_upper(1 / (1 - c)) < Q(data['pattern_tail']) * minimum_log
    if upper_log is None:
        switch_main = partial(truncated.switched_principal, switch_levels=switch_levels,
                              radial_mass=weighted_radial_bounds,
                              angular_volume=common.convex_triple_volume,
                              product_smoothing=product_smoothing, smaller_first=smaller_first)
    else:
        assert upper_log >= minimum_log and product_smoothing is not None
        switch_main = partial(finite_switch_principal, upper_log=upper_log, switch_levels=switch_levels,
                              product_smoothing=product_smoothing, smaller_first=smaller_first,
                              radial_pieces=radial_pieces)
    st.verify(
        data,
        label_check=partial(truncated.verify_labels, switch_level=max(switch_levels)),
        error_bound=partial(truncated.progression, switch_levels=switch_levels, triangular=True,
                            base_level=Q(data.get('base_level', data['level'])),
                            product_smoothing=product_smoothing, fold_ordinary=fold_ordinary,
                            fold_switch=fold_switch, smaller_first=smaller_first, product_slice=product_slice),
        switch_main=switch_main,
        pair_main_bound=common.two_primes if upper_log is None else common.chord_two_primes,
    )


if __name__ == '__main__':
    verify(json.loads(WEIGHTS.read_text()))
