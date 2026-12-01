"""Verify the budget available for bad semiprimes on 4600 <= log N <= 10785."""

from collections import Counter
from fractions import Fraction as Q
from functools import partial
from math import prod
import json

from verify_chen_one_nine_smoothed import FINITE_WEIGHTS, SMOOTHING
from verify_chen_one_nine_triangular import common, finite_switch_principal, st, truncated

LOWER_LOG = 4600
UPPER_LOG = 10785
BASE_LEVEL = Q('0.495')
MARKED_LEVEL = Q('0.496606')
SWITCH_LEVEL = Q('0.49521')
PAIR_BUDGET = Q('0.7965')
CORE_ERROR_LIMIT = Q('0.005094')
CONDUCTOR_SPLIT = Q('0.015')
SWITCH_WIDTH = Q('0.0000120')


def core_progression(a, level, lower_log, width, ordinary_weight, intervals,
                     triple_weights, quartet_weights):
    """Bound the ordinary, triple and quartet errors, plus common deletions."""
    c = truncated.PRIME_FRACTION
    rho = truncated.log_upper(1 / (1 - c))
    exp_neg = truncated.exp_neg_upper
    relative = truncated.RELATIVE
    slice_cap = truncated.PRODUCT_SLICE
    epsilon = SMOOTHING
    k = 1 - st.LABEL_LOSS
    normalization = c * common.SINGULAR_SERIES_FLOOR / 2
    L = lower_log
    assert a == Q(3, 40) and L == LOWER_LOG and level == MARKED_LEVEL
    assert 10**18 * L**5 * exp_neg(a * L / 2) < 1
    assert (1 + truncated.MERTENS_LOSS)**14 < relative
    assert (1 - truncated.MERTENS_LOSS)**4 * (1 - 2 * st.BOX) > 1 - common.RELATIVE_ALLOWANCE
    assert 2 * epsilon / L < st.PAD
    assert (2 * epsilon + 14 * st.BOX) / L < st.PAD
    assert Q(common.exp_bounds(3 * epsilon)[1], common.LOG_SCALE) < 1 + c
    assert Q(common.exp_bounds(2 * epsilon)[1], common.LOG_SCALE) < 2
    assert CONDUCTOR_SPLIT * UPPER_LOG + sum(map(truncated.log_upper, truncated.SWITCH_HEAD)) < 250
    assert a * L > 250

    def decaying(power, saving):
        assert saving * L > power
        return L**power * exp_neg(saving * L)

    truncated.verify_ordinary_modulus_mass(a, L)
    truncated.verify_folded_modulus_mass(a, L)
    modulus_charge = (truncated.triangular_character_constant(L) * truncated.FOLDED_MODULUS_MASS
                      + Q('0.000001') * truncated.ORDINARY_MODULUS_MASS)
    base_charge = modulus_charge * truncated.upper_sqrt(c)
    marked_charge = (ordinary_weight * 2 / Q('0.195') - 1) * base_charge
    ordinary = (base_charge * decaying(2, Q(1, 2) - BASE_LEVEL / k)
                + marked_charge * decaying(2, Q(1, 2) - level / k))

    fourier_mass = truncated.verify_product_fourier(epsilon)
    main_charge, _ = truncated.verify_folded_switch_mass(a, L, width, SWITCH_LEVEL / k)
    abel_mass = prod(1 + Q(p - 2, p - 1) for p in truncated.SWITCH_HEAD)
    # The term N^(-l_e/25) in the rough harmonic mass is divided by a
    # log window of length at least one. The factor l_e is at most one.
    rough_mass = Q('2.09')
    assert (Q(25, 12) + decaying(1, a / 25)) * relative**3 < rough_mass
    minima = [Q(lo, st.GRID) for lo, _ in intervals]
    harmonic = [truncated.log_upper(Q(hi, lo)) for lo, hi in intervals]
    slices = []
    for lo, hi in intervals:
        span = Q(hi - lo, st.GRID)
        count = -(-span // slice_cap)
        slices.append((count, span / count))

    triple_mass = Counter()
    triple_maximum = Counter()
    for (i, j, k_bin), weight in triple_weights.items():
        ways = 1 + (j == k_bin)
        triple_mass[i] += ways * weight**2 * Q('1.002') * harmonic[j] / minima[k_bin]
        triple_maximum[i] = max(triple_maximum[i], ways * weight)
    quartet_mass = {i: (mass, maximum) for i, mass, maximum in
                    truncated.smooth_quartet_masses(intervals, quartet_weights, harmonic, rough_mass)}
    norms = maximums = Q(0)
    for i in triple_mass.keys() | quartet_mass.keys():
        assert Q(intervals[i][1], st.GRID) <= truncated.SHORT_COLUMN_CUT
        count, slice_width = slices[i]
        window = slice_width + (rho + 3 * epsilon) / L
        mass, maximum = quartet_mass.get(i, (0, 0))
        # A product of two primes cannot have three marks and a residual prime.
        second_mass = window * triple_mass[i] + (window + Q(1, L)) * mass
        norms += count * truncated.upper_sqrt(relative * slice_width * second_mass / minima[i])
        maximums += count * max(triple_maximum[i], maximum)

    short_charge = truncated.short_column_leading(a, L, SWITCH_LEVEL / k, main_charge)
    switched = norms * short_charge * fourier_mass * decaying(2, Q(1, 2) - SWITCH_LEVEL / k)
    high_conductors = norms * truncated.folded_abel_mass() * fourier_mass * (
        16 * decaying(3, CONDUCTOR_SPLIT - slice_cap / 2) + 24 * decaying(4, a / 2)
    )
    low_conductors = 10**9 * abel_mass * maximums * (
        decaying(4, a / 2 - CONDUCTOR_SPLIT) + slice_cap * decaying(5, a / 2 - CONDUCTOR_SPLIT)
    )
    coprimality = 128 * maximums * decaying(4, a - slice_cap)
    deletions = (10**12 * decaying(3, a) + 10**8 * decaying(2, Q(1, 2))
                 + 10**10 * decaying(2, 1 - SWITCH_LEVEL / 2))
    charges = tuple(x / normalization for x in (ordinary, switched, high_conductors,
                                                low_conductors, coprimality, deletions))
    print('Core bounds (ordinary, switched, high conductor, low conductor, coprimality, deletions):',
          *(f'{float(x):.10g}' for x in charges), flush=True)
    total = sum(charges)
    assert total < CORE_ERROR_LIMIT
    return total


def switch_with_pair_budget(*args):
    triple, quartet, _ = finite_switch_principal(
        *args, upper_log=UPPER_LOG, switch_levels=(SWITCH_LEVEL,) * 3,
        product_smoothing=SMOOTHING, smaller_first=True,
    )
    # st.verify applies the main-term relative allowance to all three entries.
    return triple, quartet, PAIR_BUDGET / (1 + common.RELATIVE_ALLOWANCE)


def main():
    data = json.loads(FINITE_WEIGHTS.read_text())
    data.update(lower_log_n=LOWER_LOG, base_level=str(BASE_LEVEL), level=str(MARKED_LEVEL),
                switch_log_width=str(SWITCH_WIDTH), pattern_tail='0.00031', residual_floor='0.00002')
    assert truncated.log_upper(4) < LOWER_LOG * Q(data['pattern_tail'])
    print(f'Conditional interval [{LOWER_LOG}, {UPPER_LOG}] with assumed bad-pair bound {PAIR_BUDGET}',
          flush=True)
    st.verify(data, label_check=partial(truncated.verify_labels, switch_level=SWITCH_LEVEL),
              error_bound=core_progression, switch_main=switch_with_pair_budget,
              pair_main_bound=common.chord_two_primes)


if __name__ == '__main__':
    main()
