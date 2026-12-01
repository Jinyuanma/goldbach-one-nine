"""Check the stratified 1+1.9 certificate without the inclusion-exclusion head.

The stratified proof (``verify_chen_one_nine_stratified.py``) expands the primes
3, ..., 19 by complete inclusion-exclusion and gives labels only to primes
p >= 23.  Every real modulus is then bounded by P0 * N^(t/(1-eps)) with
P0 = 3*5*7*11*13*17*19.  Here every odd sieve prime receives a Rosser label.
The label argument of Our Proof Section 3.1 does not use the size of p, so the
upper and lower masses are still bounded by V(x)F(s) and V(x)f(s).  Only the
modulus bound changes: for p <= 19 we pay the explicit deficit
log p - J(p)/(1-eps), where J(p) is the label lower bound, and these deficits
sum to less than log(5/3).

The remaining extra terms of the progression budget are bounded explicitly at
the new starting point instead of being asserted below 10^-7 each.

Run from the repository root:  python3 -B scripts/verify_chen_one_nine_stratified_headfree.py
"""

from fractions import Fraction as Q
from math import prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_chen_one_nine_half_level as common
import verify_chen_one_nine_stratified as st

ROOT = Path(__file__).resolve().parents[1]
HEADFREE_COEFFICIENTS = ROOT / 'candidate_results' / 'chen_one_nine_stratified_headfree.json'
HEAD_FACTOR = Q(5, 3)
# Radial segments v = log(N/m) for the switched sums.  The three-factor sum uses
# finer segments near v = 0, where its radial mass sits, so that the exponent
# allowance upper/L stays small at a lower starting point.  Each segment is a
# separate switched sum and is charged separately in the progression budget.
TRIPLE_BANDS = (Q(1, 2), Q(1), Q(2), Q(3), Q(5), Q(10), None)
QUARTET_BANDS = (Q(2), Q(5), Q(10), None)
SMALL_PRIMES = (3, 5, 7, 11, 13, 17, 19)
MERTENS_RATIO_LOSS = Q(1, 10**10)


def log_upper(value):
    value = Q(value)
    return Q(common.log_bounds(value.numerator, value.denominator)[1], common.LOG_SCALE)


def log_lower(value):
    value = Q(value)
    return Q(common.log_bounds(value.numerator, value.denominator)[0], common.LOG_SCALE)


def exp_neg_upper(x):
    """Upper bound for exp(-x), x >= 0, by splitting into pieces within exp_bounds' range."""
    x = Q(x)
    assert x >= 0
    pieces = 1
    while x / pieces > 20:
        pieces *= 2
    return Q(common.exp_bounds(-x / pieces)[1], common.LOG_SCALE) ** pieces


def verify_small_prime_deficit():
    """Every real modulus d satisfies log d <= sum(labels)/(1-eps) + log(5/3).

    For p >= 23 the finite label program and the RH tail give tau_p >= (1-eps) log p.
    For p <= 19 the label is at least (1 - 1e-10) J_inf(p), and
    J_inf(p) = K / prod_{3 <= q < p} (1 - 1/(q-1)) with K > INITIAL_LABEL / 10^16.
    The ratio J_x(p)/J_inf(p) does not depend on p, so the same 1e-10 loss applies.
    """
    constant, _ = common.mertens_constant_lower()
    k_lower = Q(st.INITIAL_LABEL, st.LABEL_SCALE)
    assert constant > k_lower
    survival = Q(1)
    deficit = Q(0)
    for p in SMALL_PRIMES:
        label = (1 - MERTENS_RATIO_LOSS) * k_lower / survival
        excess = log_upper(p) - label / (1 - st.LABEL_LOSS)
        deficit += max(excess, Q(0))
        survival *= Q(p - 2, p - 1)
    assert deficit < log_lower(HEAD_FACTOR), float(deficit)
    print(f'Small-prime label deficit: {float(deficit):.6f} < log(5/3)', flush=True)


def progression_budget(a, level, lower_log, switch_width, ordinary_weight, intervals,
                       triple_weights, quartet_weights):
    """As in the stratified verifier, with explicit bounds for the five extra terms."""
    log_l = st.log_upper(lower_log)
    log_ten = st.log_upper(10)
    delta = Q(1, 2) - level / (1 - st.LABEL_LOSS)
    TAIL, BOX, PAD = st.TAIL, st.BOX, st.PAD
    assert 7 * a > Q(1, 2)
    assert 2 * a < common.BAD_PAIR_CUTOFF * (1 - TAIL)
    assert 2 * 36**2 < 51**2
    assert st.GRID * switch_width < lower_log
    assert lower_log * switch_width > a
    assert (switch_width + 14 * BOX) / lower_log < PAD
    assert 100 * log_ten + 4 * log_l < a * lower_log / 2
    assert (1 + Q('0.0000000001'))**14 < 1 + common.RELATIVE_ALLOWANCE
    assert (1 - Q('0.0000000001'))**4 * (1 - 2 * BOX) > 1 - common.RELATIVE_ALLOWANCE
    assert 5 < (a / 8 - delta) * lower_log
    assert 6 * log_ten + 5 * log_l < (a / 8 - delta) * lower_log
    assert 2 < a * lower_log / 2
    assert 12 * log_ten + 2 * log_l < a * lower_log / 2
    assert Q(1, 10**12) * Q(2, 25) * (1 + Q(1, lower_log))**2 < Q(1, 10**6) * switch_width
    assert 1 < a * lower_log / 50
    assert 6 * log_ten + log_l < a * lower_log / 50
    assert Q(1, 1) / (a * lower_log) + 3 / (a * lower_log)**2 < Q('0.0005')
    assert Q('1.001') * Q('1.000001') < Q('1.002')
    assert (Q(100, 49) + Q('0.000001')) * Q('1.000001')**3 < Q('2.042')

    bad_min = common.BAD_PAIR_CUTOFF * (1 - TAIL)
    bad_width = Q('0.054')
    assert 1 - 2 * bad_min < bad_width
    bound = st.block_error_coefficient(bad_min, Q('1.001') / bad_min, lower_log, switch_width)
    switch_error = bound * (bad_width / switch_width + Q(2, lower_log))
    harmonic = [Q(common.log_bounds(hi, lo)[1], common.LOG_SCALE) for lo, hi in intervals]
    for family, is_quartet in ((triple_weights, False), (quartet_weights, True)):
        for indices, weight in family.items():
            lo, hi = intervals[indices[0]]
            if is_quartet:
                choices = common.quartet_multiplicity_bound(indices, intervals)
                second = (Q('2.042') * prod(harmonic[i] for i in indices[1:])
                          / Q(intervals[indices[1]][0], st.GRID))
            else:
                choices = 1 + (indices[1] == indices[2])
                second = Q('1.002') * harmonic[indices[1]] / Q(intervals[indices[2]][0], st.GRID)
            bound = st.block_error_coefficient(Q(lo, st.GRID), second / choices, lower_log, switch_width)
            segments = len(QUARTET_BANDS if is_quartet else TRIPLE_BANDS)
            switch_error += segments * choices * weight * bound * (Q(hi - lo, st.GRID) / switch_width
                                                                   + Q(2, lower_log))
    coefficient = (switch_error + ordinary_weight) / common.SINGULAR_SERIES_FLOOR
    print(f'Progression coefficient: {float(coefficient):.6f}', flush=True)
    # coefficient * L^3 * exp(-delta L) decreases for L > 3/delta.
    assert delta * lower_log > 3
    progress = coefficient * HEAD_FACTOR * lower_log**3 * exp_neg_upper(delta * lower_log)

    # Deletion, squares, units, switched endpoints and marked diagonals, as in the
    # stratified note: 10^p10 * L^pl * exp(-c L).  Each decreases once c L > pl.
    extra = Q(0)
    for power_ten, power_l, exponent in ((3, 2, TAIL), (3, 2, a), (3, 2, Q(1)),
                                          (8, 2, 1 - level / 2), (6, 1, a)):
        assert power_l < exponent * lower_log
        extra += 10**power_ten * Q(lower_log)**power_l * exp_neg_upper(exponent * lower_log)
    print(f'Extra terms: {float(extra):.3e}', flush=True)
    return progress + extra


def radial_bands(uppers, lower_log, omega):
    bands = []
    for upper in uppers:
        radial_upper = st.TAIL if upper is None else Q(upper) / lower_log
        allowance = radial_upper + (omega + st.BOX) / lower_log
        bands.append((upper, Q(allowance * st.GRID // 1 + 1, st.GRID)))
    return bands


def switched_principal(intervals, triple_weights, quartets, denominator, level, lower_log, switch_width):
    """As in the stratified verifier, with separate radial segments for triples and quartets."""
    omega = switch_width + 13 * st.BOX
    padding = common.scaled(st.PAD)
    expanded = [common.extend_interval(bounds, padding) for bounds in intervals]
    triple = quartet = Q(0)
    for mass, allowance in common.radial_weights(radial_bands(TRIPLE_BANDS, lower_log, omega),
                                                 lower_log, switch_width=switch_width):
        units = common.scaled(allowance)
        triple += 4 / level * mass * sum(
            weight * Q(intervals[k][0], intervals[k][0] - units)
            * common.triple_volume(expanded[i], expanded[j],
                                   (intervals[k][0] - padding, intervals[k][1] + units), mesh=st.MESH)
            for (i, j, k), weight in triple_weights.items()
        )
    for mass, allowance in common.radial_weights(radial_bands(QUARTET_BANDS, lower_log, omega),
                                                 lower_log, switch_width=switch_width):
        units = common.scaled(allowance)
        quartet += 4 / level * mass * sum(
            Q(value, denominator) * common.rough_volume(indices, intervals, units)
            for indices, value in quartets.items()
        )
    min_product = (1 - st.TAIL) * lower_log - omega
    angular = Q(1, 19) + (20 * switch_width + 40 * st.BOX) / (19 * min_product)
    ratio = (1 + angular) / (1 - angular)
    angular_integral = Q(common.log_bounds(ratio.numerator, ratio.denominator)[1], common.LOG_SCALE)
    radial = Q(common.exp_bounds(omega)[1], common.LOG_SCALE) + 1 / min_product
    bad = 4 / level * radial * angular_integral
    print(f'Switched principal terms: triple {float(triple):.9f}, quartet {float(quartet):.9f}, '
          f'bad {float(bad):.9f}', flush=True)
    return triple, quartet, bad


def main():
    st.COEFFICIENTS = HEADFREE_COEFFICIENTS
    common.HEAD_MODULUS = HEAD_FACTOR
    st.log_upper = log_upper
    st.progression_budget = progression_budget
    st.switched_principal = switched_principal
    verify_small_prime_deficit()
    st.verify()


if __name__ == '__main__':
    main()
